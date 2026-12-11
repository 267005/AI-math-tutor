import base64
import io
import json
import math
import random
import re
from pathlib import Path
from typing import Literal, Optional
import sympy as sp
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field

try:
    from PIL import Image, ImageEnhance, ImageOps
except ImportError:
    Image = None
    ImageEnhance = None
    ImageOps = None

from core.math_verifier import solve_math_task, verify_student_answer
from core.plot_generator import (
    LOCAL_DICT,
    detect_vertical_asymptotes,
    generate_function_plot,
)
from core.rag_retriever import search_knowledge_base

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=True)

MODEL_NAME = "gpt-4o-mini"
VISION_MODEL_NAME = "gpt-4o-mini"
# Krátkodobá paměť: uchovává poslední 2 otázky studenta a 2 odpovědi asistenta (4 zprávy)
MAX_HISTORY_MESSAGES = 4
MAX_RECENT_TASKS = 8


def prepare_image_for_vision(image_bytes: bytes, max_side: int = 1600) -> str:
    """Zachová vysoké rozlišení (max. 1600 px), jemně zvýší kontrast a ostrost pro lepší čtení rukopisu a tabule."""
    if Image is not None:
        try:
            img = Image.open(io.BytesIO(image_bytes))
            if img.mode in ("RGBA", "P", "LA"):
                bg = Image.new("RGB", img.size, (255, 255, 255))
                if img.mode == "P":
                    img = img.convert("RGBA")
                bg.paste(img, mask=img.split()[-1])
                img = bg
            elif img.mode != "RGB":
                img = img.convert("RGB")

            w, h = img.size
            if max(w, h) > max_side:
                scale = max_side / float(max(w, h))
                img = img.resize(
                    (max(1, int(w * scale)), max(1, int(h * scale))),
                    Image.Resampling.LANCZOS,
                )

            if ImageOps is not None:
                img = ImageOps.autocontrast(img, cutoff=1)
            if ImageEnhance is not None:
                img = ImageEnhance.Sharpness(img).enhance(1.25)

            out = io.BytesIO()
            img.save(out, format="JPEG", quality=92, optimize=True)
            return base64.b64encode(out.getvalue()).decode("ascii")
        except Exception:
            pass

    return base64.b64encode(image_bytes).decode("ascii")


def _replace_fsi_macros_fast(text: str) -> str:
    """Deterministicky a okamžitě nahradí vlastní LaTeX makra ze skript FSI za standardní KaTeX."""
    if not text:
        return ""
    text = re.sub(r"\\bigg?l?\s*\\bra\{([^{}]+)\}", r"\\langle \1 \\rangle", text)
    text = re.sub(r"\\bra\{([^{}]+)\}", r"\\langle \1 \\rangle", text)
    text = re.sub(r"\\ket\{([^{}]+)\}", r"\\lvert \1 \\rangle", text)
    text = re.sub(r"\\arccotg(?![a-zA-Z])", r"\\operatorname{arccot}", text)
    text = re.sub(r"\\arctg(?![a-zA-Z])", r"\\arctan", text)
    text = re.sub(r"\\cotg(?![a-zA-Z])", r"\\cot", text)
    text = re.sub(r"\\tg(?![a-zA-Z])", r"\\tan", text)
    text = re.sub(r"\\R(?![a-zA-Z])", r"\\mathbb{R}", text)
    text = re.sub(r"\\N(?![a-zA-Z])", r"\\mathbb{N}", text)
    text = re.sub(r"\\Z(?![a-zA-Z])", r"\\mathbb{Z}", text)
    text = re.sub(r"\\Q(?![a-zA-Z])", r"\\mathbb{Q}", text)
    text = re.sub(r"\\C(?![a-zA-Z])", r"\\mathbb{C}", text)
    return text

def _close_truncated_latex(text: str) -> str:
    """Pokud byl výstup useknut uprostřed vzorce nebo matice, bezpečně ho uzavře."""
    if not text:
        return ""
    env_stack: list[str] = []
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", text):
        kind, env_name = m.group(1), m.group(2)
        if kind == "begin":
            env_stack.append(env_name)
        elif env_stack and env_stack[-1] == env_name:
            env_stack.pop()
    for env_name in reversed(env_stack):
        text = text.rstrip() + f"\n\\end{{{env_name}}}"
    if text.count("$$") % 2 != 0:
        text = text.rstrip() + "\n$$"
    return text

def normalize_streamlit_latex(text: str) -> str:
    """Opraví escape sekvence z JSONu, převede závorky na $ / $$, odstraní mezery uvnitř $...$ a nahradí FSI makra."""
    if not text:
        return ""
    text = _close_truncated_latex(text)
    text = text.replace("\x08", r"\b")
    text = text.replace("\x0c", r"\f")
    text = re.sub(
        r"\t(?=(?:o|an|anh|heta|au|imes|frac|ilde|op|riangle)(?=[^a-zA-Z]|$)|ext)",
        r"\\t",
        text,
    )
    text = re.sub(
        r"\r(?=(?:ho|angle|ceil|floor)(?=[^a-zA-Z]|$)|ight|math)",
        r"\\r",
        text,
    )
    text = re.sub(r"\n(?=(?:eq|abla|otin)(?=[^a-zA-Z]|$))", r"\\n", text)
    text = re.sub(r"\\n(?=[\s$\\])", "\n", text)

    text = _replace_fsi_macros_fast(text)

    text = re.sub(r"\\\[(.*?)\\\]", r"\n\n$$\n\1\n$$\n\n", text, flags=re.DOTALL)
    text = re.sub(r"\\\((.*?)\\\)", r"$\1$", text, flags=re.DOTALL)
    text = re.sub(r"\$\$\s*(.+?)\s*\$\$", r"\n\n$$\n\1\n$$\n\n", text, flags=re.DOTALL)

    display_blocks: list[str] = []

    def _stash_display(match: re.Match) -> str:
        idx = len(display_blocks)
        inner = match.group(1).strip()
        display_blocks.append(f"\n\n$$\n{inner}\n$$\n\n")
        return f"__DISPLAY_MATH_{idx}__"

    text = re.sub(r"\$\$(.+?)\$\$", _stash_display, text, flags=re.DOTALL)

    def _clean_inline_math(match: re.Match) -> str:
        inner = match.group(1).strip()
        if not inner:
            return match.group(0)
        return f"${inner}$"

    text = re.sub(
        r"(?<!\\)(?<!\$)\$(?!\$)([^\n$]+?)(?<!\\)(?<!\$)\$(?!\$)",
        _clean_inline_math,
        text,
    )

    for idx, block in enumerate(display_blocks):
        text = text.replace(f"__DISPLAY_MATH_{idx}__", block)

    return re.sub(r"\n{3,}", "\n\n", text).strip()


def format_ocr_latex_block(raw_latex: str) -> str:
    """Zajistí platné blokové $$ ... $$ ohraničení pro KaTeX ve Streamlitu."""
    s = (raw_latex or "").strip()
    s = s.replace("\x08egin", r"\begin").replace("\x0crac", r"\frac").replace("\x09o", r"\to")
    s = _replace_fsi_macros_fast(s)
    s = re.sub(r"^(?:\$\$|\$|\\\[)\s*", "", s)
    s = re.sub(r"\s*(?:\$\$|\$|\\\])$", "", s).strip()
    s = s.replace("$", "")
    s = re.sub(
        r"(\\begin\{array\}\{[^}]*\})(.*?)(\\end\{array\})",
        lambda m: m.group(1) + re.sub(r"(?<!\\)\\\s+", r" \\\\ ", m.group(2)) + m.group(3),
        s,
        flags=re.DOTALL,
    )
    return f"$$\n{s}\n$$"


def _extract_and_strip_leaked_plot_json(text: str) -> tuple[str, Optional[dict]]:
    """Odstraní případně vypsané volání nástroje nebo JSON s klíčem 'expressions' z textu odpovědi a vrátí jeho argumenty."""
    if not text:
        return "", None

    extracted_args: Optional[dict] = None

    fenced_match = re.search(
        r"```(?:json)?\s*(\{[\s\S]*?\"expressions\"[\s\S]*?\})\s*```",
        text,
    )
    if fenced_match:
        try:
            extracted_args = json.loads(fenced_match.group(1))
        except Exception:
            extracted_args = None
        text = text[: fenced_match.start()] + text[fenced_match.end() :]

    if extracted_args is None:
        inline_json_match = re.search(
            r"(?m)^\s*(\{[^\n]*\"expressions\"[^\n]*\})\s*$",
            text,
        )
        if inline_json_match:
            try:
                extracted_args = json.loads(inline_json_match.group(1))
            except Exception:
                extracted_args = None
            text = text[: inline_json_match.start()] + text[inline_json_match.end() :]

    text = re.sub(
        r"(?im)^[^\n]*\b(?:zavolám|použiji)\s+`?tool_(?:plot_function|solve_math)`?[^\n]*$",
        "",
        text,
    )
    text = re.sub(r"`?tool_(?:plot_function|solve_math)`?", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text, extracted_args


def _is_generic_command(text: str) -> bool:
    """Rozpozná obecný pokyn bez konkrétního matematického tématu."""
    t = text.strip().lower()
    generic_markers = (
        "dané téma",
        "dane tema",
        "toto téma",
        "toto tema",
        "stejné téma",
        "stejne tema",
        "další příklad",
        "dalsi priklad",
        "nový příklad",
        "novy priklad",
        "jiný příklad",
        "jiny priklad",
        "těžší příklad",
        "tezsi priklad",
        "lehčí příklad",
        "lehci priklad",
        "cvičný příklad",
        "cvicny priklad",
    )
    return len(t) < 65 and any(m in t for m in generic_markers)


def _is_direct_plot_command(text: str) -> bool:
    """Rozpozná čistý příkaz k vykreslení konkrétní funkce (nikoli obecný dotaz typu 'jak určit...')."""
    t = text.strip().lower()
    question_starters = (
        "jak ",
        "jaký",
        "jaká",
        "jaké",
        "co je",
        "co znamená",
        "kdy ",
        "proč ",
        "vysvětli",
        "popiš",
        "určím",
        "vyšetřím",
        "souvisí",
    )
    if any(t.startswith(q) or f" {q}" in t for q in question_starters):
        return False
    direct_verbs = (
        "nakresli graf",
        "vykresli graf",
        "načrtni graf",
        "nacrtni graf",
        "zobraz graf",
        "ukaž graf",
        "ukaz graf",
        "vykresli funkci",
        "nakresli funkci",
        "vizualizuj funkci",
    )
    return any(v in t for v in direct_verbs)


def _is_plot_request(text: str) -> bool:
    """Rozpozná obecnou zmínku o vykreslení grafu (pro režim Zkoušející)."""
    t = text.strip().lower()
    plot_markers = (
        "nakresli",
        "vykresli",
        "načrtni",
        "nacrtni",
        "graf ",
        "grafy",
        "grafu",
        "grafem",
        "vizualizuj",
        "zobraz graf",
        "ukaž graf",
        "ukaz graf",
    )
    return any(m in t for m in plot_markers)


def text_mentions_graph_concepts(text: str) -> bool:
    """Zjistí, zda výklad nebo zadání zmiňuje graf funkce nebo obsah pod křivkou / geometrický význam."""
    if not text:
        return False
    t = text.lower()
    markers = (
        "graf",
        "průběh funkce",
        "průběhu funkce",
        "vyšetření průběhu",
        "asymptot",
        "obsah pod křivkou",
        "plocha pod křivkou",
        "plochu pod křivkou",
        "obsah plochy",
        "určitý integrál",
        "určitého integrálu",
        "geometrický význam",
        "tečn",
        "lokální extrém",
        "lokálních extrém",
        "inflexn",
        "taylor",
    )
    return any(m in t for m in markers)


def _is_follow_up_question(text: str, has_history: bool) -> bool:
    """Rozpozná navazující dotaz k předchozí odpovědi (včetně odkazů na číslované body jako 'v 5')."""
    if not has_history:
        return False
    t = text.strip().lower()
    follow_up_markers = (
        "tady",
        "tam",
        "tohle",
        "toto",
        "toho",
        "tomu",
        "tím",
        "tim",
        "těchto",
        "techto",
        "tyto",
        "jejich",
        "jeho",
        "její",
        "jeji",
        "co znamená",
        "co znamena",
        "co je to",
        "co značí",
        "co znaci",
        "proč",
        "proc",
        "jak to",
        "jak jsi",
        "jak se to",
        "nechápu",
        "nechapu",
        "nerozumím",
        "nerozumim",
        "ukaž",
        "ukaz",
        "vypočítej",
        "vypocitej",
        "vyřeš",
        "vyres",
        "rozepiš",
        "rozepis",
        "doplň",
        "dopln",
        "bod",
        "bodu",
        "popsané",
        "popsane",
        "uvedené",
        "uvedene",
        "výše",
        "vyse",
        "minulé",
        "minule",
        "předchozí",
        "predchozi",
        "podrobněji",
        "podrobneji",
        "první",
        "prvni",
        "druhý",
        "druhy",
        "třetí",
        "treti",
        "čtvrtý",
        "ctvrty",
        "pátý",
        "paty",
    )
    if any(m in t for m in follow_up_markers):
        return True
    if re.search(r"(?:^|\s|č\.|#|v\s|u\s|k\s)[1-9]\.?(?:\s|$|\?)", t) and "x" not in t:
        return True
    return False


def _extract_referenced_context(user_text: str, last_assistant_msg: str) -> str:
    """Pokud se student ptá na konkrétní číslo bodu z minulé odpovědi, vytáhne jeho obsah."""
    if not last_assistant_msg:
        return ""
    match = re.search(r"(?:^|\s|č\.|#|v\s|u\s|k\s)([1-9])\.?(?:\s|$|\?)", user_text.lower())
    if match:
        num = match.group(1)
        item_match = re.search(
            rf"(?:^|\n)\s*{num}[\.\)]\s*(.+?)(?=\n\s*[1-9][\.\)]|\Z)",
            last_assistant_msg,
            flags=re.DOTALL,
        )
        if item_match:
            return item_match.group(1).strip()[:400]
    return last_assistant_msg[:400]


def _is_explicit_solution_request(text: str) -> bool:
    """Rozpozná přímou žádost o zobrazení správného řešení, celého postupu nebo výsledku."""
    t = text.strip().lower()
    solution_phrases = (
        "správné řešení",
        "spravne reseni",
        "sparvne reseni",
        "celé řešení",
        "cele reseni",
        "ukaž řešení",
        "ukaz reseni",
        "zobraz řešení",
        "zobraz reseni",
        "řešení příkladu",
        "reseni prikladu",
        "celý postup",
        "cely postup",
        "správný postup",
        "spravny postup",
        "ukaž postup",
        "ukaz postup",
        "správný výsledek",
        "spravny vysledek",
        "ukaž výsledek",
        "ukaz vysledek",
        "jaký je výsledek",
        "jaky je vysledek",
        "kolik to vyjde",
        "jak to vyjde",
        "vzdávám",
        "vzdavam",
    )
    if any(p in t for p in solution_phrases):
        return True
    if ("řešení" in t or "reseni" in t) and any(
        w in t for w in ("ukaž", "ukaz", "chci", "prosím", "prosim", "dej", "napiš", "napis", "zobraz")
    ):
        return True
    return False


def _is_explicit_help_request(text: str) -> bool:
    """Rozpozná přímou prosbu o radu nebo nápovědu k rozdělanému příkladu."""
    if _is_explicit_solution_request(text):
        return False
    t = text.strip().lower()
    help_phrases = (
        "nevim",
        "nevím",
        "porad",
        "poraď",
        "pomoc",
        "pomoz",
        "pomůž",
        "pomuz",
        "nápověd",
        "napoved",
        "jak na to",
        "jak dál",
        "jak dal",
        "jak začít",
        "jak zacit",
        "jak postupovat",
        "jaký vzorec",
        "jaky vzorec",
        "netuším",
        "netusim",
        "nechapu",
        "nechápu",
        "zasekl",
    )
    return any(p in t for p in help_phrases) and "=" not in t


def _parse_bound_to_float(bound_str: Optional[str]) -> Optional[float]:
    """Převede řetězec meze integrálu (např. '0', 'pi/2', '2') na float, pokud je konečná."""
    if not bound_str:
        return None
    try:
        cleaned = str(bound_str).strip().strip("$")
        expr = sp.sympify(cleaned, locals=LOCAL_DICT)
        if expr.is_real:
            val = float(expr.evalf())
            if math.isfinite(val):
                return val
    except Exception:
        pass
    return None


def _clean_topic_for_rag(text: str) -> str:
    """Odstraní UI fráze typu 'Vygeneruj těžší příklad na téma:' pro přesné RAG vyhledávání."""
    cleaned = re.sub(
        r"^(?:vygeneruj|zadej|dej mi|vytvoř|napiš)\s+(?:další|nový|jiný|těžší|lehčí|cvičný)?\s*(?:příklad|úlohu)\s*(?:na\s+téma\s*:?\s*)?",
        "",
        (text or "").strip(),
        flags=re.IGNORECASE,
    )
    return cleaned.strip() or (text or "").strip()


def _parse_sympy_matrix_from_expr(expr: str) -> Optional[sp.Matrix]:
    """Převede LaTeX matici nebo Python seznam řádků na SymPy Matrix."""
    if not expr:
        return None
    s = expr.strip()
    m = re.search(r"\\begin\{[pbvBV]?matrix\}([\s\S]*?)\\end\{[pbvBV]?matrix\}", s)
    if m:
        body = m.group(1).strip()
        rows = [r.strip() for r in re.split(r"\\\\", body) if r.strip()]
        parsed_rows = []
        for r in rows:
            cols = [c.strip() for c in r.split("&")]
            parsed_rows.append([sp.sympify(c.replace("^", "**"), locals=LOCAL_DICT) for c in cols])
        return sp.Matrix(parsed_rows)
    if s.startswith("["):
        try:
            return sp.Matrix(sp.sympify(s.replace("^", "**"), locals=LOCAL_DICT))
        except Exception:
            return None
    return None


def _matrix_to_pmatrix_latex(mat: sp.Matrix) -> str:
    """Převede SymPy matici na čistý LaTeX zápis \\begin{pmatrix} ... \\end{pmatrix}."""
    rows_latex = []
    for r in range(mat.rows):
        row_items = [sp.latex(mat[r, c]) for c in range(mat.cols)]
        rows_latex.append(" & ".join(row_items))
    return "\\begin{pmatrix}\n" + " \\\\\n".join(rows_latex) + "\n\\end{pmatrix}"


def _is_matrix_trivial(operation: str, expr: str) -> bool:
    """Rychle v SymPy zjistí, zda je matice triviální (např. hodnosti 1, úměrné řádky nebo trojúhelníková)."""
    mat = _parse_sympy_matrix_from_expr(expr)
    if mat is None:
        return True
    if mat.rows < 3 or mat.cols < 3:
        return True
    if operation == "matrix_rank":
        if mat.rank() < 2:
            return True
        for i in range(mat.rows):
            for j in range(i + 1, mat.rows):
                if sp.Matrix([mat.row(i), mat.row(j)]).rank() < 2:
                    return True
    elif operation in ("determinant", "matrix_inverse", "eigenvalues"):
        above = sum(1 for r in range(mat.rows) for c in range(r + 1, mat.cols) if mat[r, c] != 0)
        below = sum(1 for r in range(mat.rows) for c in range(0, min(r, mat.cols)) if mat[r, c] != 0)
        if above < 2 or below < 2:
            return True
        if operation == "matrix_inverse" and mat.det() == 0:
            return True
    return False


def _generate_fast_fsi_matrix(operation: str, difficulty: str) -> tuple[str, str]:
    """Během <1 ms vygeneruje netriviální celočíselnou matici na úrovni FSI VUT bez dalšího volání OpenAI."""
    if operation == "matrix_rank":
        if difficulty == "lehci":
            r1 = [random.choice([1, 2, -1]), random.choice([-2, 1, 3]), random.choice([2, -1, 4]), random.choice([1, -3, 2])]
            r2 = [random.choice([2, 3, -2]), random.choice([1, -1, 2]), random.choice([-3, 1, 2]), random.choice([4, 2, -1])]
            while sp.Matrix([r1, r2]).rank() < 2:
                r2[1] += 1
            r3 = [r1[i] + r2[i] for i in range(4)]
            rows = [r1, r2, r3]
            random.shuffle(rows)
            mat = sp.Matrix(rows)
        elif difficulty == "tezsi":
            r1 = [random.choice([1, 2, -1]), random.choice([2, -3, 1]), random.choice([-1, 3, 2]), random.choice([4, -2, 1]), random.choice([1, 2, -3])]
            r2 = [random.choice([2, -2, 3]), random.choice([1, 3, -2]), random.choice([2, -1, 4]), random.choice([-1, 3, 2]), random.choice([3, -1, 2])]
            r3 = [random.choice([-1, 3, 2]), random.choice([2, 1, -3]), random.choice([3, -2, 1]), random.choice([2, 1, -4]), random.choice([-2, 3, 1])]
            while sp.Matrix([r1, r2, r3]).rank() < 3:
                r3[2] += 1
            r4 = [r1[i] - r2[i] + r3[i] for i in range(5)]
            rows = [r1, r2, r3, r4]
            random.shuffle(rows)
            mat = sp.Matrix(rows)
        else:
            r1 = [random.choice([1, 2, -1]), random.choice([-1, 2, 3]), random.choice([2, -3, 1]), random.choice([3, -2, 4])]
            r2 = [random.choice([2, -2, 3]), random.choice([1, -3, 2]), random.choice([-1, 2, 4]), random.choice([1, 3, -2])]
            r3 = [random.choice([-1, 3, 1]), random.choice([2, 1, -2]), random.choice([3, -1, 2]), random.choice([-2, 4, 1])]
            while sp.Matrix([r1, r2, r3]).rank() < 3:
                r3[1] += 1
            r4 = [2 * r1[i] - r2[i] for i in range(4)]
            rows = [r1, r2, r3, r4]
            random.shuffle(rows)
            mat = sp.Matrix(rows)
        pmatrix = _matrix_to_pmatrix_latex(mat)
        return pmatrix, f"Určete hodnost matice $A$:\n\n$$\nA = {pmatrix}\n$$"

    if operation == "determinant":
        n = 4 if difficulty == "tezsi" else 3
        while True:
            mat = sp.Matrix(n, n, lambda i, j: random.choice([-3, -2, -1, 1, 2, 3, 4]))
            if 2 <= abs(int(mat.det())) <= 60:
                break
        pmatrix = _matrix_to_pmatrix_latex(mat)
        return pmatrix, f"Vypočítejte determinant matice $A$:\n\n$$\nA = {pmatrix}\n$$"

    if operation == "matrix_inverse":
        # Konstrukce matice 3x3 s determinantem +-1 nebo +-2 (hezká inverzní matice bez ošklivých zlomků)
        L = sp.Matrix([
            [1, 0, 0],
            [random.choice([-2, -1, 1, 2]), 1, 0],
            [random.choice([-1, 1, 2]), random.choice([-2, -1, 1]), 1],
        ])
        U = sp.Matrix([
            [1, random.choice([-2, -1, 1, 2]), random.choice([-1, 1, 2])],
            [0, random.choice([-1, 1]), random.choice([-2, -1, 1, 2])],
            [0, 0, random.choice([-2, -1, 1, 2])],
        ])
        mat = L * U
        pmatrix = _matrix_to_pmatrix_latex(mat)
        return pmatrix, f"Určete inverzní matici $A^{{-1}}$ k matici $A$:\n\n$$\nA = {pmatrix}\n$$"

    # eigenvalues
    eigs = random.sample([-3, -2, -1, 1, 2, 3, 4], 3)
    D = sp.diag(*eigs)
    P = sp.Matrix([
        [1, random.choice([-1, 1]), 0],
        [random.choice([-1, 1]), 1, random.choice([-1, 1])],
        [0, random.choice([-1, 1]), 1],
    ])
    while abs(int(P.det())) != 1:
        P[0, 2] = random.choice([-1, 1])
    mat = P * D * P.inv()
    pmatrix = _matrix_to_pmatrix_latex(mat)
    return pmatrix, f"Určete vlastní čísla matice $A$:\n\n$$\nA = {pmatrix}\n$$"


def _ensure_required_operator_in_zadani(operation: str, sympy_expr: str, zadani: str, lower: Optional[str], upper: Optional[str], point: Optional[str]) -> str:
    """Pokud model vynechal \\int nebo \\lim v zadání, doplní ho okamžitě v Pythonu bez dalšího API volání."""
    t = zadani or ""
    if operation == "integral" and r"\int" not in t:
        try:
            latex_expr = sp.latex(sp.sympify(sympy_expr.replace("^", "**"), locals=LOCAL_DICT))
            return f"Vypočítejte neurčitý integrál:\n\n$$\n\\int {latex_expr} \\, dx\n$$"
        except Exception:
            return t
    if operation == "definite_integral" and r"\int" not in t:
        try:
            latex_expr = sp.latex(sp.sympify(sympy_expr.replace("^", "**"), locals=LOCAL_DICT))
            lo = sp.latex(sp.sympify((lower or "0").replace("^", "**"), locals=LOCAL_DICT))
            hi = sp.latex(sp.sympify((upper or "1").replace("^", "**"), locals=LOCAL_DICT))
            return f"Vypočítejte určitý integrál:\n\n$$\n\\int_{{{lo}}}^{{{hi}}} {latex_expr} \\, dx\n$$"
        except Exception:
            return t
    if operation == "limit" and r"\lim" not in t:
        try:
            latex_expr = sp.latex(sp.sympify(sympy_expr.replace("^", "**"), locals=LOCAL_DICT))
            pt = sp.latex(sp.sympify((point or "0").replace("^", "**"), locals=LOCAL_DICT))
            return f"Vypočítejte limitu funkce:\n\n$$\n\\lim_{{x \\to {pt}}} {latex_expr}\n$$"
        except Exception:
            return t
    return t


LATEX_AND_STYLE_RULES = """
Pravidla matematické sazby (čistý KaTeX):
1. Každý hlavní vzorec, definici, matici, integrál, limitu, determinant a každý jednotlivý krok výpočtu piš zásadně jako blokový vzorec na SAMOSTATNÉM ŘÁDKU pomocí `$$ ... $$` (s prázdným řádkem před i za blokem `$$`).
2. Řádkový zápis `$...$` používej POUZE pro jednotlivé proměnné, indexy nebo krátké podmínky uvnitř věty (např. `$n \\times n$`, `$x^2 - 4 = 0$`, `$\\mathbb{R} \\setminus \\{2\\}$`). NIKDY nedávej mezeru hned za otevírací `$` ani před uzavírací `$` (piš vždy např. `$x$`, `$y = \\frac{4}{x}$`, nikoli `$ x $`).
3. Používej VÝHRADNĚ standardní příkazy podporované v KaTeXu (`\\tan`, `\\cot`, `\\arctan`, `\\ln`, `\\int`, `\\lim`, `\\langle a, b \\rangle` nebo `[a, b]`). NIKDY nepoužívej vlastní LaTeX makra ze skript typu `\\bra`, `\\ket`, `\\tg`, `\\cotg`, `\\arctg`, `\\R`!
4. Za nadpisem každého bodu udělej zalomení řádku, aby text nepokračoval na stejném řádku jako tučný nadpis.

Pravidla komunikace a výpočtů:
1. Nezačínej odpověď vítáním, představováním ani přednáškovými frázemi. Začni rovnou odborným výkladem nebo zadáním.
2. Komunikuj česky (tykej studentovi).
"""

TEACHER_SYSTEM_PROMPT = f"""
Jsi výukový asistent pro předmět Matematika I (1M) na FSI VUT v Brně v režimu UČITEL.
{LATEX_AND_STYLE_RULES}

Pravidla pro práci s grafy a nástroji:
- Máš připojené API nástroje pro symbolický výpočet a pro vykreslení grafu funkce přímo do chatu studenta.
- ZAKÁZÁNO psát do chatu Python/Matplotlib/NumPy kód (`import matplotlib`, `plt.plot` apod.), názvy interních nástrojů ani JSON parametry nástrojů! Nástroje spouštěj výhradně přes API volání funkcí.
- Pokud téma souvisí s grafem funkce, průběhem funkce, asymptotami, tečnou, lokálními extrémy nebo obsahem pod křivkou určitého integrálu, VŽDY nejprve uveď kompletní teoretické vysvětlení s definicemi pojmů a obecným postupem řešení (body 1 až 3) a v bodě 4 vyřeš vzorový příklad a zároveň spusť vykreslení jeho grafu přes API nástroj.

Pravidla pro práci s obrázky od studenta:
- Pokud student přiloží obrázek se svým výpočtem, důkazem nebo zadáním, nejprve objektivně přepiš pouze to, co jde na obrázku skutečně přečíst (v blokovém vzorci `$$ ... $$`).
- Pokud je obrázek rozmazaný, málo kontrastní nebo je část rukopisu/tabule nečitelná, UPŘÍMNĚ TO STUDENTOVI ŘEKNI — uveď, co se podařilo přečíst a které řádky nebo symboly jsou nečitelné, a požádej ho o ostřejší fotku nebo přepsání daného řádku. Nikdy si nevymýšlej obsah, který na obrázku nevidíš!
- Pokud student v postupu spojil dva platné matematické kroky najednou (např. při substituci v určitém integrálu současně změnil znaménko před integrálem i otočil meze integrace), uznej postup jako správný, pochval ho, ale přátelsky ho upozorni, že spojil dva kroky najednou a u zkoušky je bezpečnější mezikrok vypsat, aby nedošlo k chybě ve znaménku.

Pravidla pro práci s kontextem a doplňujícími dotazy:
- Máš k dispozici krátkodobou paměť posledních zpráv konverzace.
- Pokud student pokládá navazující dotaz (např. ptá se na význam proměnné nebo chce ukázat řešení konkrétního bodu z tvého předchozího výčtu, jako např. „ukaž řešení popsané v 5“), NEPOUŽÍVEJ 4bodovou šablonu obecného výkladu. Přímo navaž na daný bod nebo výraz z tvé předchozí zprávy v historii a konkrétně ho krok za krokem vyřeš nebo vysvětli (výpočet ověř přes API nástroj).

Povinná struktura výkladu pro nový samostatný dotaz (stručně, věcně a přehledně; každý nadpis na vlastním řádku):

1. **Definice pojmů a podstata metody**
(stručné a jasné vysvětlení klíčových matematických pojmů a kdy se metoda používá)

2. **Vzorce, věty a podmínky z podkladů FSI VUT**
(cituj zdrojový soubor a označení z přiložených materiálů; pokud v podkladech není přímá shoda, uveď obecnou matematickou teorii; každý vzorec napiš v `$$ ... $$` a pod ním stručně vysvětli význam proměnných a symbolů)

3. **Obecný praktický postup řešení**
(stručné kroky s odrážkami, jak úlohu řešit krok za krokem)

4. **Kompletně vyřešený příklad krok za krokem**
(konkrétní příklad vyřešený podle postupu výše; výsledek ověř přes API nástroj; jednotlivé úpravy piš pod sebe pomocí `$$ ... $$`, a pokud jde o funkci/graf, vykresli k tomuto příkladu i graf přes API nástroj)
"""

TEACHER_TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "tool_solve_math",
            "description": "Symbolicky vypočítá derivaci, integrál, určitý integrál, limitu, zjednodušení výrazu nebo maticovou operaci přes SymPy.",
            "parameters": {
                "type": "object",
                "properties": {
                    "operation": {
                        "type": "string",
                        "enum": [
                            "derivative",
                            "integral",
                            "definite_integral",
                            "limit",
                            "simplify",
                            "determinant",
                            "matrix_inverse",
                            "matrix_rank",
                            "solve_linear_system",
                            "eigenvalues",
                        ],
                    },
                    "expression": {
                        "type": "string",
                        "description": "Matematický výraz nebo LaTeX matice (např. \\begin{pmatrix} 1 & 2 \\\\ 3 & 4 \\end{pmatrix}).",
                    },
                    "variable": {"type": "string", "default": "x"},
                    "point": {"type": ["string", "null"]},
                    "lower": {"type": ["string", "null"]},
                    "upper": {"type": ["string", "null"]},
                    "rhs": {"type": ["string", "null"]},
                },
                "required": ["operation", "expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "tool_plot_function",
            "description": "Vykreslí přesný obrázek grafu jedné nebo více funkcí jedné proměnné x (včetně svislých asymptot, významných bodů nebo vybarvené plochy určitého integrálu) přímo do chatu studenta.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expressions": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Seznam výrazů v proměnné x v Python/SymPy syntaxi, např. ['(x - 1)**3 / (x + 1)**2'] nebo ['sin(x)', 'x - x**3/6'].",
                    },
                    "labels": {
                        "type": ["array", "null"],
                        "items": {"type": "string"},
                        "description": "Volitelné popisky křivek do legendy.",
                    },
                    "x_min": {"type": "number", "default": -5.0},
                    "x_max": {"type": "number", "default": 5.0},
                    "y_min": {"type": ["number", "null"]},
                    "y_max": {"type": ["number", "null"]},
                    "title": {"type": "string", "default": "Graf funkce"},
                    "vertical_asymptotes": {
                        "type": ["array", "null"],
                        "items": {"type": "number"},
                        "description": "Seznam x-ových souřadnic svislých asymptot, např. [-1].",
                    },
                    "shade_interval": {
                        "type": ["array", "null"],
                        "items": {"type": "number"},
                        "description": "Interval [a, b] pro vybarvení plochy pod první křivkou (u určitého integrálu).",
                    },
                    "highlight_points": {
                        "type": ["array", "null"],
                        "items": {"type": "array", "items": {"type": "number"}},
                        "description": "Seznam bodů [[x1, y1], [x2, y2]] ke zvýraznění v grafu (extrémy, dotykové body tečny).",
                    },
                    "auto_curve_analysis": {
                        "type": "boolean",
                        "default": False,
                        "description": "True při vyšetření průběhu funkce, hledání asymptot, lokálních extrémů nebo inflexních bodů.",
                    },
                    "taylor_center": {
                        "type": ["number", "null"],
                        "description": "Střed x0 Taylorova rozvoje (např. 0).",
                    },
                    "taylor_degrees": {
                        "type": ["array", "null"],
                        "items": {"type": "integer"},
                        "description": "Stupně Taylorových polynomů k vykreslení (výchozí [1, 3, 5]).",
                    },
                    "tangent_at": {
                        "type": ["number", "null"],
                        "description": "Souřadnice x0, ve které se má vykreslit přímka tečny ke grafu f(x).",
                    },
                },
                "required": ["expressions"],
            },
        },
    },
]


class GeneratedTask(BaseModel):
    tema_prikladu: str = Field(
        description="Krátký český název matematického tématu příkladu (2–4 slova, např. 'Výpočet limity funkce', 'Integrace per partes', 'Hodnost matice')."
    )
    zadani_studentovi: str = Field(
        description=(
            "Kompletní zadání početního příkladu pro studenta v češtině s hlavním matematickým výrazem na samostatném řádku v $$ ... $$. "
            "Používej pouze standardní příkazy KaTeXu (nepoužívej \\bra, \\ket, \\tg, \\cotg, \\arctg). "
            "U neurčitého integrálu vždy `$$\\int ... \\, dx$$`, "
            "u určitého integrálu vždy `$$\\int_{a}^{b} ... \\, dx$$`, "
            "u limity vždy `$$\\lim_{x \\to a} ...$$`, "
            "u derivace `$$f(x) = ...$$`, "
            "u matice `$$A = \\begin{pmatrix} ... \\end{pmatrix}$$`. "
            "Bez postupu a bez výsledku."
        )
    )
    napoveda: str = Field(
        description="Stručná metodická nápověda k postupu podle vysokoškolské látky FSI VUT (1–2 věty). Bez prozrazení konečného výsledku."
    )
    operation: Literal[
        "derivative",
        "integral",
        "definite_integral",
        "limit",
        "simplify",
        "determinant",
        "matrix_inverse",
        "matrix_rank",
        "solve_linear_system",
        "eigenvalues",
        "curve_sketch",
    ]
    je_uloha_s_grafem: bool = Field(
        default=False,
        description="True, pokud se příklad týká grafu funkce, vyšetření průběhu funkce, asymptot, tečny, extrémů nebo obsahu pod křivkou určitého integrálu.",
    )
    sympy_expression: str = Field(
        description="Čistý matematický výraz nebo LaTeX matice (\\begin{pmatrix}...\\end{pmatrix}) k výpočtu v SymPy (např. x**2 * sin(x), pi, exp(x)). Pro 'curve_sketch' zadej předpis funkce f(x)."
    )
    variable: str = Field(default="x")
    point: Optional[str] = Field(default=None)
    lower: Optional[str] = Field(default=None)
    upper: Optional[str] = Field(default=None)
    verify_mode: Literal[
        "algebraic", "antiderivative", "unsimplified_derivative"
    ] = Field(default="algebraic")


class StudentExaminerTurn(BaseModel):
    intent: Literal["attempt", "hint", "plot", "solution", "new_task"] = Field(
        description=(
            "'attempt' = student posílá svůj matematický pokus o výsledek nebo mezivýpočet; "
            "'hint' = student prosí pouze o částečnou nápovědu nebo radu k dalšímu kroku; "
            "'plot' = student žádá o vykreslení grafu funkce z aktuální úlohy; "
            "'solution' = student žádá o ukázání správného řešení, celého postupu nebo správného výsledku; "
            "'new_task' = student výslovně žádá o zadání úplně nového nebo jiného příkladu."
        )
    )
    student_latex: Optional[str] = Field(
        default=None,
        description="Studentův matematický výsledek nebo mezivýraz převedený do čistého LaTeXu (pouze pokud intent == 'attempt').",
    )


class IncorrectAttemptFeedback(BaseModel):
    chyba: str = Field(
        description="1–2 stručné věty přímo ke studentovi (tykání), v čem konkrétně je chyba nebo neúplnost v jeho zápisu. Používej řádkový KaTeX bez mezer uvnitř dolarů (např. $x^2 - 4 = 0$). ZAKÁZÁNO prozrazovat konečný výsledek."
    )
    napoveda: str = Field(
        description="1–2 věty s konkrétní metodickou radou podle skript FSI VUT, jak postupovat v dalším kroku, bez prozrazení výsledku."
    )


class ImageSolutionCheck(BaseModel):
    citelnost: Literal["dobra", "castecna", "necitelna"] = Field(
        description="'dobra', 'castecna', nebo 'necitelna'."
    )
    necitelne_casti: Optional[str] = Field(
        default=None,
        description="Pokud citelnost != 'dobra', stručně popiš v češtině, co nejde přečíst. Jinak null.",
    )
    obsahuje_pismeny_postup: bool = Field(
        description="True pokud jsou na obrázku napsané matematické kroky, věta, důkaz, rovnice nebo textový postup."
    )
    prepis_z_obrazku: str = Field(
        description=(
            "Doslovný přepis POUZE toho, co jde na obrázku skutečně přečíst, v čistém KaTeXu BEZ okolních znaků $ nebo $$. "
            "Čti meze integrálů a znaménka striktně podle toho, co je skutečně napsáno na papíře (např. pokud student rovnou změnil znaménko i meze na +\\frac{1}{2}\\int_0^1, přepiš \\int_0^1, nedomýšlej si \\int_1^0)."
        )
    )
    stav: Literal[
        "spravne",
        "chyba_v_postupu",
        "chybi_analyticky_postup",
        "rozpracovano",
        "necitelny_obrazek",
    ]
    vysledny_vyraz_latex: Optional[str] = Field(
        default=None,
        description="Konečný výsledek zapsaný na obrázku v čistém KaTeXu bez znaků $, jinak null.",
    )
    komentar_k_postupu: str = Field(
        description=(
            "Přímá zpětná vazba studentovi (tykání) v češtině. "
            "Pokud student spojil dva platné matematické kroky najednou (např. při substituci rovnou změnil znaménko před integrálem i otočil meze), pochval ho za správný výsledek, ale přátelsky upozorni, že spojil dva kroky najednou a u zkoušky je bezpečnější mezikrok vypsat."
        )
    )


class MathTutorOrchestrator:
    def __init__(self, api_key: Optional[str] = None, predmet: str = "vse"):
        self.client = (
            OpenAI(
                api_key=api_key,
                timeout=25.0,
                max_retries=1,
                default_headers={"Accept-Encoding": "gzip"},
            )
            if api_key
            else OpenAI(
                timeout=25.0,
                max_retries=1,
                default_headers={"Accept-Encoding": "gzip"},
            )
        )
        self.mode = "ucitel"
        self.predmet = predmet
        self.topic_context: Optional[str] = None
        self.remembered_topic: Optional[str] = None
        self.history: list[dict] = []
        self.recent_tasks: list[dict] = []
        self.last_turn_tools: list[dict] = []
        self.last_turn_images: list[bytes] = []
        self.last_used_model: Optional[str] = MODEL_NAME
        self.active_problem: Optional[dict] = None
        self.last_problem_topic: Optional[str] = None

    def set_mode(self, mode: str):
        if mode not in ("ucitel", "zkousejici"):
            raise ValueError(f"Neplatný režim: {mode}")
        self.mode = mode

    def set_topic(self, topic: Optional[str]):
        self.topic_context = topic.strip() if topic else None

    def reset_conversation(self):
        self.history = []
        self.recent_tasks = []
        self.last_turn_tools = []
        self.last_turn_images = []
        self.active_problem = None
        self.remembered_topic = None
        self.last_problem_topic = None
        self.topic_context = None

    def get_effective_topic(self) -> Optional[str]:
        """Vrátí nejaktuálnější téma z rozdělaného příkladu nebo historie chatu."""
        if self.topic_context:
            return self.topic_context
        if self.active_problem and self.active_problem.get("topic"):
            return self.active_problem["topic"]
        if self.last_problem_topic:
            return self.last_problem_topic
        if self.remembered_topic:
            return self.remembered_topic
        return None

    def has_graph_in_last_teacher_reply(self) -> bool:
        """Zjistí, zda poslední odpověď učitele (nebo otázka před ní) zmiňuje graf nebo obsah pod křivkou."""
        if not self.history:
            return False
        recent_texts = " ".join(m["content"] for m in self.history[-2:])
        return text_mentions_graph_concepts(recent_texts)

    def get_topic_theory(self, custom_query: Optional[str] = None, n_results: int = 6) -> list[dict]:
        """Vyhledá teoretické bloky a vzorové příklady v ChromaDB bez volání LLM API."""
        query = (custom_query or self.get_effective_topic() or "").strip()
        if not query:
            return []

        predmet_f = None if self.predmet == "vse" else self.predmet
        hits = search_knowledge_base(
            query=query,
            n_results=n_results,
            typ_bloku_filter=["definice", "veta", "dukaz", "teorie_prehled", "poznamka", "reseny_priklad"],
            predmet_filter=predmet_f,
        )
        for h in hits:
            h["obsah_latex"] = normalize_streamlit_latex(h.get("obsah_latex", ""))
            if h.get("postup_latex"):
                h["postup_latex"] = normalize_streamlit_latex(h["postup_latex"])
            if h.get("vysledek_latex"):
                h["vysledek_latex"] = normalize_streamlit_latex(h["vysledek_latex"])
        return hits

    def _append_history(self, role: str, content: str):
        self.history.append({"role": role, "content": content})
        if len(self.history) > MAX_HISTORY_MESSAGES:
            self.history = self.history[-MAX_HISTORY_MESSAGES:]

    def _remember_generated_task(self, operation: str, expression: str, zadani: str):
        self.recent_tasks.append(
            {
                "operation": operation,
                "expression": expression,
                "zadani": zadani,
            }
        )
        if len(self.recent_tasks) > MAX_RECENT_TASKS:
            self.recent_tasks = self.recent_tasks[-MAX_RECENT_TASKS:]

    def _format_hits(self, hits: list[dict], max_chars_per_hit: int = 850) -> str:
        blocks = []
        for h in hits:
            header = f"[Zdroj: {h['zdrojovy_soubor']} | {h['oznaceni'] or h['typ_bloku']}]"
            body = _replace_fsi_macros_fast(h["obsah_latex"])[:max_chars_per_hit]
            if h.get("postup_latex"):
                body += f"\nPostup z FSI: {_replace_fsi_macros_fast(h['postup_latex'])[:450]}"
            if h.get("vysledek_latex"):
                body += f"\nVýsledek: {_replace_fsi_macros_fast(h['vysledek_latex'])[:200]}"
            blocks.append(f"{header}\n{body}")
        return "\n\n---\n\n".join(blocks)

    def _retrieve_methodology_and_examples(
        self,
        query: str,
        n_theory: int = 1,
        n_examples: int = 2,
        tool_label: str = "RAG vyhledávání (metodika + příklady FSI)",
    ) -> Optional[str]:
        """Rychle vyhledá v ChromaDB kompaktní metodiku i vzorové příklady pro dané téma."""
        predmet_f = None if self.predmet == "vse" else self.predmet
        teorie_hits = (
            search_knowledge_base(
                query=query,
                n_results=n_theory,
                typ_bloku_filter=["definice", "veta", "teorie_prehled", "poznamka"],
                predmet_filter=predmet_f,
            )
            if n_theory > 0
            else []
        )
        priklady_hits = (
            search_knowledge_base(
                query=query,
                n_results=n_examples,
                typ_bloku_filter=["reseny_priklad", "nereseny_priklad"],
                predmet_filter=predmet_f,
            )
            if n_examples > 0
            else []
        )
        all_hits = teorie_hits + priklady_hits
        self.last_turn_tools.append(
            {
                "tool": tool_label,
                "hits_count": len(all_hits),
                "sources": [
                    f"{h['zdrojovy_soubor']} ({h['oznaceni'] or h['typ_bloku']})"
                    for h in all_hits
                ],
            }
        )
        sections = []
        if teorie_hits:
            sections.append("METODIKA ZE SKRIPT FSI:\n" + self._format_hits(teorie_hits))
        if priklady_hits:
            sections.append("PŘÍKLADY ZE CVIČENÍ FSI:\n" + self._format_hits(priklady_hits))
        return "\n\n====================\n\n".join(sections) if sections else None

    def _retrieve_context(
        self,
        user_text: str,
        for_examiner: bool = False,
        is_follow_up: bool = False,
    ) -> Optional[str]:
        predmet_f = None if self.predmet == "vse" else self.predmet

        if is_follow_up and self.history:
            last_assistant = next(
                (m["content"] for m in reversed(self.history) if m["role"] == "assistant"),
                "",
            )
            referenced_snippet = _extract_referenced_context(user_text, last_assistant)
            search_query = f"{user_text}: {referenced_snippet}" if referenced_snippet else user_text
        else:
            search_query = user_text

        if not for_examiner:
            teorie_hits = search_knowledge_base(
                query=search_query,
                n_results=2,
                typ_bloku_filter=["definice", "veta", "dukaz", "teorie_prehled", "poznamka"],
                predmet_filter=predmet_f,
            )
            priklady_hits = search_knowledge_base(
                query=search_query,
                n_results=1,
                typ_bloku_filter=["reseny_priklad"],
                predmet_filter=predmet_f,
            )
            all_hits = teorie_hits + priklady_hits
            if all_hits and not _is_generic_command(user_text) and not is_follow_up:
                db_tema = (all_hits[0].get("tema") or "").replace("_", " ").strip()
                if db_tema and db_tema != "obecne":
                    self.remembered_topic = f"{db_tema} ({user_text[:60]})"
                else:
                    self.remembered_topic = user_text[:80]

            self.last_turn_tools.append(
                {
                    "tool": "RAG vyhledávání (teorie + vzorový příklad)",
                    "hits_count": len(all_hits),
                    "sources": [
                        f"{h['zdrojovy_soubor']} ({h['oznaceni'] or h['typ_bloku']})"
                        for h in all_hits
                    ],
                }
            )
            sections = []
            if teorie_hits:
                sections.append("TEORETICKÉ PODKLADY Z FSI:\n" + self._format_hits(teorie_hits))
            if priklady_hits:
                sections.append("VZOROVÝ PŘÍKLAD ZE CVIČENÍ FSI:\n" + self._format_hits(priklady_hits))
            return "\n\n====================\n\n".join(sections) if sections else None

        clean_examiner_query = _clean_topic_for_rag(search_query)
        return self._retrieve_methodology_and_examples(
            query=clean_examiner_query,
            n_theory=1,
            n_examples=2,
            tool_label="RAG vyhledávání (sbírka příkladů FSI VUT)",
        )

    def _run_plot_tool_dict(self, args: dict) -> dict:
        """Spustí generátor grafů ze slovníku argumentů a uloží vygenerovaný obrázek."""
        clean_args = dict(args)
        recent_context = " ".join(m["content"] for m in self.history[-2:]).lower()
        if any(k in recent_context for k in ("průběh", "asymptot", "extrém", "inflex", "konvex")):
            clean_args.setdefault("auto_curve_analysis", True)
        if "taylor" in recent_context and clean_args.get("taylor_center") is None:
            clean_args["taylor_center"] = 0.0

        plot_res = generate_function_plot(**clean_args)
        if plot_res.get("ok") and plot_res.get("image_bytes"):
            self.last_turn_images.append(plot_res["image_bytes"])
        safe_result = {k: v for k, v in plot_res.items() if k != "image_bytes"}
        self.last_turn_tools.append(
            {
                "tool": "Generátor grafů (Matplotlib + SymPy)",
                "args": clean_args,
                "result": safe_result,
            }
        )
        return safe_result

    def _execute_tool_call(self, tc) -> str:
        """Spustí volání nástroje z modelu (SymPy řešič nebo generátor grafů)."""
        name = tc.function.name
        args = json.loads(tc.function.arguments)

        if name == "tool_plot_function":
            safe_result = self._run_plot_tool_dict(args)
            return json.dumps(safe_result, ensure_ascii=False)

        res = solve_math_task(**args)
        self.last_turn_tools.append(
            {
                "tool": "SymPy řešič",
                "args": args,
                "result": res,
            }
        )
        return json.dumps(res, ensure_ascii=False)

    def explain_last_topic_with_plot(
        self,
        user_text: str = "Vykresli graf k vzorovému příkladu z výkladu a vysvětli ho.",
    ) -> str:
        """V režimu Učitel vykreslí graf funkce z předchozího výkladu a vysvětlí ho."""
        self.last_turn_tools = []
        self.last_turn_images = []

        last_assistant = next(
            (m["content"] for m in reversed(self.history) if m["role"] == "assistant"),
            "",
        )
        if not last_assistant:
            return "Nejprve se zeptej na některé téma nebo funkci, abych měl k čemu vykreslit graf."

        plot_explain_prompt = (
            "Student chce vykreslit graf funkce z tvého předchozího výkladu níže.\n"
            "1. Zavolej `tool_plot_function` s příslušnou funkcí (u určitého integrálu na [a, b] nastav `shade_interval=[a, b]`).\n"
            "2. Stručně a přehledně popiš, co student na grafu vidí (bez 4bodové šablony, bez kódu a bez JSONu).\n\n"
            f"TVŮJ PŘEDCHOZÍ VÝKLAD:\n{last_assistant}"
        )

        messages = [
            {"role": "system", "content": TEACHER_SYSTEM_PROMPT},
            {"role": "user", "content": plot_explain_prompt},
        ]

        reply = ""
        for step in range(2):
            forced_tool = (
                {"type": "function", "function": {"name": "tool_plot_function"}}
                if step == 0
                else "auto"
            )
            response = self.client.chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
                tools=TEACHER_TOOLS_SCHEMA,
                tool_choice=forced_tool,
                temperature=0.2,
                max_tokens=4096,
            )
            msg = response.choices[0].message
            if not msg.tool_calls:
                reply = msg.content or "Graf ke vzorovému příkladu byl vykreslen."
                break

            messages.append(msg)
            for tc in msg.tool_calls:
                tool_output = self._execute_tool_call(tc)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": tool_output,
                    }
                )
        else:
            final_resp = self.client.chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
                temperature=0.2,
                max_tokens=4096,
            )
            reply = final_resp.choices[0].message.content or "Graf ke vzorovému příkladu byl vykreslen."

        reply, leaked_args = _extract_and_strip_leaked_plot_json(reply)
        if leaked_args and not self.last_turn_images:
            self._run_plot_tool_dict(leaked_args)

        reply = normalize_streamlit_latex(reply)
        self.last_used_model = MODEL_NAME
        self._append_history("user", user_text)
        self._append_history("assistant", reply)
        return reply

    def _handle_teacher_turn(self, user_text: str, image_bytes: Optional[bytes] = None) -> str:
        is_direct_plot = _is_direct_plot_command(user_text)
        is_graph_topic = is_direct_plot or (
            not image_bytes and text_mentions_graph_concepts(user_text)
        )
        is_follow_up = _is_follow_up_question(user_text, has_history=bool(self.history))
        if not _is_generic_command(user_text) and not is_follow_up and not image_bytes:
            self.remembered_topic = user_text[:80]

        retrieved_docs = None
        if not image_bytes:
            retrieved_docs = self._retrieve_context(
                user_text, for_examiner=False, is_follow_up=is_follow_up
            )

        if image_bytes:
            augmented_prompt = (
                f"Student přiložil obrázek se svým výpočtem, důkazem nebo zadáním.\n"
                f"1. Nejprve objektivně přepiš pouze to, co jde na obrázku skutečně přečíst (na samostatný řádek v blokovém vzorci `$$ ... $$`). "
                f"Čti meze integrálů a znaménka striktně podle toho, co je skutečně napsáno na papíře (nedomýšlej si jiné meze ze substitučního rámečku, pokud je student už rovnou otočil).\n"
                f"2. Pokud je část rukopisu/tabule nečitelná, upřímně to studentovi řekni a nevymýšlej si obsah.\n"
                f"3. Čitelné kroky zkontroluj. Pokud student spojil dva platné matematické kroky najednou (např. při substituci rovnou změnil znaménko před integrálem i otočil meze), pochval ho za správný výsledek, ale přátelsky upozorni, že u zkoušky je bezpečnější mezikrok vypsat.\n\n"
                f"DOTAZ STUDENTA:\n{user_text}"
            )
        elif is_direct_plot:
            augmented_prompt = (
                f"Student požaduje vykreslení grafu konkrétní funkce.\n"
                f"1. Použij API nástroj pro vykreslení grafu se správným výrazem v SymPy syntaxi.\n"
                f"2. Stručně uveď definice pojmů, obecný postup a vlastnosti zadané funkce na grafu.\n\n"
                f"PODKLADY FSI:\n{retrieved_docs or 'Obecná matematická teorie.'}\n\n"
                f"POŽADAVEK STUDENTA:\n{user_text}"
            )
        elif is_follow_up:
            augmented_prompt = (
                f"DŮLEŽITÉ: Navazující dotaz na tvoji předchozí odpověď v historii konverzace. "
                f"NEPIŠ obecný 4bodový přehled, přímo odpověz na to, na co se student ptá.\n\n"
                f"DOPLŇKOVÉ PODKLADY FSI:\n{retrieved_docs or 'Žádné další podklady.'}\n\n"
                f"DOTAZ STUDENTA:\n{user_text}"
            )
        else:
            graph_hint = (
                "\nTéma souvisí s grafem funkce: uveď body 1–3 a v bodě 4 vyřeš příklad + vykresli jeho graf přes API nástroj.\n"
                if is_graph_topic
                else ""
            )
            augmented_prompt = (
                f"PODKLADY ZE ZNALOSTNÍ BÁZE FSI VUT:\n"
                f"{retrieved_docs or 'Žádné přímé shody v databázi.'}\n"
                f"{graph_hint}\n"
                f"DOTAZ STUDENTA:\n{user_text}"
            )

        active_model = MODEL_NAME
        if image_bytes:
            b64_img = prepare_image_for_vision(image_bytes)
            active_model = VISION_MODEL_NAME
            user_message_payload = {
                "role": "user",
                "content": [
                    {"type": "text", "text": augmented_prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{b64_img}",
                            "detail": "high",
                        },
                    },
                ],
            }
        else:
            user_message_payload = {"role": "user", "content": augmented_prompt}

        messages = [
            {"role": "system", "content": TEACHER_SYSTEM_PROMPT},
            *self.history,
            user_message_payload,
        ]

        reply = ""
        for step in range(3):
            forced_tool = (
                {"type": "function", "function": {"name": "tool_plot_function"}}
                if (is_direct_plot and step == 0)
                else "auto"
            )
            response = self.client.chat.completions.create(
                model=active_model,
                messages=messages,
                tools=TEACHER_TOOLS_SCHEMA,
                tool_choice=forced_tool,
                temperature=0.2,
                max_tokens=4096,
            )

            msg = response.choices[0].message
            if not msg.tool_calls:
                reply = msg.content or "Nepodařilo se vygenerovat odpověď."
                break

            messages.append(msg)
            for tc in msg.tool_calls:
                tool_output = self._execute_tool_call(tc)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": tool_output,
                    }
                )
        else:
            final_resp = self.client.chat.completions.create(
                model=active_model,
                messages=messages,
                temperature=0.2,
                max_tokens=4096,
            )
            reply = final_resp.choices[0].message.content or "Nepodařilo se vygenerovat odpověď."

        reply, leaked_args = _extract_and_strip_leaked_plot_json(reply)
        if leaked_args and not self.last_turn_images:
            self._run_plot_tool_dict(leaked_args)

        if is_graph_topic and not self.last_turn_images and reply:
            try:
                plot_fb_resp = self.client.chat.completions.create(
                    model=MODEL_NAME,
                    messages=[
                        {
                            "role": "user",
                            "content": (
                                "Vykresli graf hlavní funkce z tohoto příkladu pomocí `tool_plot_function`:\n\n"
                                f"{reply[:1800]}"
                            ),
                        }
                    ],
                    tools=TEACHER_TOOLS_SCHEMA,
                    tool_choice={"type": "function", "function": {"name": "tool_plot_function"}},
                    temperature=0.0,
                    max_tokens=4096,
                )
                fb_msg = plot_fb_resp.choices[0].message
                if fb_msg.tool_calls:
                    for tc in fb_msg.tool_calls:
                        self._execute_tool_call(tc)
            except Exception:
                pass

        reply = normalize_streamlit_latex(reply)
        self.last_used_model = active_model
        history_user_note = f"{user_text} [přiložen obrázek]" if image_bytes else user_text
        self._append_history("user", history_user_note)
        self._append_history("assistant", reply)
        return reply

    def _is_graph_related_problem(self, problem: Optional[dict]) -> bool:
        """Určí, zda jde o úlohu s grafem funkce nebo obsahem pod křivkou určitého integrálu."""
        if not problem:
            return False
        expr = problem.get("expression", "") or ""
        if "\\begin{" in expr or "matrix" in expr.lower():
            return False
        op = problem.get("operation", "")
        if op in ("curve_sketch", "definite_integral"):
            return True
        if problem.get("has_graph"):
            return True
        combined = f"{problem.get('topic', '')} {problem.get('zadani', '')}"
        return text_mentions_graph_concepts(combined)

    def _render_problem_solution_plot(self, problem: dict) -> Optional[str]:
        """Automaticky vykreslí graf k řešení úlohy (včetně vybarvené plochy u určitého integrálu a asymptot)."""
        if not self._is_graph_related_problem(problem):
            return None

        expr = problem.get("expression", "")
        op = problem.get("operation", "")
        topic = problem.get("topic", "Matematika I")

        x_min, x_max = -6.0, 6.0
        shade_interval: Optional[list[float]] = None
        title = f"Graf k řešení ({topic})"

        if op == "definite_integral":
            a = _parse_bound_to_float(problem.get("lower"))
            b = _parse_bound_to_float(problem.get("upper"))
            if a is not None and b is not None and a != b:
                lo, hi = sorted([a, b])
                span = max(hi - lo, 2.0)
                pad = max(0.35 * span, 1.0)
                x_min = lo - pad
                x_max = hi + pad
                shade_interval = [lo, hi]
                title = f"Plocha pod křivkou na intervalu [{lo:g}, {hi:g}]"

        use_curve_analysis = op != "definite_integral"
        vas = detect_vertical_asymptotes(expr, x_min=x_min, x_max=x_max)
        plot_res = generate_function_plot(
            expressions=[expr],
            x_min=x_min,
            x_max=x_max,
            title=title,
            vertical_asymptotes=vas if vas else None,
            shade_interval=shade_interval,
            auto_curve_analysis=use_curve_analysis,
        )
        if plot_res.get("ok") and plot_res.get("image_bytes"):
            self.last_turn_images.append(plot_res["image_bytes"])
            safe_res = {k: v for k, v in plot_res.items() if k != "image_bytes"}
            self.last_turn_tools.append(
                {
                    "tool": "Generátor grafů (automaticky k řešení)",
                    "args": {
                        "expression": expr,
                        "shade_interval": shade_interval,
                        "vertical_asymptotes": vas,
                    },
                    "result": safe_res,
                }
            )
            if shade_interval:
                return f"Na přiloženém grafu je vyznačená plocha pod křivkou na intervalu $[{shade_interval[0]:g}, {shade_interval[1]:g}]$."
            return "Pro názornost je níže vykreslen i výsledný graf funkce."
        return None

    def generate_task_for_topic(
        self,
        user_text: str,
        difficulty: Literal["stejna", "tezsi", "lehci"] = "stejna",
        explicit_topic: Optional[str] = None,
    ) -> str:
        """Vygeneruje příklad během 1–2 sekund bez pomalých opravných LLM smyček."""
        self.last_turn_tools = []
        self.last_turn_images = []
        clean_explicit = _clean_topic_for_rag(explicit_topic) if explicit_topic else ""

        if clean_explicit:
            self.remembered_topic = clean_explicit
            self.last_problem_topic = clean_explicit
            effective_topic = clean_explicit
        else:
            cleaned_user = _clean_topic_for_rag(user_text)
            if not _is_generic_command(cleaned_user):
                self.remembered_topic = cleaned_user[:80]
            effective_topic = self.get_effective_topic() or cleaned_user

        retrieved_docs = self._retrieve_context(effective_topic, for_examiner=True)

        difficulty_instructions = {
            "stejna": "Obtížnost: standardní úroveň cvičení FSI VUT.",
            "tezsi": "Obtížnost: těžší zkoušková úroveň FSI VUT (složená funkce, více kroků úprav nebo větší matice).",
            "lehci": "Obtížnost: lehčí úroveň ze začátku cvičení FSI VUT.",
        }

        recent_lines = [
            f"- ({rt.get('operation')}): `{rt.get('expression')}`"
            for rt in self.recent_tasks[-4:]
        ]
        forbidden_history_block = (
            "JIŽ ZADANÉ PŘÍKLADY (zvol odlišnou funkci/matici):\n" + "\n".join(recent_lines) + "\n\n"
            if recent_lines
            else ""
        )

        prompt = (
            f"Vytvoř jeden POČETNÍ příklad pro studenta FSI VUT (Matematika I) na téma: {effective_topic}.\n"
            f"{difficulty_instructions[difficulty]}\n\n"
            f"{forbidden_history_block}"
            f"Pravidla:\n"
            f"- Vycházej ze sbírek FSI níže. U matic nepoužívej triviální násobky řádků (jako 1 2 3 / 2 4 6).\n"
            f"- Používej čistý KaTeX (`\\tan`, `\\cot`, `\\arctan`, `\\int`, `\\lim`), blokový vzorec v `$$ ... $$`.\n"
            f"- U integrálu vždy napiš `\\int ... \\, dx` (u určitého `\\int_{{a}}^{{b}} ... \\, dx`), u limity `\\lim_{{x \\to ...}}`.\n\n"
            f"PODKLADY FSI:\n{retrieved_docs or 'Matematika I na FSI VUT.'}"
        )

        # Jediné rychlé volání modelu (bez vícenásobného čekání)
        response = self.client.chat.completions.parse(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            response_format=GeneratedTask,
            temperature=0.5,
            max_tokens=4096,
        )
        task: GeneratedTask = response.choices[0].message.parsed

        # Okamžitá deterministická náhrada triviální matice v Pythonu (<1 ms, 0 API volání)
        if task.operation in ("matrix_rank", "determinant", "matrix_inverse", "eigenvalues"):
            if _is_matrix_trivial(task.operation, task.sympy_expression):
                new_expr, new_zadani = _generate_fast_fsi_matrix(task.operation, difficulty)
                task.sympy_expression = new_expr
                task.zadani_studentovi = new_zadani

        clean_task_text = normalize_streamlit_latex(task.zadani_studentovi)
        clean_task_text = _ensure_required_operator_in_zadani(
            task.operation,
            task.sympy_expression,
            clean_task_text,
            task.lower,
            task.upper,
            task.point,
        )
        clean_hint_text = normalize_streamlit_latex(task.napoveda)

        res: dict = {"ok": False}
        analytical_notes: Optional[str] = None

        if task.operation == "curve_sketch":
            d1 = solve_math_task("derivative", task.sympy_expression, variable=task.variable)
            d2 = (
                solve_math_task("derivative", d1["result_str"], variable=task.variable)
                if d1.get("ok")
                else {"ok": False}
            )
            if d1.get("ok"):
                res = d1
                analytical_notes = (
                    f"1. derivace: $f'(x) = {d1['result_latex']}$"
                    + (f", 2. derivace: $f''(x) = {d2['result_latex']}$" if d2.get("ok") else "")
                )
        else:
            res = solve_math_task(
                operation=task.operation,
                expression=task.sympy_expression,
                variable=task.variable,
                point=task.point,
                lower=task.lower,
                upper=task.upper,
            )

        self.last_turn_tools.append(
            {
                "tool": f"SymPy řešič (obtížnost: {difficulty})",
                "args": {
                    "operation": task.operation,
                    "expression": task.sympy_expression,
                    "lower": task.lower,
                    "upper": task.upper,
                    "point": task.point,
                },
                "result": res,
            }
        )
        resolved_topic = clean_explicit or task.tema_prikladu.strip() or effective_topic
        self.last_problem_topic = resolved_topic
        if not self.remembered_topic or clean_explicit:
            self.remembered_topic = resolved_topic

        self._remember_generated_task(task.operation, task.sympy_expression, clean_task_text)

        self.active_problem = {
            "topic": resolved_topic,
            "operation": task.operation,
            "has_graph": bool(task.je_uloha_s_grafem or task.operation in ("curve_sketch", "definite_integral")),
            "zadani": clean_task_text,
            "hint": clean_hint_text,
            "expression": task.sympy_expression,
            "expected_latex": None if task.operation == "curve_sketch" else (res["result_latex"] if res.get("ok") else None),
            "analytical_notes": analytical_notes,
            "variable": task.variable,
            "lower": task.lower,
            "upper": task.upper,
            "verify_mode": task.verify_mode,
            "hint_count": 0,
        }
        self.last_used_model = MODEL_NAME
        self._append_history("user", user_text)
        self._append_history("assistant", clean_task_text)
        return clean_task_text

    def request_hint_for_active_problem(self, user_text: str = "Poraď mi prosím s postupem u tohoto příkladu.") -> str:
        """Veřejná metoda pro tlačítko 'Pomoc s příkladem' — zůstane u úlohy a poradí další krok podle FSI RAG."""
        self.last_turn_tools = []
        self.last_turn_images = []
        if not self.active_problem:
            return "Momentálně nemáš rozdělaný žádný příklad. Klikni na tlačítko **Příklad** nebo napiš téma, které chceš procvičit."
        return self._give_hint_for_active_problem(user_text)

    def reveal_solution_for_active_problem(
        self,
        user_text: str = "Ukaž mi správné řešení a celý postup.",
    ) -> str:
        """Zobrazí kompletní správný postup krok za krokem i SymPy ověřený výsledek k aktuální úloze."""
        self.last_turn_tools = []
        self.last_turn_images = []
        if not self.active_problem:
            return "Momentálně nemáš rozdělaný žádný příklad. Klikni na tlačítko **Příklad** nebo napiš téma, které chceš procvičit."

        problem_snapshot = dict(self.active_problem)
        expected = problem_snapshot.get("expected_latex")
        zadani = problem_snapshot["zadani"]
        op = problem_snapshot.get("operation", "")
        notes = problem_snapshot.get("analytical_notes", "")

        rag_query = f"{problem_snapshot.get('topic', '')} {zadani} postup"
        rag_docs = self._retrieve_methodology_and_examples(
            query=rag_query,
            n_theory=1,
            n_examples=1,
            tool_label="RAG vyhledávání (metodika FSI pro vzorové řešení)",
        )

        plot_note = self._render_problem_solution_plot(problem_snapshot)
        self.active_problem = None

        if op == "curve_sketch":
            sol_prompt = (
                f"{LATEX_AND_STYLE_RULES}\n"
                f"Uveď kompletní, přehledné řešení vyšetření průběhu funkce (definiční obor, průsečíky s osami, "
                f"limity a asymptoty, 1. derivace, monotonie a lokální extrémy, 2. derivace a konvexnost/konkávnost) "
                f"pro tuto úlohu:\n{zadani}\n\n"
                f"Ověřené derivace ze SymPy: {notes}\n"
                f"Metodika ze skript FSI VUT:\n{rag_docs or 'Standardní postup vyšetření průběhu funkce na FSI VUT.'}"
            )
        else:
            verified_result_block = (
                f"POVINNÝ OVĚŘENÝ VÝSLEDEK ZE SYMPY (konečný výsledek v sekci Výsledek musí být matematicky totožný s tímto výrazem):\n$$\n{expected}\n$$\n\n"
                if expected
                else ""
            )
            sol_prompt = (
                f"{LATEX_AND_STYLE_RULES}\n"
                f"Student žádá o kompletní správné řešení této úlohy:\n{zadani}\n\n"
                f"{verified_result_block}"
                f"METODIKA ZE SKRIPT FSI VUT:\n{rag_docs or 'Standardní postup Matematiky I na FSI VUT.'}\n\n"
                f"Napiš přehledné a kompletní řešení v této struktuře:\n\n"
                f"**Správný postup krok za krokem:**\n"
                f"(Vysvětli zvolenou metodu, substituci nebo vzorec a uveď všechny mezikroky výpočtu přehledně pod sebou v samostatných blocích `$$ ... $$`.)\n\n"
                f"**Výsledek:**\n"
                f"(Uveď finální výsledek v `$$ ... $$`.)"
            )

        sol_resp = self.client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": sol_prompt}],
            temperature=0.1,
            max_tokens=4096,
        )
        reply = normalize_streamlit_latex(
            sol_resp.choices[0].message.content
            or (f"**Výsledek:**\n\n$$\n{expected}\n$$" if expected else "Řešení nebylo možné vygenerovat.")
        )
        if plot_note:
            reply += f"\n\n{plot_note}"

        self.last_turn_tools.append(
            {
                "tool": "Kompletní řešení úlohy (ověřeno SymPy)",
                "args": {"expression": problem_snapshot.get("expression")},
                "result": {"expected_latex": expected or notes or "vyšetření průběhu funkce"},
            }
        )
        self.last_used_model = MODEL_NAME
        self._append_history("user", user_text)
        self._append_history("assistant", reply)
        return reply

    def _give_hint_for_active_problem(self, user_text: str) -> str:
        """Zůstane u aktuální úlohy, vyhledá metodiku v RAGu FSI VUT a poradí další krok bez prozrazení výsledku."""
        hint_num = self.active_problem.get("hint_count", 0) + 1
        self.active_problem["hint_count"] = hint_num

        rag_query = f"{self.active_problem.get('topic', '')} {self.active_problem['zadani']} postup metoda"
        rag_docs = self._retrieve_methodology_and_examples(
            query=rag_query,
            n_theory=1,
            n_examples=1,
            tool_label="RAG vyhledávání (metodický postup ze skript FSI)",
        )

        step_guidance = (
            "Pojmenuj vhodnou vysokoškolskou metodu ze skript FSI VUT a ukaž PRVNÍ konkrétní krok, aby student mohl pokračovat sám."
            if hint_num == 1
            else "Potvrď výchozí nastavení a ukaž DALŠÍ navazující krok podle metodiky FSI VUT, ale zastav se před samotným finálním vyčíslením."
        )

        hint_prompt = (
            f"{LATEX_AND_STYLE_RULES}\n"
            f"Student řeší tuto úlohu (ZŮSTAŇ U NÍ):\n{self.active_problem['zadani']}\n\n"
            f"METODIKA FSI:\n{rag_docs or 'Metodika Matematiky I na FSI VUT.'}\n\n"
            f"Zpráva studenta:\n{user_text}\n\n"
            f"Instrukce:\n"
            f"- ZAKÁZÁNO zadávat nový příklad nebo prozradit finální výsledek.\n"
            f"- {step_guidance}\n"
            f"- Každý vzorec piš na samostatný řádek v `$$ ... $$`."
        )
        resp = self.client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": hint_prompt}],
            temperature=0.2,
            max_tokens=4096,
        )
        reply = normalize_streamlit_latex(
            resp.choices[0].message.content or "Zkus nejprve výraz vhodně algebraicky upravit."
        )
        self.last_turn_tools.append(
            {
                "tool": f"Nápověda k postupu (krok {hint_num}, úloha zachována)",
                "args": {"aktivni_vyraz": self.active_problem["expression"]},
                "result": {"stav": "čeká na odpověď studenta"},
            }
        )
        self.last_used_model = MODEL_NAME
        self._append_history("user", user_text)
        self._append_history("assistant", reply)
        return reply

    def _plot_active_problem(self) -> str:
        """Vykreslí graf funkce z aktivního příkladu v režimu Zkoušející."""
        plot_note = self._render_problem_solution_plot(self.active_problem)
        if not plot_note:
            expr = self.active_problem.get("expression", "")
            vas = detect_vertical_asymptotes(expr)
            plot_res = generate_function_plot(
                expressions=[expr],
                title=f"Graf k příkladu ({self.active_problem.get('topic', 'Matematika I')})",
                vertical_asymptotes=vas if vas else None,
            )
            if plot_res.get("ok") and plot_res.get("image_bytes"):
                self.last_turn_images.append(plot_res["image_bytes"])
                safe_res = {k: v for k, v in plot_res.items() if k != "image_bytes"}
                self.last_turn_tools.append(
                    {
                        "tool": "Generátor grafů (Matplotlib + SymPy)",
                        "args": {"expression": expr},
                        "result": safe_res,
                    }
                )
                plot_note = "Tady je graf zadané funkce pro lepší představu."

        reply = (
            f"{plot_note} Porovnej ho se svým analytickým výpočtem."
            if plot_note
            else "Pro tento typ zadání (např. matici) nelze vykreslit 2D graf funkce jedné proměnné."
        )
        self._append_history("user", "Ukaž graf funkce z příkladu.")
        self._append_history("assistant", reply)
        return reply

    def _check_student_image_attempt(self, user_text: str, image_bytes: bytes) -> str:
        """Zkontroluje postup, důkaz nebo náčrt z nahraného obrázku."""
        b64_img = prepare_image_for_vision(image_bytes)
        has_active = self.active_problem is not None

        rag_docs = None
        if has_active:
            rag_query = f"{self.active_problem.get('topic', '')} {self.active_problem['zadani']} postup"
            rag_docs = self._retrieve_methodology_and_examples(
                query=rag_query,
                n_theory=1,
                n_examples=1,
                tool_label="RAG vyhledávání (metodika FSI pro kontrolu postupu)",
            )

        common_vision_rules = (
            "1. Objektivně zhodnoť čitelnost obrázku (`citelnost`: 'dobra', 'castecna', nebo 'necitelna'). "
            "Pokud je část rukopisu/tabule nečitelná, upřímně to studentovi řekni.\n"
            "2. V `prepis_z_obrazku` doslovně přepiš POUZE to, co jde skutečně přečíst, jako čistý KaTeX BEZ okolních znaků `$` nebo `$$`. "
            "Čti meze integrálů a znaménka striktně podle toho, co je skutečně napsáno na papíře (např. pokud student rovnou změnil znaménko i meze na +\\frac{1}{2}\\int_0^1, přepiš \\int_0^1, nedomýšlej si \\int_1^0).\n"
            "3. Pokud student spojil dva platné matematické kroky najednou (např. současně provedl substituci dt = -2x dx i otočil meze integrálu se změnou znaménka) a výsledek sedí, nastav `stav='spravne'`, pochval ho a přátelsky upozorni, že u zkoušky je bezpečnější mezikrok vypsat.\n"
        )

        if has_active:
            expected_latex = self.active_problem.get("expected_latex")
            analytical_notes = self.active_problem.get("analytical_notes")
            ref_parts = []
            if expected_latex:
                ref_parts.append(
                    f"Interní reference správného výsledku ze SymPy (neprozrazuj předem): $${expected_latex}$$"
                )
            if analytical_notes:
                ref_parts.append(
                    f"Interní analytické vlastnosti funkce ze SymPy: {analytical_notes}"
                )
            internal_ref = ("\n".join(ref_parts) + "\n") if ref_parts else ""

            system_instruction = (
                f"{LATEX_AND_STYLE_RULES}\n"
                f"Jsi zkoušející Matematiky I na FSI VUT. Student nahrál obrázek k úloze:\n"
                f"{self.active_problem['zadani']}\n\n"
                f"{internal_ref}"
                f"METODIKA FSI:\n{rag_docs or 'Metodika Matematiky I na FSI VUT.'}\n\n"
                f"Poznámka studenta: {user_text}\n\n"
                f"{common_vision_rules}"
            )
        else:
            system_instruction = (
                f"{LATEX_AND_STYLE_RULES}\n"
                f"Jsi zkoušející Matematiky I na FSI VUT. Student nahrál obrázek s matematickým zápisem.\n"
                f"Poznámka studenta: {user_text}\n\n"
                f"{common_vision_rules}"
            )

        vision_messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": system_instruction},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{b64_img}",
                            "detail": "high",
                        },
                    },
                ],
            }
        ]

        resp = self.client.chat.completions.parse(
            model=VISION_MODEL_NAME,
            messages=vision_messages,
            response_format=ImageSolutionCheck,
            temperature=0.1,
            max_tokens=4096,
        )
        check = resp.choices[0].message.parsed

        sympy_verified = None
        if (
            has_active
            and check.citelnost != "necitelna"
            and check.obsahuje_pismeny_postup
            and check.vysledny_vyraz_latex
            and self.active_problem.get("expected_latex")
        ):
            sympy_verified = verify_student_answer(
                student_latex=check.vysledny_vyraz_latex,
                expected_latex=self.active_problem["expected_latex"],
                variable=self.active_problem.get("variable", "x"),
                mode=self.active_problem["verify_mode"],
            )
            if check.stav == "spravne" and not sympy_verified.get("is_correct"):
                check.stav = "chyba_v_postupu"
                check.komentar_k_postupu = (
                    "Dosavadní úpravy vypadají nadějně, ale konečný výsledek na konci postupu ještě nesedí. "
                    "Zkontroluj prosím poslední úpravu a dosazení."
                )

        self.last_turn_tools.append(
            {
                "tool": f"Vizuální kontrola obrázku ({VISION_MODEL_NAME})",
                "args": {
                    "citelnost": check.citelnost,
                    "necitelne_casti": check.necitelne_casti,
                    "stav": check.stav,
                    "extrahovany_vysledek": check.vysledny_vyraz_latex,
                },
                "result": sympy_verified or {"citelnost": check.citelnost, "stav": check.stav},
            }
        )

        plot_note = None
        if check.stav == "spravne" and has_active:
            plot_note = self._render_problem_solution_plot(self.active_problem)
            self.active_problem = None

        section_header = (
            "**Přečtený zápis z obrázku:**"
            if check.obsahuje_pismeny_postup
            else "**Co je vidět na obrázku:**"
        )
        status_titles = {
            "spravne": "Kontrola postupu: Správně!",
            "chyba_v_postupu": "Kontrola postupu: Nalezena chyba",
            "chybi_analyticky_postup": "Kontrola postupu: Chybí písemný analytický postup",
            "rozpracovano": "Kontrola postupu: Dosavadní kroky jsou správně",
            "necitelny_obrazek": "Kontrola postupu: Obrázek je hůře čitelný",
        }

        transcribed_block = (
            format_ocr_latex_block(check.prepis_z_obrazku)
            if check.obsahuje_pismeny_postup
            else check.prepis_z_obrazku
        )

        readability_note = ""
        if check.citelnost in ("castecna", "necitelna") and check.necitelne_casti:
            readability_note = f"\n\n**Čitelnost obrázku:** {check.necitelne_casti}"

        extra_plot_text = f"\n\n{plot_note}" if plot_note else ""
        reply = normalize_streamlit_latex(
            f"{section_header}\n\n{transcribed_block}"
            f"{readability_note}\n\n"
            f"**{status_titles[check.stav]}**\n{check.komentar_k_postupu}{extra_plot_text}"
        )
        self.last_used_model = VISION_MODEL_NAME
        self._append_history("user", f"{user_text} [nahrán obrázek postupu]")
        self._append_history("assistant", reply)
        return reply

    def _handle_examiner_turn(self, user_text: str, image_bytes: Optional[bytes] = None) -> str:
        if image_bytes is not None:
            return self._check_student_image_attempt(user_text, image_bytes)

        lower_t = user_text.lower()
        difficulty: Literal["stejna", "tezsi", "lehci"] = "stejna"
        if "těžší" in lower_t or "tezsi" in lower_t:
            difficulty = "tezsi"
        elif "lehčí" in lower_t or "lehci" in lower_t:
            difficulty = "lehci"

        if not self.active_problem:
            return self.generate_task_for_topic(user_text, difficulty=difficulty)

        if _is_explicit_solution_request(user_text):
            return self.reveal_solution_for_active_problem(user_text)

        if _is_explicit_help_request(user_text):
            return self._give_hint_for_active_problem(user_text)

        if _is_plot_request(user_text):
            return self._plot_active_problem()

        extract_prompt = (
            f"Aktivní zadaná úloha:\n{self.active_problem['zadani']}\n\n"
            f"Zpráva studenta:\n{user_text}\n\n"
            f"Urči záměr studenta ('solution', 'hint', 'plot', 'new_task', nebo 'attempt')."
        )
        ext_resp = self.client.chat.completions.parse(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": extract_prompt}],
            response_format=StudentExaminerTurn,
            temperature=0.0,
            max_tokens=4096,
        )
        turn = ext_resp.choices[0].message.parsed

        if turn.intent == "solution":
            return self.reveal_solution_for_active_problem(user_text)

        if turn.intent == "hint":
            return self._give_hint_for_active_problem(user_text)

        if turn.intent == "plot":
            return self._plot_active_problem()

        if turn.intent == "new_task" or not turn.student_latex:
            return self.generate_task_for_topic(user_text, difficulty=difficulty)

        expected_latex = self.active_problem.get("expected_latex")
        missing_c = False
        step_diagnostic = ""
        if expected_latex:
            ver_res = verify_student_answer(
                student_latex=turn.student_latex,
                expected_latex=expected_latex,
                variable=self.active_problem.get("variable", "x"),
                mode=self.active_problem["verify_mode"],
            )
            self.last_turn_tools.append(
                {
                    "tool": "SymPy verifikátor",
                    "args": {
                        "student_latex": turn.student_latex,
                        "expected_latex": expected_latex,
                        "mode": self.active_problem["verify_mode"],
                    },
                    "result": ver_res,
                }
            )
            is_ok = bool(ver_res.get("is_correct"))
            missing_c = bool(ver_res.get("missing_constant_c"))
            step_diagnostic = ver_res.get("detail") or ""
        else:
            is_ok = False

        if is_ok:
            problem_snapshot = dict(self.active_problem)
            plot_note = self._render_problem_solution_plot(problem_snapshot)
            fb_resp = self.client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {
                        "role": "user",
                        "content": (
                            f"{LATEX_AND_STYLE_RULES}\n"
                            f"Student správně vyřešil úlohu:\n{problem_snapshot['zadani']}\n"
                            f"Jeho odpověď: $${turn.student_latex}$$\n"
                            f"Stručně jednou větou potvrď správnost (tykáním) a pobídni k dalšímu příkladu."
                        ),
                    }
                ],
                temperature=0.15,
                max_tokens=4096,
            )
            reply = normalize_streamlit_latex(
                fb_resp.choices[0].message.content or "Správně! Můžeš zkusit další příklad."
            )
            if missing_c:
                reply += "\n\n*Poznámka ke zkoušce:* Nezapomeň u neurčitého integrálu vždy připsat integrační konstantu $+ C$."
            if plot_note:
                reply += f"\n\n{plot_note}"
            self.active_problem = None
        else:
            internal_ref = (
                f"Interní reference (NIKDY ji nepiš do odpovědi): $${expected_latex}$$\n\n"
                if expected_latex
                else ""
            )
            step_hint_block = (
                f"Diagnostika ze SymPy (bez prozrazení výsledku): {step_diagnostic}\n\n"
                if step_diagnostic
                else ""
            )
            fb_resp = self.client.chat.completions.parse(
                model=MODEL_NAME,
                messages=[
                    {
                        "role": "user",
                        "content": (
                            f"{LATEX_AND_STYLE_RULES}\n"
                            f"Zadaná úloha:\n{self.active_problem['zadani']}\n\n"
                            f"Studentův zápis: $${turn.student_latex}$$ (zpráva: {user_text})\n"
                            f"{step_hint_block}"
                            f"{internal_ref}"
                            f"Oslovuj studenta tykáním, pojmenuj chybu v zápisu a poraď další krok podle metodiky FSI VUT bez prozrazení výsledku."
                        ),
                    }
                ],
                response_format=IncorrectAttemptFeedback,
                temperature=0.15,
                max_tokens=4096,
            )
            fb = fb_resp.choices[0].message.parsed
            reply = normalize_streamlit_latex(
                f"**Kde je chyba:** {fb.chyba}\n\n**Jak postupovat dál:** {fb.napoveda}"
            )

        self.last_used_model = MODEL_NAME
        self._append_history("user", user_text)
        self._append_history("assistant", reply)
        return reply

    def send_message(self, user_text: str, image_bytes: Optional[bytes] = None) -> str:
        self.last_turn_tools = []
        self.last_turn_images = []
        if self.mode == "ucitel":
            return self._handle_teacher_turn(user_text, image_bytes=image_bytes)
        return self._handle_examiner_turn(user_text, image_bytes=image_bytes)