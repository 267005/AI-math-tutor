from concurrent.futures import ThreadPoolExecutor
import datetime
import inspect
import random
import re
from typing import Optional
from pydantic import BaseModel, Field

from core.math_verifier import solve_math_task, verify_student_answer
from core.orchestrator import (
    LATEX_AND_STYLE_RULES,
    MODEL_NAME,
    GeneratedTask,
    MathTutorOrchestrator,
    normalize_streamlit_latex,
)
from core.plot_generator import (
    detect_vertical_asymptotes,
    generate_function_plot,
)

try:
    from core.plot_generator import (
        detect_critical_and_inflection_points,
        detect_oblique_asymptotes,
    )
except ImportError:
    detect_critical_and_inflection_points = None
    detect_oblique_asymptotes = None

from core.rag_retriever import search_knowledge_base

MOCK_EXAM_TOPICS = [
    {
        "number": 1,
        "topic_name": "Limita funkce nebo posloupnosti",
        "rag_queries": [
            "limita funkce neurčitý výraz L'Hospitalovo pravidlo",
            "limita posloupnosti Eulerovo číslo e",
            "limita goniometrické funkce substituce",
        ],
        "allowed_ops": ("limit",),
    },
    {
        "number": 2,
        "topic_name": "Derivace funkce",
        "rag_queries": [
            "derivace složené funkce součin podíl",
            "derivace cyklometrické logaritmické funkce",
            "derivace exponenciální funkce",
        ],
        "allowed_ops": ("derivative",),
    },
    {
        "number": 3,
        "topic_name": "Integrální počet (neurčitý / určitý integrál)",
        "rag_queries": [
            "neurčitý integrál substituce per partes",
            "určitý integrál Newtonova Leibnizova formule",
            "integrace racionální funkce parciální zlomky",
        ],
        "allowed_ops": ("integral", "definite_integral"),
    },
    {
        "number": 4,
        "topic_name": "Vyšetření průběhu funkce",
        "rag_queries": [
            "průběh funkce definiční obor asymptoty",
            "lokální extrémy monotonie první derivace",
            "konvexnost konkávnost inflexní body racionální funkce",
        ],
        "allowed_ops": ("curve_sketch",),
    },
    {
        "number": 5,
        "topic_name": "Matice a determinanty",
        "rag_queries": [
            "determinant matice 3x3 Sarrusovo pravidlo",
            "inverzní matice 3x3 Gaussova eliminace",
            "hodnost matice elementární řádkové úpravy",
        ],
        "allowed_ops": ("determinant", "matrix_inverse", "matrix_rank"),
    },
]


class MockExamBlueprint(BaseModel):
    okruh_1_limita: GeneratedTask = Field(
        description="1. příklad na výpočet limity funkce nebo posloupnosti (operation='limit')."
    )
    okruh_2_derivace: GeneratedTask = Field(
        description="2. příklad na výpočet derivace funkce jedné proměnné (operation='derivative')."
    )
    okruh_3_integral: GeneratedTask = Field(
        description="3. příklad na výpočet neurčitého nebo určitého integrálu (operation='integral' nebo 'definite_integral')."
    )
    okruh_4_prubeh: GeneratedTask = Field(
        description="4. příklad na vyšetření průběhu racionální nebo elementární funkce — student má určit definiční obor, asymptoty a lokální extrémy (operation='curve_sketch', je_uloha_s_grafem=True)."
    )
    okruh_5_matice: GeneratedTask = Field(
        description="5. příklad z lineární algebry: determinant 3x3, inverzní matice nebo hodnost matice (operation='determinant', 'matrix_inverse' nebo 'matrix_rank')."
    )


class SingleProblemGrading(BaseModel):
    body: float = Field(
        description="Získané body v intervalu 0.0 až 2.0."
    )
    hodnoceni_kratke: str = Field(
        description="1–2 stručné věty ke studentově odpovědi (tykání): co bylo správně nebo kde nastala chyba."
    )
    postup_reseni: str = Field(
        description=(
            "Stručný a přehledný postup řešení krok za krokem v češtině (3–5 kroků). "
            "Komentáře piš jako běžný český text (krátké vzorce v textu piš výhradně pomocí $...$) "
            "a každý hlavní výpočet dej na samostatný řádek do $$ ... $$. "
            "NIKDY nepoužívej \\begin{aligned} ani jiné znaky než $ pro ohraničení matematiky."
        )
    )


def _call_plot_generator_safe(**kwargs) -> dict:
    """Zavolá generate_function_plot pouze s parametry, které aktuální verze funkce podporuje."""
    supported = inspect.signature(generate_function_plot).parameters
    filtered_kwargs = {k: v for k, v in kwargs.items() if k in supported}
    return generate_function_plot(**filtered_kwargs)


def _normalize_expr_key(expr: str) -> str:
    """Normalizuje výraz pro rychlou kontrolu duplicit napříč testy."""
    return re.sub(r"\s+", "", (expr or "").lower())


def _is_duplicate_exam_task(orch: MathTutorOrchestrator, expr: str) -> bool:
    """Zjistí, zda už výraz zazněl v předchozích testech nebo cvičných příkladech."""
    key = _normalize_expr_key(expr)
    if not key:
        return False
    used_keys = getattr(orch, "_mock_exam_used_expressions", set())
    if key in used_keys:
        return True
    for rt in getattr(orch, "recent_tasks", []):
        if _normalize_expr_key(rt.get("expression", "")) == key:
            return True
    return False


def _remember_exam_expression(orch: MathTutorOrchestrator, expr: str) -> None:
    """Uloží výraz do paměti orchestrátoru, aby se v dalším testu neopakoval."""
    key = _normalize_expr_key(expr)
    if not key:
        return
    used_keys = getattr(orch, "_mock_exam_used_expressions", None)
    if used_keys is None:
        used_keys = set()
        setattr(orch, "_mock_exam_used_expressions", used_keys)
    used_keys.add(key)


def _verify_and_build_problem_entry(
    spec: dict,
    task: GeneratedTask,
) -> tuple[bool, dict]:
    """Ověří vygenerovaný příklad v SymPy a vrátí připravený záznam úlohy."""
    op = task.operation
    if op not in spec["allowed_ops"]:
        op = spec["allowed_ops"][0]

    expr = task.sympy_expression
    var = task.variable or "x"

    if op == "curve_sketch":
        d1 = solve_math_task("derivative", expr, variable=var)
        if not d1.get("ok"):
            return False, {"error": d1.get("error", "Nelze zderivovat funkci.")}
        d2 = solve_math_task("derivative", d1["result_str"], variable=var)
        vas = detect_vertical_asymptotes(expr)
        oblique = detect_oblique_asymptotes(expr) if detect_oblique_asymptotes is not None else []
        crit = (
            detect_critical_and_inflection_points(expr)
            if detect_critical_and_inflection_points is not None
            else {"extrema": [], "inflections": []}
        )
        analytical_summary = (
            f"1. derivace: $f'(x) = {d1['result_latex']}$; "
            + (f"2. derivace: $f''(x) = {d2['result_latex']}$; " if d2.get("ok") else "")
            + f"svislé asymptoty x = {vas if vas else 'žádné'}; "
            + f"šikmé/vodorovné asymptoty: {[a['label'] for a in oblique] if oblique else 'žádné'}; "
            + f"extrémy: {[e['label'] for e in crit.get('extrema', [])] if crit.get('extrema') else 'žádné'}; "
            + f"inflexní body: {[i['label'] for i in crit.get('inflections', [])] if crit.get('inflections') else 'žádné'}."
        )
        return True, {
            "number": spec["number"],
            "topic": spec["topic_name"],
            "operation": "curve_sketch",
            "zadani": normalize_streamlit_latex(task.zadani_studentovi),
            "expression": expr,
            "variable": var,
            "point": None,
            "lower": None,
            "upper": None,
            "verify_mode": "algebraic",
            "expected_latex": None,
            "analytical_summary": analytical_summary,
        }

    res = solve_math_task(
        operation=op,
        expression=expr,
        variable=var,
        point=task.point,
        lower=task.lower,
        upper=task.upper,
    )
    if not res.get("ok"):
        return False, {"error": res.get("error", "Chyba SymPy.")}

    return True, {
        "number": spec["number"],
        "topic": spec["topic_name"],
        "operation": op,
        "zadani": normalize_streamlit_latex(task.zadani_studentovi),
        "expression": expr,
        "variable": var,
        "point": task.point,
        "lower": task.lower,
        "upper": task.upper,
        "verify_mode": task.verify_mode,
        "expected_latex": res["result_latex"],
        "analytical_summary": None,
    }


def _regenerate_single_exam_problem(
    orch: MathTutorOrchestrator,
    spec: dict,
    rag_snippet: str,
    prev_error: str,
    forbidden_exprs: list[str],
) -> dict:
    """Záložní přegenerování jedné úlohy, pokud selhala symbolická verifikace nebo šlo o duplicitu."""
    forbidden_note = (
        f"ZAKÁZANÉ JIŽ POUŽITÉ VÝRAZY: {', '.join(forbidden_exprs[-8:])}.\n"
        if forbidden_exprs
        else ""
    )
    retry_prompt = (
        f"Vytvoř jeden originální zkouškový příklad pro předmět Matematika I (FSI VUT) na téma: {spec['topic_name']}.\n"
        f"Povolená operace: {spec['allowed_ops']}.\n"
        f"{forbidden_note}"
        f"Důvod náhrady: {prev_error}. Zapiš `sympy_expression` zcela čistě v Python/SymPy syntaxi "
        f"(např. `(x**2 - 1)/(x - 1)` nebo `\\begin{{pmatrix}} 1 & 2 & 0 \\\\ 0 & 3 & 1 \\\\ 2 & 0 & 1 \\end{{pmatrix}}`).\n"
        f"Podklady FSI:\n{rag_snippet}"
    )
    try:
        resp = orch.client.chat.completions.parse(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": retry_prompt}],
            response_format=GeneratedTask,
            temperature=0.65,
            timeout=25.0,
        )
        candidate = resp.choices[0].message.parsed
        if not _is_duplicate_exam_task(orch, candidate.sympy_expression):
            ok, entry = _verify_and_build_problem_entry(spec, candidate)
            if ok:
                return entry
    except Exception:
        pass

    fallback_pools = {
        1: [
            ("limit", "(x**2 - 9)/(x**2 - 3*x)", "3", None, None, r"Vypočítejte limitu funkce: $$\lim_{x \to 3} \frac{x^2 - 9}{x^2 - 3x}$$"),
            ("limit", "(exp(2*x) - 1)/sin(3*x)", "0", None, None, r"Vypočítejte limitu funkce: $$\lim_{x \to 0} \frac{e^{2x} - 1}{\sin(3x)}$$"),
            ("limit", "(sqrt(x + 4) - 2)/x", "0", None, None, r"Vypočítejte limitu funkce: $$\lim_{x \to 0} \frac{\sqrt{x + 4} - 2}{x}$$"),
        ],
        2: [
            ("derivative", "x**2 * exp(2*x)", None, None, None, r"Určete první derivaci funkce: $$f(x) = x^2 e^{2x}$$"),
            ("derivative", "ln(x**2 + 1) / x", None, None, None, r"Určete první derivaci funkce: $$f(x) = \frac{\ln(x^2 + 1)}{x}$$"),
            ("derivative", "arctan(2*x) * x", None, None, None, r"Určete první derivaci funkce: $$f(x) = x \arctan(2x)$$"),
        ],
        3: [
            ("integral", "x * cos(2*x)", None, None, None, r"Vypočítejte neurčitý integrál: $$\int x \cos(2x) \, dx$$"),
            ("definite_integral", "x * exp(-x)", None, "0", "1", r"Vypočítejte určitý integrál: $$\int_{0}^{1} x e^{-x} \, dx$$"),
            ("integral", "(2*x + 1)/(x**2 + x + 1)", None, None, None, r"Vypočítejte neurčitý integrál: $$\int \frac{2x + 1}{x^2 + x + 1} \, dx$$"),
        ],
        4: [
            ("curve_sketch", "(x**2 + 1)/x", None, None, None, r"Vyšetřete průběh funkce (definiční obor, asymptoty a lokální extrémy): $$f(x) = \frac{x^2 + 1}{x}$$"),
            ("curve_sketch", "(x**2 - 3)/(x - 2)", None, None, None, r"Vyšetřete průběh funkce (definiční obor, asymptoty a lokální extrémy): $$f(x) = \frac{x^2 - 3}{x - 2}$$"),
            ("curve_sketch", "x / (x**2 + 1)", None, None, None, r"Vyšetřete průběh funkce (definiční obor, asymptoty a lokální extrémy): $$f(x) = \frac{x}{x^2 + 1}$$"),
        ],
        5: [
            ("determinant", r"\begin{pmatrix} 2 & 1 & 3 \\ 0 & -1 & 4 \\ 1 & 2 & 0 \end{pmatrix}", None, None, None, r"Vypočítejte determinant matice: $$A = \begin{pmatrix} 2 & 1 & 3 \\ 0 & -1 & 4 \\ 1 & 2 & 0 \end{pmatrix}$$"),
            ("determinant", r"\begin{pmatrix} 3 & -2 & 1 \\ 1 & 4 & -1 \\ 2 & 0 & 3 \end{pmatrix}", None, None, None, r"Vypočítejte determinant matice: $$A = \begin{pmatrix} 3 & -2 & 1 \\ 1 & 4 & -1 \\ 2 & 0 & 3 \end{pmatrix}$$"),
            ("matrix_rank", r"\begin{pmatrix} 1 & 2 & -1 & 3 \\ 2 & 1 & 1 & 0 \\ 3 & 3 & 0 & 3 \end{pmatrix}", None, None, None, r"Určete hodnost matice: $$A = \begin{pmatrix} 1 & 2 & -1 & 3 \\ 2 & 1 & 1 & 0 \\ 3 & 3 & 0 & 3 \end{pmatrix}$$"),
        ],
    }

    pool = fallback_pools[spec["number"]]
    chosen = next((item for item in pool if not _is_duplicate_exam_task(orch, item[1])), random.choice(pool))
    op, expr, pt, lo, hi, zad = chosen
    dummy_task = GeneratedTask(
        tema_prikladu=spec["topic_name"],
        zadani_studentovi=zad,
        napoveda="",
        operation=op,  # type: ignore[arg-type]
        je_uloha_s_grafem=(op == "curve_sketch"),
        sympy_expression=expr,
        variable="x",
        point=pt,
        lower=lo,
        upper=hi,
    )
    _, entry = _verify_and_build_problem_entry(spec, dummy_task)
    return entry


def generate_mock_exam(orch: MathTutorOrchestrator) -> dict:
    """Vygeneruje kompletní zkouškový test nanečisto o 5 originálních příkladech (bez opakování z minulých testů)."""
    rag_sections: list[str] = []
    rag_by_num: dict[int, str] = {}
    predmet_f = None if orch.predmet == "vse" else orch.predmet

    for spec in MOCK_EXAM_TOPICS:
        chosen_query = random.choice(spec["rag_queries"])
        hits = search_knowledge_base(
            query=chosen_query,
            n_results=4,
            typ_bloku_filter=["nereseny_priklad", "reseny_priklad", "veta"],
            predmet_filter=predmet_f,
        )
        if hits:
            sampled_hits = random.sample(hits, k=min(2, len(hits)))
            snippet = "\n".join(
                f"- [{h['zdrojovy_soubor']}] {h['obsah_latex'][:320]}" for h in sampled_hits
            )
        else:
            snippet = "Standardní zkoušková látka Matematiky I na FSI VUT."
        rag_by_num[spec["number"]] = snippet
        rag_sections.append(f"OKRUH {spec['number']} ({spec['topic_name']}):\n{snippet}")

    used_keys = sorted(getattr(orch, "_mock_exam_used_expressions", set()))
    forbidden_block = ""
    if used_keys:
        forbidden_block = (
            "JIŽ POUŽITÉ PŘÍKLADY Z PŘEDCHOZÍCH TESTŮ (ZAKÁZÁNO JE ZNOVU ZADAT):\n"
            + "\n".join(f"- `{k}`" for k in used_keys[-15:])
            + "\n\n"
        )

    prompt = (
        "Sestav sadu 5 ORIGINÁLNÍCH zkouškových příkladů pro předmět Matematika I (1M) na FSI VUT v Brně — "
        "vždy přesně jeden příklad z každého z těchto 5 okruhů:\n"
        "1. Limita funkce nebo posloupnosti (operation='limit', zadej `point` jako např. '0', '2', 'oo'; "
        "NEPOUŽÍVEJ triviální učebnicové limity jako `sin(x)/x` nebo `(x^2-1)/(x-1)`, zvol vysokoškolský příklad ze sbírek FSI).\n"
        "2. Derivace funkce (operation='derivative'; složená funkce, součin/podíl, exponenciální, logaritmická nebo cyklometrická funkce).\n"
        "3. Neurčitý nebo určitý integrál (operation='integral' nebo 'definite_integral' s `lower` a `upper`; substituce, per partes nebo racionální funkce).\n"
        "4. Vyšetření průběhu funkce (operation='curve_sketch', je_uloha_s_grafem=True; zadej přehlednou racionální funkci, "
        "u které má student určit definiční obor, svislé/šikmé asymptoty a lokální extrémy).\n"
        "5. Lineární algebra: determinant matice 3×3, inverzní matice 3×3 nebo hodnost matice 3×4 "
        "(operation='determinant', 'matrix_inverse' nebo 'matrix_rank'; v `sympy_expression` použij `\\begin{pmatrix} ... \\end{pmatrix}`).\n\n"
        f"{forbidden_block}"
        "Pravidla:\n"
        "- Zadání piš česky (vykání nebo neosobně, např. 'Vypočítejte...', 'Určete...') s hlavním výrazem na samostatném řádku v `$$ ... $$`.\n"
        "- Nepiš postup ani výsledek.\n"
        "- Všechny výrazy v `sympy_expression` musí být přesně spočitatelné v SymPy.\n\n"
        "PODKLADY ZE SBÍREK FSI VUT:\n" + "\n\n".join(rag_sections)
    )

    resp = orch.client.chat.completions.parse(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        response_format=MockExamBlueprint,
        temperature=0.75,
        timeout=35.0,
    )
    bp = resp.choices[0].message.parsed

    raw_tasks = [
        bp.okruh_1_limita,
        bp.okruh_2_derivace,
        bp.okruh_3_integral,
        bp.okruh_4_prubeh,
        bp.okruh_5_matice,
    ]

    problems: list[dict] = []
    for spec, raw_task in zip(MOCK_EXAM_TOPICS, raw_tasks):
        is_dup = _is_duplicate_exam_task(orch, raw_task.sympy_expression)
        ok, entry = (False, {"error": "příklad se již v testu objevil"}) if is_dup else _verify_and_build_problem_entry(spec, raw_task)
        if not ok:
            entry = _regenerate_single_exam_problem(
                orch,
                spec,
                rag_by_num[spec["number"]],
                entry.get("error", "chyba parsování"),
                used_keys,
            )
        _remember_exam_expression(orch, entry["expression"])
        used_keys.append(_normalize_expr_key(entry["expression"]))
        problems.append(entry)

    return {
        "created_at": datetime.datetime.now().strftime("%d.%m.%Y %H:%M"),
        "status": "in_progress",
        "problems": problems,
        "student_answers": {p["number"]: "" for p in problems},
        "report": None,
    }


def _clean_student_exam_input(raw: str) -> str:
    """Odstraní případné úvodní 'y =' nebo 'h(A) =' před předáním do SymPy verifikátoru."""
    s = (raw or "").strip()
    s = re.sub(r"^(?:f'\(x\)|y'|y|f\(x\)|h\(A\)|rank\(A\)|det\(A\)|A\^\{-1\}|A\^-1)\s*=\s*", "", s, flags=re.IGNORECASE)
    return s.strip()


def _sanitize_katex_corrupted_chars(text: str) -> str:
    """Opraví znaky \\ufffd () nebo Backspace (\\x08) vzniklé z neescapovaných LaTeX příkazů v JSONu."""
    if not text:
        return ""
    # Nahradí znak  před LaTeX příkazem (např. \frac{0}{0} -> $\frac{0}{0}$)
    text = re.sub(
        r"\ufffd\s*(\\(?:frac|dfrac|tfrac|lim|int|sqrt|sin|cos|tan|ln|log|exp|infty|pi|alpha|beta|theta)\b(?:[^{}\s]*\{[^{}]*\})*)",
        r"$\1$",
        text,
    )
    # Opraví případné egin{...} vzniklé z \begin
    text = text.replace("\ufffdgin{", r"\begin{")
    text = text.replace("\ufffdrac{", r"\frac{")
    text = text.replace("\ufffd", "")
    return text


def _clean_solution_steps_markdown(text: str) -> str:
    """Rozbalí případné \\begin{aligned} s českým textem na běžné odstavce a samostatné bloky $$ ... $$."""
    if not text:
        return ""

    text = _sanitize_katex_corrupted_chars(text)

    def _unpack_aligned_block(match: re.Match) -> str:
        inner = match.group(1).strip()
        if not re.search(r"[áčďéěíňóřšťúůýžÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ]", inner):
            return match.group(0)

        parts: list[str] = []
        for raw_line in re.split(r"\\\\", inner):
            line = raw_line.replace("&", " ").strip()
            if not line:
                continue
            if re.match(r"^(?:Zadání|Výsledek)\s*:?\s*$", line, flags=re.IGNORECASE):
                continue
            text_only = re.fullmatch(r"\\text\{([^{}]+)\}\s*:?", line)
            if text_only:
                parts.append(text_only.group(1).strip())
            elif re.search(r"[áčďéěíňóřšťúůýžÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ]{2,}", line) and "\\" not in line:
                parts.append(line)
            else:
                parts.append(f"$$\n{line}\n$$")
        return "\n\n".join(parts)

    cleaned = re.sub(
        r"\$\$\s*\\begin\{(?:aligned\*?|align\*?|gathered|gather\*?)\}([\s\S]*?)\\end\{(?:aligned\*?|align\*?|gathered|gather\*?)\}\s*\$\$",
        _unpack_aligned_block,
        text,
    )
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def _grade_single_problem_worker(args: tuple[MathTutorOrchestrator, dict, dict]) -> SingleProblemGrading:
    """Rychle vyhodnotí 1 příklad v samostatném vlákně se záložní ochranou proti timeoutu."""
    orch, prob, chk = args
    forced_pts = chk["forced_points"]

    if chk["sympy_mode"] == "symbolic":
        verdict_info = (
            f"Povinný bodový zisk: {forced_pts} / 2.0 b. "
            f"(SymPy shoda: {chk['sympy_verified_correct']}, chybí +C: {chk['missing_constant_c']}). "
            f"Ověřený správný výsledek ze SymPy (musí vyjít na konci postupu): $${chk['expected_latex']}$$"
        )
    else:
        verdict_info = (
            f"Analytická úloha průběhu funkce (0.0 až 2.0 b.). "
            f"{'Student nevyplnil odpověď -> body = 0.0.' if chk['is_empty'] else 'Ohodnoť studentovu odpověď podle SymPy:'} "
            f"{chk['ground_truth']}"
        )

    prompt = (
        f"{LATEX_AND_STYLE_RULES}\n"
        f"Stručně vyhodnoť tento příklad z Matematiky I (FSI VUT) a napiš přehledný postup řešení (max. 4–5 kroků):\n"
        f"Zadání: {prob['zadani']}\n"
        f"Odpověď studenta: {chk['student_answer']}\n"
        f"{verdict_info}\n\n"
        "Pravidla pro `postup_reseni`:\n"
        "- Slovní vysvětlení kroku piš jako běžný český Markdown odstavec (krátké výrazy v textu piš výhradně mezi znaky dolaru, např. `$x = 0$` nebo `$\\frac{0}{0}$`).\n"
        "- Hlavní výpočet dej na samostatný řádek do `$$ ... $$`.\n"
        "- NIKDY nepoužívej `\\begin{aligned}` ani nepiš české věty dovnitř `$$ ... $$`.\n"
        "- Neopakuj nadpisy `Zadání:` ani `Výsledek:`."
    )

    try:
        resp = orch.client.chat.completions.parse(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            response_format=SingleProblemGrading,
            temperature=0.1,
            timeout=35.0,
        )
        parsed = resp.choices[0].message.parsed
        if parsed is not None:
            return parsed
    except Exception:
        pass

    if chk["is_empty"]:
        fb = "Úloha nebyla vyplněna."
    elif forced_pts is not None and forced_pts >= 2.0:
        fb = "Správně! Výsledek souhlasí s ověřením v SymPy."
    elif forced_pts is not None and forced_pts >= 1.5:
        fb = "Téměř správně — chybí integrační konstanta $+ C$."
    else:
        fb = "Nesprávný nebo neúplný výsledek."

    if chk["sympy_mode"] == "symbolic" and chk.get("expected_latex"):
        fallback_steps = f"Ověřený výsledek úlohy:\n\n$$\n{chk['expected_latex']}\n$$"
    else:
        fallback_steps = f"Shrnutí vlastností funkce ze SymPy:\n\n{chk.get('ground_truth', '')}"

    return SingleProblemGrading(
        body=forced_pts if forced_pts is not None else 0.0,
        hodnoceni_kratke=fb,
        postup_reseni=fallback_steps,
    )


def grade_mock_exam(
    orch: MathTutorOrchestrator,
    exam_data: dict,
    student_answers: dict[int, str],
) -> dict:
    """Vyhodnotí všech 5 odevzdaných odpovědí paralelně pomocí SymPy + LLM a sestaví protokol s postupy řešení."""
    problems = exam_data["problems"]
    sympy_prechecks: list[dict] = []
    curve_plot_bytes: Optional[bytes] = None

    for prob in problems:
        num = prob["number"]
        ans_raw = (student_answers.get(num) or "").strip()
        op = prob["operation"]

        if op == "curve_sketch":
            vas = detect_vertical_asymptotes(prob["expression"])
            plot_res = _call_plot_generator_safe(
                expressions=[prob["expression"]],
                title=f"4. příklad: Průběh funkce ({prob['topic']})",
                vertical_asymptotes=vas if vas else None,
                auto_curve_analysis=True,
            )
            if plot_res.get("ok") and plot_res.get("image_bytes"):
                curve_plot_bytes = plot_res["image_bytes"]

            sympy_prechecks.append(
                {
                    "number": num,
                    "topic": prob["topic"],
                    "student_answer": ans_raw or "(nevyplněno)",
                    "is_empty": not bool(ans_raw),
                    "sympy_mode": "analytical_curve",
                    "ground_truth": prob.get("analytical_summary") or "",
                    "forced_points": 0.0 if not ans_raw else None,
                }
            )
            continue

        if not ans_raw:
            sympy_prechecks.append(
                {
                    "number": num,
                    "topic": prob["topic"],
                    "student_answer": "(nevyplněno)",
                    "is_empty": True,
                    "sympy_mode": "symbolic",
                    "expected_latex": prob["expected_latex"],
                    "sympy_verified_correct": False,
                    "missing_constant_c": False,
                    "forced_points": 0.0,
                }
            )
            continue

        cleaned_ans = _clean_student_exam_input(ans_raw)
        ver = verify_student_answer(
            student_latex=cleaned_ans,
            expected_latex=prob["expected_latex"],
            variable=prob.get("variable", "x"),
            mode=prob.get("verify_mode", "algebraic"),
        )
        is_ok = bool(ver.get("is_correct"))
        missing_c = bool(ver.get("missing_constant_c"))
        if is_ok and missing_c:
            pts = 1.5
        elif is_ok:
            pts = 2.0
        else:
            pts = 0.0

        sympy_prechecks.append(
            {
                "number": num,
                "topic": prob["topic"],
                "student_answer": ans_raw,
                "is_empty": False,
                "sympy_mode": "symbolic",
                "expected_latex": prob["expected_latex"],
                "sympy_verified_correct": is_ok,
                "missing_constant_c": missing_c,
                "sympy_detail": ver.get("detail") or "",
                "forced_points": pts,
            }
        )

    worker_inputs = [(orch, prob, chk) for prob, chk in zip(problems, sympy_prechecks)]
    with ThreadPoolExecutor(max_workers=5) as executor:
        graded_results = list(executor.map(_grade_single_problem_worker, worker_inputs))

    final_items: list[dict] = []
    total_points = 0.0
    max_points = 10.0
    mastered_topics: list[str] = []
    lost_point_topics: list[str] = []

    for prob, chk, llm_item in zip(problems, sympy_prechecks, graded_results):
        num = prob["number"]
        if chk["forced_points"] is not None:
            pts = float(chk["forced_points"])
        else:
            pts = max(0.0, min(2.0, float(llm_item.body)))

        total_points += pts
        if pts >= 1.5:
            mastered_topics.append(f"{num}. {prob['topic']} ({pts:g}/2 b.)")
        else:
            lost_point_topics.append(f"{num}. {prob['topic']} ({pts:g}/2 b.)")

        final_items.append(
            {
                "number": num,
                "topic": prob["topic"],
                "zadani": prob["zadani"],
                "student_answer": chk["student_answer"],
                "expected_latex": prob.get("expected_latex"),
                "points": pts,
                "max_points": 2.0,
                "feedback": _sanitize_katex_corrupted_chars(
                    normalize_streamlit_latex(llm_item.hodnoceni_kratke)
                ),
                "solution_steps": _clean_solution_steps_markdown(
                    normalize_streamlit_latex(llm_item.postup_reseni)
                ),
                "plot_bytes": curve_plot_bytes if prob["operation"] == "curve_sketch" else None,
            }
        )

    total_rounded = round(total_points, 1)
    percentage = round((total_rounded / max_points) * 100)
    passed = total_rounded >= 5.0

    if total_rounded >= 8.5:
        overall_advice = (
            f"Výborný výsledek ({total_rounded:g} z 10 bodů)! Základní zkouškové okruhy z Matematiky I máš zvládnuté s velkou jistotou."
        )
    elif passed:
        overall_advice = (
            f"Zkoušku nanečisto jsi úspěšně splnil ({total_rounded:g} z 10 bodů). Pro ještě lepší výsledek si v režimu Učitel nebo Zkoušející dopiluj okruhy, kde jsi ztratil body."
        )
    else:
        overall_advice = (
            f"Zatím jsi získal {total_rounded:g} z 10 bodů (k úspěšnému složení je potřeba alespoň 5 bodů). Projdi si postupy řešení výše a procvič si ztrátové okruhy."
        )

    report_dict = {
        "graded_at": datetime.datetime.now().strftime("%d.%m.%Y %H:%M"),
        "total_points": total_rounded,
        "max_points": max_points,
        "percentage": percentage,
        "passed": passed,
        "items": final_items,
        "mastered_topics": mastered_topics,
        "lost_point_topics": lost_point_topics,
        "overall_advice": overall_advice,
    }

    exam_data["status"] = "graded"
    exam_data["student_answers"] = dict(student_answers)
    exam_data["report"] = report_dict
    return exam_data