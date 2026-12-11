import math
import random
import re
from typing import Optional
import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

TRANSFORMATIONS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)


def _build_local_dict(var_name: Optional[str] = None) -> dict:
    """Sestaví bezpečný slovník symbolů a funkcí včetně české matematické notace."""
    local_dict: dict = {
        "e": sp.E,
        "E": sp.E,
        "pi": sp.pi,
        "i": sp.I,
        "I": sp.I,
        "oo": sp.oo,
        "inf": sp.oo,
        "infty": sp.oo,
        "sin": sp.sin,
        "cos": sp.cos,
        "tan": sp.tan,
        "tg": sp.tan,
        "cot": sp.cot,
        "cotg": sp.cot,
        "asin": sp.asin,
        "arcsin": sp.asin,
        "acos": sp.acos,
        "arccos": sp.acos,
        "atan": sp.atan,
        "arctg": sp.atan,
        "arctan": sp.atan,
        "acot": sp.acot,
        "arccotg": sp.acot,
        "arccot": sp.acot,
        "sinh": sp.sinh,
        "cosh": sp.cosh,
        "tanh": sp.tanh,
        "tgh": sp.tanh,
        "coth": sp.coth,
        "cotgh": sp.coth,
        "asinh": sp.asinh,
        "argsinh": sp.asinh,
        "acosh": sp.acosh,
        "argcosh": sp.acosh,
        "atanh": sp.atanh,
        "argtgh": sp.atanh,
        "ln": sp.log,
        "log": sp.log,
        "exp": sp.exp,
        "sqrt": sp.sqrt,
        "Abs": sp.Abs,
        "abs": sp.Abs,
        "sign": sp.sign,
        "sgn": sp.sign,
    }
    if var_name:
        clean_v = var_name.strip()
        if clean_v:
            local_dict[clean_v] = sp.Symbol(clean_v, real=True)
    return local_dict


def _to_czech_latex(obj) -> str:
    """Převede SymPy výraz nebo matici do čistého LaTeXu s českou notací (tg, cotg, arctg, ln)."""
    tex = sp.latex(obj)
    replacements = [
        (r"\\arctan\b", r"\\operatorname{arctg}"),
        (r"\\operatorname\{acot\}", r"\\operatorname{arccotg}"),
        (r"\\arccot\b", r"\\operatorname{arccotg}"),
        (r"\\tanh\b", r"\\operatorname{tgh}"),
        (r"\\coth\b", r"\\operatorname{cotgh}"),
        (r"\\tan\b", r"\\operatorname{tg}"),
        (r"\\cot\b", r"\\operatorname{cotg}"),
        (r"\\log\b", r"\\ln"),
    ]
    for pattern, repl in replacements:
        tex = re.sub(pattern, repl, tex)
    return tex


def normalize_czech_math_input(text: str) -> str:
    """Převede český matematický zápis a desetinnou čárku do standardizované podoby."""
    if not text:
        return ""
    s = text.strip()
    # Odstranění vnějších dolarů
    s = re.sub(r"^\$\$|\$\$$", "", s).strip()
    s = re.sub(r"^\$|\$$", "", s).strip()

    # Česká desetinná čárka mezi číslicemi (např. 0,5 -> 0.5)
    s = re.sub(r"(?<=\d),(?=\d)", ".", s)

    # Odstranění LaTeX mezer a dekorací
    for cmd in (r"\left", r"\right", r"\,", r"\;", r"\:", r"\!", r"\quad", r"\qquad", r"\displaystyle"):
        s = s.replace(cmd, " ")

    s = s.replace(r"\cdot", "*").replace(r"\times", "*").replace("·", "*").replace("×", "*")
    s = s.replace("−", "-").replace("–", "-").replace("—", "-")
    s = s.replace(r"\infty", "oo").replace("∞", "oo")
    s = s.replace(r"\pi", "pi").replace("π", "pi")
    s = re.sub(r"\\mathrm\{e\}|\\mathbf\{e\}|\\text\{e\}", "E", s)

    # České goniometrické, cyklometrické a hyperbolické funkce (s lomítkem i bez)
    func_map = [
        (r"\\?(?:operatorname|mathrm)\{arccotg\}", "acot"),
        (r"\\?(?:operatorname|mathrm)\{arctg\}", "atan"),
        (r"\\?(?:operatorname|mathrm)\{cotgh\}", "coth"),
        (r"\\?(?:operatorname|mathrm)\{cotg\}", "cot"),
        (r"\\?(?:operatorname|mathrm)\{tgh\}", "tanh"),
        (r"\\?(?:operatorname|mathrm)\{tg\}", "tan"),
        (r"\\?(?:operatorname|mathrm)\{argsinh\}", "asinh"),
        (r"\\?(?:operatorname|mathrm)\{argcosh\}", "acosh"),
        (r"\\?(?:operatorname|mathrm)\{argtgh\}", "atanh"),
        (r"\\?arccotg\b", "acot"),
        (r"\\?arccot\b", "acot"),
        (r"\\?arctg\b", "atan"),
        (r"\\?arctan\b", "atan"),
        (r"\\?arcsin\b", "asin"),
        (r"\\?arccos\b", "acos"),
        (r"\\?argsinh\b", "asinh"),
        (r"\\?argcosh\b", "acosh"),
        (r"\\?argtgh\b", "atanh"),
        (r"\\?cotgh\b", "coth"),
        (r"\\?cotg\b", "cot"),
        (r"\\?cot\b", "cot"),
        (r"\\?tgh\b", "tanh"),
        (r"\\?tg\b", "tan"),
        (r"\\?tan\b", "tan"),
        (r"\\?sin\b", "sin"),
        (r"\\?cos\b", "cos"),
        (r"\\?sinh\b", "sinh"),
        (r"\\?cosh\b", "cosh"),
        (r"\\?tanh\b", "tanh"),
        (r"\\?coth\b", "coth"),
        (r"\\?ln\b", "log"),
        (r"\\?exp\b", "exp"),
    ]
    for pattern, repl in func_map:
        s = re.sub(pattern, repl, s)

    return re.sub(r"\s+", " ", s).strip()


def _find_matching_brace(s: str, open_idx: int) -> int:
    """Najde index uzavírací složené závorky '}' odpovídající '{' na pozici open_idx."""
    depth = 0
    for i in range(open_idx, len(s)):
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                return i
    return -1


def _find_matching_bracket(s: str, open_idx: int) -> int:
    """Najde index uzavírací hranaté závorky ']' odpovídající '[' na pozici open_idx."""
    depth = 0
    for i in range(open_idx, len(s)):
        if s[i] == "[":
            depth += 1
        elif s[i] == "]":
            depth -= 1
            if depth == 0:
                return i
    return -1


def _convert_latex_constructs(s: str) -> str:
    """Převede vnořené LaTeX konstrukce (\frac, \sqrt, \log_a, ^{}, |x|) do Python/SymPy syntaxe."""
    # 1. \frac{a}{b}, \dfrac{a}{b}, \tfrac{a}{b}
    frac_pattern = re.compile(r"\\(?:d|t)?frac\s*\{")
    while True:
        m = frac_pattern.search(s)
        if not m:
            break
        num_start = m.end() - 1
        num_end = _find_matching_brace(s, num_start)
        if num_end == -1:
            break
        rest = s[num_end + 1 :].lstrip()
        if not rest.startswith("{"):
            break
        den_start = num_end + 1 + (len(s[num_end + 1 :]) - len(rest))
        den_end = _find_matching_brace(s, den_start)
        if den_end == -1:
            break
        num = s[num_start + 1 : num_end]
        den = s[den_start + 1 : den_end]
        s = s[: m.start()] + f"(({num})/({den}))" + s[den_end + 1 :]

    # 2. \sqrt[n]{x} a \sqrt{x}
    sqrt_pattern = re.compile(r"\\sqrt\s*")
    while True:
        m = sqrt_pattern.search(s)
        if not m:
            break
        pos = m.end()
        root_n = None
        if pos < len(s) and s[pos] == "[":
            n_end = _find_matching_bracket(s, pos)
            if n_end == -1:
                break
            root_n = s[pos + 1 : n_end]
            pos = n_end + 1
            while pos < len(s) and s[pos].isspace():
                pos += 1
        if pos >= len(s) or s[pos] != "{":
            break
        arg_end = _find_matching_brace(s, pos)
        if arg_end == -1:
            break
        arg = s[pos + 1 : arg_end]
        replacement = f"(({arg})**(1/({root_n})))" if root_n else f"sqrt({arg})"
        s = s[: m.start()] + replacement + s[arg_end + 1 :]

    # 3. \log_{base}(arg) nebo \log_{base}{arg}
    log_base_pattern = re.compile(r"\\?log_\s*\{")
    while True:
        m = log_base_pattern.search(s)
        if not m:
            break
        b_start = m.end() - 1
        b_end = _find_matching_brace(s, b_start)
        if b_end == -1:
            break
        base = s[b_start + 1 : b_end]
        rest = s[b_end + 1 :].lstrip()
        offset = len(s[b_end + 1 :]) - len(rest)
        arg_pos = b_end + 1 + offset
        if arg_pos < len(s) and s[arg_pos] == "{":
            a_end = _find_matching_brace(s, arg_pos)
            if a_end == -1:
                break
            arg = s[arg_pos + 1 : a_end]
            s = s[: m.start()] + f"log({arg}, {base})" + s[a_end + 1 :]
        elif arg_pos < len(s) and s[arg_pos] == "(":
            depth = 0
            a_end = -1
            for k in range(arg_pos, len(s)):
                if s[k] == "(":
                    depth += 1
                elif s[k] == ")":
                    depth -= 1
                    if depth == 0:
                        a_end = k
                        break
            if a_end == -1:
                break
            arg = s[arg_pos + 1 : a_end]
            s = s[: m.start()] + f"log({arg}, {base})" + s[a_end + 1 :]
        else:
            break

    # 4. Exponenty ve složených závorkách: ^{...} -> **(...)
    exp_pattern = re.compile(r"\^\s*\{")
    while True:
        m = exp_pattern.search(s)
        if not m:
            break
        e_start = m.end() - 1
        e_end = _find_matching_brace(s, e_start)
        if e_end == -1:
            break
        inner = s[e_start + 1 : e_end]
        s = s[: m.start()] + f"**({inner})" + s[e_end + 1 :]

    # 5. Absolutní hodnoty |...| -> Abs(...)
    s = re.sub(r"\|([^|]+)\|", r"Abs(\1)", s)

    # 6. Zbylé složené závorky v algebraických výrazech -> kulaté závorky
    s = s.replace("{", "(").replace("}", ")")
    return s


def parse_math_expression(expr_str: str, variable: str = "x") -> sp.Expr:
    """Převede řetězec v české nebo LaTeX matematické notaci na SymPy výraz."""
    if not expr_str or not str(expr_str).strip():
        raise ValueError("Prázdný matematický výraz.")

    raw = str(expr_str).strip()
    local_dict = _build_local_dict(variable)

    # Podpora vloženého neurčitého nebo určitého integrálu v mezikroku: \int f(x) dx
    int_match = re.match(
        r"^\\int(?:_\{([^}]+)\}|_([^\s^]+))?(?:\^\{([^}]+)\}|\^([^\s]+))?\s*(.+?)\s*d([a-zA-Z])\s*$",
        raw,
    )
    if int_match:
        low_s = int_match.group(1) or int_match.group(2)
        up_s = int_match.group(3) or int_match.group(4)
        body_s = int_match.group(5)
        ivar_s = int_match.group(6)
        ivar = sp.Symbol(ivar_s, real=True)
        body_expr = parse_math_expression(body_s, variable=ivar_s)
        if low_s is not None and up_s is not None:
            low_e = parse_math_expression(low_s, variable=ivar_s)
            up_e = parse_math_expression(up_s, variable=ivar_s)
            return sp.integrate(body_expr, (ivar, low_e, up_e))
        return sp.integrate(body_expr, ivar)

    # Podpora vložené limity v mezikroku: \lim_{x \to a} f(x)
    lim_match = re.match(
        r"^\\lim_\{([a-zA-Z])\s*(?:\\to|->|→)\s*([^}]+)\}\s*(.+)$",
        raw,
    )
    if lim_match:
        lvar_s, lpt_s, lbody_s = lim_match.group(1), lim_match.group(2), lim_match.group(3)
        lvar = sp.Symbol(lvar_s, real=True)
        lpt = parse_math_expression(lpt_s, variable=lvar_s)
        lbody = parse_math_expression(lbody_s, variable=lvar_s)
        return sp.limit(lbody, lvar, lpt)

    cleaned = normalize_czech_math_input(raw)
    cleaned = _convert_latex_constructs(cleaned)
    # Odstranění zbylých zpětných lomítek před názvy funkcí
    cleaned = re.sub(r"\\([a-zA-Z]+)", r"\1", cleaned)

    # Vložení implicitního násobení mezi číslo/závorku a funkci (např. 2sin(x) -> 2*sin(x), )sin(x) -> )*sin(x))
    cleaned = re.sub(
        r"(\d|\))\s*(sin|cos|tan|cot|asin|acos|atan|acot|sinh|cosh|tanh|coth|log|exp|sqrt|Abs)\b",
        r"\1*\2",
        cleaned,
    )
    # Implicitní násobení mezi funkcí bez závorek a proměnnou (např. sin x -> sin(x))
    cleaned = re.sub(
        r"\b(sin|cos|tan|cot|asin|acos|atan|acot|sinh|cosh|tanh|coth|log|exp|sqrt)\s+([a-zA-Z0-9_]+)",
        r"\1(\2)",
        cleaned,
    )

    return parse_expr(cleaned, local_dict=local_dict, transformations=TRANSFORMATIONS)


def parse_matrix_expression(matrix_str: str, variable: str = "x") -> sp.Matrix:
    """Převede LaTeX matici nebo Python seznam seznamů na SymPy Matrix."""
    if not matrix_str or not str(matrix_str).strip():
        raise ValueError("Prázdné zadání matice.")

    raw = str(matrix_str).strip()
    raw = re.sub(r"^\$\$|\$\$$", "", raw).strip()
    raw = re.sub(r"^\$|\$$", "", raw).strip()

    # 1. LaTeX prostředí \begin{pmatrix|bmatrix|vmatrix|matrix|smallmatrix} ... \end{...}
    env_match = re.search(
        r"\\begin\{(?:p|b|v|V|small)?matrix\}([\s\S]*?)\\end\{(?:p|b|v|V|small)?matrix\}",
        raw,
    )
    if env_match:
        inner = env_match.group(1).strip()
        row_strs = [r.strip() for r in re.split(r"\\\\", inner) if r.strip()]
        rows = []
        for r_str in row_strs:
            cols = [c.strip() for c in r_str.split("&")]
            rows.append([parse_math_expression(c, variable=variable) for c in cols])
        if not rows:
            raise ValueError("Matice neobsahuje žádné řádky.")
        return sp.Matrix(rows)

    # 2. Python zápis [[1, 2], [3, 4]] nebo Matrix([[1, 2], [3, 4]])
    list_str = re.sub(r"^(?:sp\.)?Matrix\s*\(\s*|\s*\)$", "", raw).strip()
    if list_str.startswith("[") and list_str.endswith("]"):
        # Bezpečné rozdělení vnějších řádků [...]
        inner = list_str[1:-1].strip()
        if "[" not in inner:
            # Jednořádkový nebo sloupcový vektor [1, 2, 3]
            items = [x.strip() for x in inner.split(",") if x.strip()]
            return sp.Matrix([parse_math_expression(x, variable=variable) for x in items])

        row_blocks = re.findall(r"\[([^\[\]]+)\]", inner)
        if row_blocks:
            rows = []
            for rb in row_blocks:
                cols = [c.strip() for c in rb.split(",") if c.strip()]
                rows.append([parse_math_expression(c, variable=variable) for c in cols])
            return sp.Matrix(rows)

    raise ValueError(f"Nepodařilo se rozpoznat matici ze zápisu: {matrix_str}")


def _parse_linear_system_inputs(
    expression: str,
    rhs: Optional[str] = None,
) -> tuple[sp.Matrix, sp.Matrix, list[sp.Symbol]]:
    """Načte soustavu lineárních rovnic z rozšířené matice, z matice A + rhs, nebo z textových rovnic."""
    raw = expression.strip()
    raw = re.sub(r"^\$\$|\$\$$", "", raw).strip()
    raw = re.sub(r"^\$|\$$", "", raw).strip()

    # Varianta 1: Zadání maticově (rozšířená matice nebo A + rhs)
    try:
        M = parse_matrix_expression(raw)
        if rhs and rhs.strip():
            b_mat = parse_matrix_expression(rhs.strip())
            if b_mat.rows == 1 and b_mat.cols == M.rows:
                b_mat = b_mat.T
            if b_mat.rows != M.rows or b_mat.cols != 1:
                raise ValueError("Rozměr vektoru pravé strany neodpovídá počtu řádků matice.")
            A = M
            b = b_mat
        else:
            if M.cols < 2:
                raise ValueError("Rozšířená matice soustavy musí mít alespoň 2 sloupce.")
            A = M[:, :-1]
            b = M[:, -1]
        symbols = [sp.Symbol(f"x_{i + 1}", real=True) for i in range(A.cols)]
        return A, b, symbols
    except ValueError:
        pass

    # Varianta 2: Textový zápis soustavy rovnic (např. \begin{cases} x + y = 3 \\ x - y = 1 \end{cases} nebo středníky)
    cases_match = re.search(r"\\begin\{cases\}([\s\S]*?)\\end\{cases\}", raw)
    body = cases_match.group(1) if cases_match else raw
    eq_lines = [
        line.strip().rstrip(",;")
        for line in re.split(r"\\\\|;|\n", body)
        if line.strip() and "=" in line
    ]
    if not eq_lines:
        raise ValueError("Nepodařilo se rozpoznat soustavu lineárních rovnic ani rozšířenou matici.")

    equations = []
    found_syms: set[sp.Symbol] = set()
    for line in eq_lines:
        parts = line.split("=")
        if len(parts) != 2:
            raise ValueError(f"Neplatná rovnice v soustavě: {line}")
        lhs_e = parse_math_expression(parts[0])
        rhs_e = parse_math_expression(parts[1])
        eq_expr = sp.expand(lhs_e - rhs_e)
        equations.append(eq_expr)
        found_syms.update(eq_expr.free_symbols)

    if not found_syms:
        raise ValueError("V rovnicích nebyly nalezeny žádné neznámé.")

    # Přirozené řazení neznámých (x, y, z, w nebo x_1, x_2, ...)
    preferred_order = {"x": 0, "y": 1, "z": 2, "w": 3, "u": 4, "v": 5}
    symbols = sorted(
        found_syms,
        key=lambda s: (preferred_order.get(s.name, 100), s.name),
    )
    A, b = sp.linear_eq_to_matrix(equations, symbols)
    return A, b, symbols


def _strip_integration_constant(expr_str: str, variable: str = "x") -> tuple[str, bool]:
    """Odstraní integrační konstantu (+ C, + c, + K, + k) na nejvyšší úrovni výrazu a vrátí (očištěný_výraz, byla_konstanta)."""
    s = expr_str.strip()
    s = re.sub(r"^\$\$|\$\$$", "", s).strip()
    s = re.sub(r"^\$|\$$", "", s).strip()

    const_names = {"C", "c", "K", "k", "C_1", "c_1", "C1", "c1", "const"}
    if variable in const_names:
        const_names.remove(variable)

    # Kontrola členu na konci výrazu mimo závorky: např. "... + C" nebo "... - c"
    depth_p = 0
    depth_b = 0
    depth_c = 0
    top_terms: list[tuple[int, str]] = []
    last_split = 0

    for idx, ch in enumerate(s):
        if ch == "(":
            depth_p += 1
        elif ch == ")":
            depth_p -= 1
        elif ch == "[":
            depth_b += 1
        elif ch == "]":
            depth_b -= 1
        elif ch == "{":
            depth_c += 1
        elif ch == "}":
            depth_c -= 1
        elif ch in "+-" and idx > 0 and depth_p == 0 and depth_b == 0 and depth_c == 0:
            # Přeskočit vědecký zápis 1e-5
            if s[idx - 1] in ("e", "E") and idx >= 2 and s[idx - 2].isdigit():
                continue
            top_terms.append((last_split, s[last_split:idx]))
            last_split = idx
    top_terms.append((last_split, s[last_split:]))

    kept_parts: list[str] = []
    found_c = False
    for _, term in top_terms:
        clean_term = re.sub(r"^[+\-\s]+", "", term).strip()
        clean_term = re.sub(r"^\\(?:text|mathrm)\{([^}]+)\}$", r"\1", clean_term).strip()
        if clean_term in const_names:
            found_c = True
        else:
            kept_parts.append(term)

    if not found_c:
        return s, False

    rebuilt = "".join(kept_parts).strip()
    rebuilt = re.sub(r"^\+\s*", "", rebuilt).strip()
    return (rebuilt if rebuilt else "0"), True


def _strip_lhs_assignment_label(text: str, variable: str = "x") -> str:
    """Pokud student napsal 'y = 3x^2' nebo 'f'(x) = 3x^2', extrahuje pravou stranu výrazu."""
    if "=" not in text:
        return text
    parts = _split_top_level_equals(text)
    if len(parts) != 2:
        return text
    lhs = parts[0].strip()
    rhs = parts[1].strip()
    # Typická označení levé strany výsledku
    label_pattern = re.compile(
        r"^(?:"
        r"f(?:'+|^{(?:\d+)})?\s*\([a-zA-Z]\)|"
        r"y(?:'+|^{(?:\d+)})?|"
        r"[I|L|D|S|V|P]|"
        r"\\det\b.*|"
        r"(?:det|hodnost|rank|h)\s*\(.*\)|"
        r"[A-Z]\^\{?-1\}?|"
        r"\\int.*|"
        r"\\lim.*"
        r")$"
    )
    if label_pattern.match(lhs):
        return rhs
    return text


def _split_top_level_equals(text: str) -> list[str]:
    """Rozdělí řetězec podle znaků '=' na nejvyšší úrovni závorek (ignoruje <=, >=, !=, \\neq, \\le, \\ge)."""
    s = text.strip()
    s = re.sub(r"^\$\$|\$\$$", "", s).strip()
    s = re.sub(r"^\$|\$$", "", s).strip()

    # Sjednocení víceřádkového zápisu, kde nový řádek začíná '='
    s = re.sub(r"\n\s*=", " = ", s)

    segments: list[str] = []
    depth_p = 0
    depth_b = 0
    depth_c = 0
    env_depth = 0
    start = 0
    i = 0
    while i < len(s):
        if s.startswith(r"\begin{", i):
            env_depth += 1
            i += 7
            continue
        if s.startswith(r"\end{", i):
            env_depth = max(0, env_depth - 1)
            i += 5
            continue

        ch = s[i]
        if ch == "(":
            depth_p += 1
        elif ch == ")":
            depth_p = max(0, depth_p - 1)
        elif ch == "[":
            depth_b += 1
        elif ch == "]":
            depth_b = max(0, depth_b - 1)
        elif ch == "{":
            depth_c += 1
        elif ch == "}":
            depth_c = max(0, depth_c - 1)
        elif ch == "=" and depth_p == 0 and depth_b == 0 and depth_c == 0 and env_depth == 0:
            prev_ch = s[i - 1] if i > 0 else ""
            next_ch = s[i + 1] if i + 1 < len(s) else ""
            if prev_ch not in ("<", ">", "!", "=", ":") and next_ch != "=":
                seg = s[start:i].strip()
                if seg:
                    segments.append(seg)
                start = i + 1
        i += 1

    tail = s[start:].strip()
    if tail:
        segments.append(tail)
    return segments


def _are_expressions_equivalent(
    expr_a_str: str,
    expr_b_str: str,
    variable: str = "x",
    mode: str = "algebraic",
) -> bool:
    """Ověří matematickou ekvivalenci dvou výrazů nebo matic v daném režimu."""
    # 1. Pokus o maticové porovnání
    try:
        mat_a = parse_matrix_expression(expr_a_str, variable=variable)
        mat_b = parse_matrix_expression(expr_b_str, variable=variable)
        if mat_a.shape != mat_b.shape:
            return False
        diff_mat = sp.simplify(mat_a - mat_b)
        return diff_mat == sp.zeros(*mat_a.shape)
    except Exception:
        pass

    # 2. Skalární výrazy
    clean_a, _ = (
        _strip_integration_constant(expr_a_str, variable=variable)
        if mode == "antiderivative"
        else (expr_a_str, False)
    )
    clean_b, _ = (
        _strip_integration_constant(expr_b_str, variable=variable)
        if mode == "antiderivative"
        else (expr_b_str, False)
    )

    expr_a = parse_math_expression(clean_a, variable=variable)
    expr_b = parse_math_expression(clean_b, variable=variable)
    var = sp.Symbol(variable, real=True)

    if mode == "antiderivative":
        diff_expr = sp.diff(expr_a - expr_b, var)
    else:
        diff_expr = expr_a - expr_b

    # Rychlá symbolická kontrola
    if diff_expr == 0:
        return True

    for simp_fn in (
        sp.simplify,
        sp.trigsimp,
        lambda e: sp.simplify(sp.expand_trig(e)),
        lambda e: sp.simplify(sp.powsimp(sp.radsimp(e), force=True)),
    ):
        try:
            if simp_fn(diff_expr) == 0:
                return True
        except Exception:
            continue

    # Numerická sonda na náhodných reálných bodech (řeší větve logaritmů / cyklometrických funkcí)
    free = list(diff_expr.free_symbols)
    if len(free) <= 1:
        probe_sym = free[0] if free else var
        rng = random.Random(42)
        test_points = [rng.uniform(-2.7, -0.2) for _ in range(4)] + [
            rng.uniform(0.2, 2.7) for _ in range(4)
        ]
        valid_checks = 0
        for pt in test_points:
            try:
                val = complex(diff_expr.subs(probe_sym, pt).evalf())
                if math.isfinite(val.real) and math.isfinite(val.imag):
                    if abs(val.imag) > 1e-7:
                        continue
                    valid_checks += 1
                    if abs(val.real) > 1e-7:
                        return False
            except Exception:
                continue
        if valid_checks >= 4:
            return True

    return False


def _verify_linear_system_student_answer(student_latex: str, expected_latex: str) -> Optional[dict]:
    """Ověří studentův zápis řešení soustavy lineárních rovnic (včetně různých parametrizací)."""
    # Speciální případ: soustava nemá řešení
    exp_lower = expected_latex.lower()
    stud_lower = student_latex.lower()
    if "nemá řešení" in exp_lower or r"\emptyset" in exp_lower:
        has_no_sol = any(
            k in stud_lower
            for k in ("nemá řešení", "nema reseni", "emptyset", "varnothing", "neexistuje", "žádné řešení")
        )
        return {
            "ok": True,
            "is_correct": has_no_sol,
            "detail": "Kontrola neřešitelné soustavy podle Frobeniovy věty.",
        }

    # Extrakce očekávaných rovnic x_1 = ..., x_2 = ... z expected_latex
    clean_exp = re.sub(r"\\text\{[^}]*\}", "", expected_latex)
    clean_exp = re.sub(r",\s*t_\d+.*", "", clean_exp).strip()
    exp_eqs = [seg.strip() for seg in clean_exp.split(",") if "=" in seg]
    if not exp_eqs:
        return None

    try:
        exp_vars: list[sp.Symbol] = []
        exp_vec: list[sp.Expr] = []
        for eq in exp_eqs:
            lhs_s, rhs_s = eq.split("=", 1)
            v_sym = parse_math_expression(lhs_s)
            r_expr = parse_math_expression(rhs_s)
            if isinstance(v_sym, sp.Symbol):
                exp_vars.append(v_sym)
                exp_vec.append(r_expr)
        if not exp_vars:
            return None

        # Načtení studentova řešení (buď x_1 = ..., x_2 = ... nebo vektor (a, b, c) / sloupcový vektor)
        clean_stud = re.sub(r"\\text\{[^}]*\}", "", student_latex)
        clean_stud = re.sub(r",\s*[a-zA-Z]_?\d*\s*\\in.*", "", clean_stud).strip()

        stud_vec: list[sp.Expr] = []
        if "=" in clean_stud:
            stud_map: dict[str, sp.Expr] = {}
            for seg in re.split(r",|;|\\\\|\n", clean_stud):
                if "=" not in seg:
                    continue
                ls, rs = seg.split("=", 1)
                vs = parse_math_expression(ls)
                re_e = parse_math_expression(rs)
                if isinstance(vs, sp.Symbol):
                    stud_map[vs.name] = re_e
            if len(stud_map) != len(exp_vars):
                return {"ok": True, "is_correct": False, "detail": "Počet zadaných složek řešení nesouhlasí."}
            for v in exp_vars:
                if v.name not in stud_map:
                    return {"ok": True, "is_correct": False, "detail": f"Chybí vyjádření proměnné {v.name}."}
                stud_vec.append(stud_map[v.name])
        else:
            # Zkusit maticový / n-ticový zápis (1, 2, 3) nebo \begin{pmatrix} 1 \\ 2 \end{pmatrix}
            try:
                m_stud = parse_matrix_expression(clean_stud)
                stud_vec = list(m_stud)
            except Exception:
                inner = clean_stud.strip()
                if (inner.startswith("(") and inner.endswith(")")) or (
                    inner.startswith("[") and inner.endswith("]")
                ):
                    inner = inner[1:-1]
                items = [x.strip() for x in inner.split(",") if x.strip()]
                stud_vec = [parse_math_expression(x) for x in items]

        if len(stud_vec) != len(exp_vec):
            return {"ok": True, "is_correct": False, "detail": "Rozměr vektoru řešení nesouhlasí."}

        # Získat parametry v očekávaném řešení (t_1, t_2, ...)
        exp_params = sorted(
            {s for e in exp_vec for s in e.free_symbols},
            key=lambda s: s.name,
        )
        stud_params = sorted(
            {s for e in stud_vec for s in e.free_symbols},
            key=lambda s: s.name,
        )

        # Pokud nejsou žádné volné parametry, stačí přímé porovnání složek
        if not exp_params and not stud_params:
            ok_exact = all(
                sp.simplify(sv - ev) == 0 for sv, ev in zip(stud_vec, exp_vec)
            )
            return {"ok": True, "is_correct": ok_exact}

        # Ověření shody afinních podprostorů (student mohl zvolit jinou volnou proměnnou jako parametr)
        if len(exp_params) != len(stud_params):
            return {"ok": True, "is_correct": False, "detail": "Nesouhlasí počet volných parametrů řešení."}

        # Sestavíme rovnice stud_vec(s) == exp_vec(t) pro náhodné hodnoty studentových parametrů s
        rng = random.Random(17)
        for trial in range(3):
            sub_stud = {p: rng.randint(-5, 5) + trial for p in stud_params}
            target_pt = [sv.subs(sub_stud) for sv in stud_vec]
            eqs_for_t = [ev - tp for ev, tp in zip(exp_vec, target_pt)]
            sol_t = sp.linsolve(eqs_for_t, exp_params)
            if not sol_t:
                return {"ok": True, "is_correct": False}

        # Ověření lineární nezávislosti směrových vektorů studentova řešení
        dir_cols = []
        for p in stud_params:
            col = [sp.diff(sv, p) for sv in stud_vec]
            dir_cols.append(col)
        dir_mat = sp.Matrix(dir_cols).T
        if dir_mat.rank() != len(exp_params):
            return {"ok": True, "is_correct": False, "detail": "Parametry v řešení nejsou lineárně nezávislé."}

        return {"ok": True, "is_correct": True}
    except Exception:
        return None


def solve_math_task(
    operation: str,
    expression: str,
    variable: str = "x",
    point: Optional[str] = None,
    lower: Optional[str] = None,
    upper: Optional[str] = None,
    rhs: Optional[str] = None,
) -> dict:
    """Symbolicky vypočítá derivaci, integrál, limitu, maticové operace, soustavu rovnic nebo vlastní čísla."""
    try:
        var = sp.Symbol(variable.strip() or "x", real=True)

        if operation == "derivative":
            expr = parse_math_expression(expression, variable=variable)
            res = sp.simplify(sp.diff(expr, var))
            return {
                "ok": True,
                "operation": operation,
                "result_str": str(res),
                "result_latex": _to_czech_latex(res),
            }

        if operation == "integral":
            expr = parse_math_expression(expression, variable=variable)
            res = sp.integrate(expr, var)
            if res.has(sp.Integral):
                return {
                    "ok": False,
                    "operation": operation,
                    "error": "Neurčitý integrál nelze vyjádřit v elementárních funkcích.",
                }
            res_simplified = sp.simplify(res)
            return {
                "ok": True,
                "operation": operation,
                "result_str": str(res_simplified),
                "result_latex": f"{_to_czech_latex(res_simplified)} + C",
            }

        if operation == "definite_integral":
            if lower is None or upper is None:
                return {
                    "ok": False,
                    "operation": operation,
                    "error": "Pro určitý integrál musí být zadána dolní i horní mez.",
                }
            expr = parse_math_expression(expression, variable=variable)
            low_expr = parse_math_expression(str(lower), variable=variable)
            up_expr = parse_math_expression(str(upper), variable=variable)
            res = sp.integrate(expr, (var, low_expr, up_expr))
            if res.has(sp.Integral) or res is sp.nan:
                return {
                    "ok": False,
                    "operation": operation,
                    "error": "Určitý integrál se nepodařilo symbolicky vyčíslit.",
                }
            if res in (sp.oo, -sp.oo, sp.zoo):
                return {
                    "ok": True,
                    "operation": operation,
                    "divergent": True,
                    "result_str": str(res),
                    "result_latex": _to_czech_latex(res),
                }
            res_simplified = sp.simplify(res)
            return {
                "ok": True,
                "operation": operation,
                "result_str": str(res_simplified),
                "result_latex": _to_czech_latex(res_simplified),
            }

        if operation == "limit":
            if point is None:
                return {
                    "ok": False,
                    "operation": operation,
                    "error": "Pro výpočet limity musí být zadán limitní bod.",
                }
            expr = parse_math_expression(expression, variable=variable)
            pt_raw = str(point).strip()
            direction = None
            if pt_raw.endswith("+") or pt_raw.endswith("^+"):
                direction = "+"
                pt_raw = re.sub(r"\^?\+$", "", pt_raw).strip()
            elif pt_raw.endswith("-") or pt_raw.endswith("^-"):
                direction = "-"
                pt_raw = re.sub(r"\^?-$", "", pt_raw).strip()

            pt_expr = parse_math_expression(pt_raw, variable=variable)

            if direction is not None:
                res = sp.limit(expr, var, pt_expr, dir=direction)
            elif pt_expr == sp.oo:
                res = sp.limit(expr, var, sp.oo, dir="-")
            elif pt_expr == -sp.oo:
                res = sp.limit(expr, var, -sp.oo, dir="+")
            else:
                lim_plus = sp.limit(expr, var, pt_expr, dir="+")
                lim_minus = sp.limit(expr, var, pt_expr, dir="-")
                if lim_plus != lim_minus:
                    return {
                        "ok": True,
                        "operation": operation,
                        "result_str": "neexistuje",
                        "result_latex": r"\text{limita neexistuje (jednostranné limity se liší)}",
                    }
                res = lim_plus

            if res.has(sp.Limit) or res is sp.nan:
                return {
                    "ok": False,
                    "operation": operation,
                    "error": "Limitu se nepodařilo symbolicky určit.",
                }
            res_simplified = sp.simplify(res) if res not in (sp.oo, -sp.oo, sp.zoo) else res
            return {
                "ok": True,
                "operation": operation,
                "result_str": str(res_simplified),
                "result_latex": _to_czech_latex(res_simplified),
            }

        if operation == "simplify":
            expr = parse_math_expression(expression, variable=variable)
            res = sp.simplify(sp.trigsimp(expr))
            return {
                "ok": True,
                "operation": operation,
                "result_str": str(res),
                "result_latex": _to_czech_latex(res),
            }

        if operation == "determinant":
            mat = parse_matrix_expression(expression, variable=variable)
            if mat.rows != mat.cols:
                return {
                    "ok": False,
                    "operation": operation,
                    "error": "Determinant lze počítat pouze pro čtvercovou matici.",
                }
            det_val = sp.simplify(mat.det())
            return {
                "ok": True,
                "operation": operation,
                "result_str": str(det_val),
                "result_latex": _to_czech_latex(det_val),
            }

        if operation == "matrix_inverse":
            mat = parse_matrix_expression(expression, variable=variable)
            if mat.rows != mat.cols:
                return {
                    "ok": False,
                    "operation": operation,
                    "error": "Inverzní matice existuje pouze pro čtvercovou matici.",
                }
            if sp.simplify(mat.det()) == 0:
                return {
                    "ok": False,
                    "operation": operation,
                    "error": "Matice je singulární (determinant je nulový), inverzní matice neexistuje.",
                }
            inv_mat = sp.simplify(mat.inv())
            return {
                "ok": True,
                "operation": operation,
                "result_str": str(inv_mat.tolist()),
                "result_latex": _to_czech_latex(inv_mat),
            }

        if operation == "matrix_rank":
            mat = parse_matrix_expression(expression, variable=variable)
            rk = int(mat.rank())
            return {
                "ok": True,
                "operation": operation,
                "result_str": str(rk),
                "result_latex": str(rk),
            }

        if operation == "solve_linear_system":
            A, b, symbols = _parse_linear_system_inputs(expression, rhs=rhs)
            Ab = A.row_join(b)
            rank_A = int(A.rank())
            rank_Ab = int(Ab.rank())
            n_vars = A.cols

            if rank_A < rank_Ab:
                return {
                    "ok": True,
                    "operation": operation,
                    "solution_type": "no_solution",
                    "rank_A": rank_A,
                    "rank_augmented": rank_Ab,
                    "result_str": "no_solution",
                    "result_latex": r"\emptyset \text{ (soustava nemá řešení)}",
                }

            sol_set = sp.linsolve((A, b), symbols)
            if not sol_set:
                return {
                    "ok": True,
                    "operation": operation,
                    "solution_type": "no_solution",
                    "rank_A": rank_A,
                    "rank_augmented": rank_Ab,
                    "result_str": "no_solution",
                    "result_latex": r"\emptyset \text{ (soustava nemá řešení)}",
                }

            sol_tuple = list(next(iter(sol_set)))
            # Přejmenování SymPy parametrů tau0, tau1, ... na přehledné t_1, t_2, ...
            tau_syms = sorted(
                {s for expr_item in sol_tuple for s in expr_item.free_symbols if s not in symbols},
                key=lambda s: s.name,
            )
            param_syms = [sp.Symbol(f"t_{i + 1}", real=True) for i in range(len(tau_syms))]
            tau_to_t = dict(zip(tau_syms, param_syms))
            sol_clean = [sp.simplify(item.subs(tau_to_t)) for item in sol_tuple]

            eq_latex_parts = [
                f"{_to_czech_latex(sym)} = {_to_czech_latex(val)}"
                for sym, val in zip(symbols, sol_clean)
            ]
            res_latex = ", \\; ".join(eq_latex_parts)
            if param_syms:
                params_tex = ", ".join(_to_czech_latex(p) for p in param_syms)
                res_latex += f", \\quad {params_tex} \\in \\mathbb{{R}}"

            sol_type = "unique" if rank_A == n_vars else "infinite"
            return {
                "ok": True,
                "operation": operation,
                "solution_type": sol_type,
                "rank_A": rank_A,
                "rank_augmented": rank_Ab,
                "result_str": str([str(v) for v in sol_clean]),
                "result_latex": res_latex,
            }

        if operation == "eigenvalues":
            mat = parse_matrix_expression(expression, variable=variable)
            if mat.rows != mat.cols:
                return {
                    "ok": False,
                    "operation": operation,
                    "error": "Vlastní čísla lze počítat pouze pro čtvercovou matici.",
                }
            lam = sp.Symbol("lambda")
            char_poly = sp.expand((mat - lam * sp.eye(mat.rows)).det())
            eig_dict = mat.eigenvals()
            if not eig_dict:
                return {
                    "ok": False,
                    "operation": operation,
                    "error": "Nepodařilo se symbolicky určit vlastní čísla matice.",
                }
            sorted_eigs = sorted(
                eig_dict.items(),
                key=lambda kv: (0 if kv[0].is_real else 1, str(kv[0])),
            )
            eig_parts = []
            idx_counter = 1
            for val, mult in sorted_eigs:
                val_simp = sp.simplify(val)
                if mult == 1:
                    eig_parts.append(f"\\lambda_{{{idx_counter}}} = {_to_czech_latex(val_simp)}")
                else:
                    idx_end = idx_counter + mult - 1
                    eig_parts.append(
                        f"\\lambda_{{{idx_counter},{idx_end}}} = {_to_czech_latex(val_simp)} \\text{{ (násobnost {mult})}}"
                    )
                idx_counter += mult

            return {
                "ok": True,
                "operation": operation,
                "characteristic_polynomial_latex": _to_czech_latex(char_poly),
                "eigenvalues_str": {str(sp.simplify(k)): int(v) for k, v in sorted_eigs},
                "result_str": str([str(sp.simplify(k)) for k, _ in sorted_eigs]),
                "result_latex": ", \\; ".join(eig_parts),
            }

        return {
            "ok": False,
            "operation": operation,
            "error": f"Neznámá matematická operace: {operation}",
        }
    except Exception as exc:
        return {
            "ok": False,
            "operation": operation,
            "error": str(exc),
        }


def verify_student_answer(
    student_latex: str,
    expected_latex: str,
    variable: str = "x",
    mode: str = "algebraic",
) -> dict:
    """Ověří studentův výsledek i případný řetězec mezivýpočtů krok za krokem proti referenci ze SymPy."""
    if not student_latex or not str(student_latex).strip():
        return {"ok": False, "is_correct": False, "error": "Prázdná odpověď studenta."}

    raw_student = str(student_latex).strip()

    # 1. Speciální kontrola pro soustavy lineárních rovnic (x_1 = ..., x_2 = ... nebo vektor)
    if expected_latex and (
        "x_1 =" in expected_latex
        or "nemá řešení" in expected_latex.lower()
        or r"\emptyset" in expected_latex
    ):
        sys_res = _verify_linear_system_student_answer(raw_student, expected_latex)
        if sys_res is not None:
            return sys_res

    # 2. Očištění případného označení levé strany typu "y = ..." nebo "f'(x) = ..."
    cleaned_student = _strip_lhs_assignment_label(raw_student, variable=variable)

    # 3. Kontrola integrační konstanty + C u neurčitého integrálu
    missing_constant_c = False
    if mode == "antiderivative":
        _, has_c = _strip_integration_constant(cleaned_student, variable=variable)
        missing_constant_c = not has_c

    # 4. Krok-po-kroku kontrola mezivýpočtů (pokud student napsal řetězec S_1 = S_2 = ... = S_n)
    steps = _split_top_level_equals(cleaned_student)
    if len(steps) >= 2:
        step_mode = "antiderivative" if mode == "antiderivative" else "algebraic"
        for idx in range(len(steps) - 1):
            try:
                step_ok = _are_expressions_equivalent(
                    steps[idx],
                    steps[idx + 1],
                    variable=variable,
                    mode=step_mode,
                )
            except Exception as exc:
                return {
                    "ok": False,
                    "is_correct": False,
                    "error": f"Nepodařilo se zkontrolovat krok {idx + 1} -> {idx + 2}: {exc}",
                }
            if not step_ok:
                return {
                    "ok": True,
                    "is_correct": False,
                    "first_error_step": {
                        "from_step_number": idx + 1,
                        "to_step_number": idx + 2,
                        "from_expr": steps[idx],
                        "to_expr": steps[idx + 1],
                    },
                    "detail": (
                        f"Chyba vznikla v úpravě mezi krokem {idx + 1} (${steps[idx]}$) "
                        f"a krokem {idx + 2} (${steps[idx + 1]}$)."
                    ),
                }

    final_student_expr = steps[-1] if steps else cleaned_student

    # 5. Porovnání finálního výrazu s očekávaným výsledkem ze SymPy
    try:
        is_match = _are_expressions_equivalent(
            final_student_expr,
            expected_latex,
            variable=variable,
            mode=mode,
        )
        result_payload: dict = {
            "ok": True,
            "is_correct": bool(is_match),
            "steps_checked": len(steps),
            "missing_constant_c": bool(missing_constant_c),
        }
        if is_match and missing_constant_c:
            result_payload["note"] = (
                "Výraz primitivní funkce je správně, jen nezapomeň u neurčitého integrálu připsat integrační konstantu + C."
            )
        elif not is_match and len(steps) >= 2:
            result_payload["detail"] = (
                "Dosavadní mezivýpočty jsou si navzájem rovny, ale výsledek ještě neodpovídá zadané úloze nebo není dokončen."
            )
        return result_payload
    except Exception as exc:
        return {
            "ok": False,
            "is_correct": False,
            "error": f"Chyba při porovnání výrazů v SymPy: {exc}",
        }