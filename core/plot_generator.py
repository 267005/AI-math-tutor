import io
import math
import re
from typing import Optional
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

try:
    from core.math_verifier import parse_math_expression as _verifier_parse_expr
except Exception:
    _verifier_parse_expr = None

TRANSFORMATIONS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)

X_SYM = sp.Symbol("x", real=True)

LOCAL_DICT = {
    "x": X_SYM,
    "e": sp.E,
    "E": sp.E,
    "pi": sp.pi,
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
    "ln": sp.log,
    "log": sp.log,
    "exp": sp.exp,
    "sqrt": sp.sqrt,
    "Abs": sp.Abs,
    "abs": sp.Abs,
}


def _parse_plot_expr(expr_str: str) -> sp.Expr:
    """Bezpečně převede řetězec funkce jedné proměnné x (včetně české notace) na SymPy výraz."""
    raw = str(expr_str).strip()
    raw = re.sub(r"^\$\$|\$\$$", "", raw).strip()
    raw = re.sub(r"^\$|\$$", "", raw).strip()
    raw = re.sub(r"^(?:f|y)\s*\(\s*x\s*\)\s*=\s*", "", raw)
    raw = re.sub(r"^y\s*=\s*", "", raw)

    if _verifier_parse_expr is not None:
        try:
            expr = _verifier_parse_expr(raw, variable="x")
            other_syms = [s for s in expr.free_symbols if s.name != "x"]
            if other_syms:
                subs_map = {s: sp.Symbol("x", real=True) for s in other_syms if s.name == "t"}
                if subs_map:
                    expr = expr.subs(subs_map)
            return expr.subs(sp.Symbol("x"), X_SYM)
        except Exception:
            pass

    cleaned = raw.replace("^", "**")
    cleaned = re.sub(r"(?<=\d),(?=\d)", ".", cleaned)
    cleaned = re.sub(r"\barccotg\b", "acot", cleaned)
    cleaned = re.sub(r"\barctg\b", "atan", cleaned)
    cleaned = re.sub(r"\bcotgh\b", "coth", cleaned)
    cleaned = re.sub(r"\bcotg\b", "cot", cleaned)
    cleaned = re.sub(r"\btgh\b", "tanh", cleaned)
    cleaned = re.sub(r"\btg\b", "tan", cleaned)
    cleaned = re.sub(r"\bln\b", "log", cleaned)
    expr = parse_expr(cleaned, local_dict=LOCAL_DICT, transformations=TRANSFORMATIONS)
    return expr.subs(sp.Symbol("x"), X_SYM)


def _format_czech_expr_label(expr: sp.Expr) -> str:
    """Zformátuje krátký čitelný popisek výrazu do české notace pro legendu grafu."""
    s = str(sp.simplify(expr))
    s = s.replace("**", "^").replace("*", "·")
    s = re.sub(r"\batan\b", "arctg", s)
    s = re.sub(r"\bacot\b", "arccotg", s)
    s = re.sub(r"\btan\b", "tg", s)
    s = re.sub(r"\bcot\b", "cotg", s)
    s = re.sub(r"\blog\b", "ln", s)
    return s


def _format_line_equation(k: sp.Expr, q: sp.Expr) -> str:
    """Vytvoří čitelný zápis rovnice přímky y = kx + q."""
    k_s = sp.simplify(k)
    q_s = sp.simplify(q)
    if k_s == 0:
        return f"y = {_format_czech_expr_label(q_s)}"
    if k_s == 1:
        k_part = "x"
    elif k_s == -1:
        k_part = "-x"
    else:
        k_part = f"{_format_czech_expr_label(k_s)}·x"

    if q_s == 0:
        return f"y = {k_part}"
    q_val = float(q_s.evalf()) if q_s.is_real else 1.0
    if q_val > 0:
        return f"y = {k_part} + {_format_czech_expr_label(q_s)}"
    return f"y = {k_part} - {_format_czech_expr_label(-q_s)}"


def detect_vertical_asymptotes(
    expression: str,
    x_min: float = -6.0,
    x_max: float = 6.0,
) -> list[float]:
    """Najde svislé asymptoty funkce f(x) na intervalu (x_min, x_max), odfiltruje odstranitelné nespojitosti."""
    try:
        expr = _parse_plot_expr(expression)
        candidates: set[sp.Expr] = set()

        try:
            sings = sp.singularities(expr, X_SYM)
            if isinstance(sings, sp.FiniteSet):
                candidates.update(sings)
        except Exception:
            pass

        _, den = sp.fraction(sp.together(expr))
        if den != 1:
            try:
                den_zeros = sp.solveset(den, X_SYM, domain=sp.Interval.open(x_min, x_max))
                if isinstance(den_zeros, sp.FiniteSet):
                    candidates.update(den_zeros)
            except Exception:
                pass

        vas: list[float] = []
        for c in candidates:
            if not c.is_real:
                continue
            c_val = float(c.evalf())
            if not (x_min < c_val < x_max):
                continue
            # Ověření, že alespoň jedna jednostranná limita jde do +-oo (není to jen odstranitelná nespojitost)
            is_va = False
            for d in ("+", "-"):
                try:
                    lim_val = sp.limit(expr, X_SYM, c, dir=d)
                    if lim_val in (sp.oo, -sp.oo, sp.zoo):
                        is_va = True
                        break
                except Exception:
                    continue
            if is_va and not any(abs(c_val - existing) < 1e-4 for existing in vas):
                vas.append(round(c_val, 6))

        return sorted(vas)
    except Exception:
        return []


def detect_oblique_asymptotes(
    expression: str,
    x_min: float = -6.0,
    x_max: float = 6.0,
) -> list[dict]:
    """Automaticky určí šikmé i vodorovné asymptoty y = kx + q pro x -> +oo a x -> -oo."""
    try:
        expr = _parse_plot_expr(expression)
        results: dict[str, dict] = {}

        for side_key, inf_pt, lim_dir in (
            ("pos", sp.oo, "-"),
            ("neg", -sp.oo, "+"),
        ):
            try:
                k = sp.simplify(sp.limit(expr / X_SYM, X_SYM, inf_pt, dir=lim_dir))
                if not (k.is_real and k.is_finite):
                    continue
                q = sp.simplify(sp.limit(expr - k * X_SYM, X_SYM, inf_pt, dir=lim_dir))
                if not (q.is_real and q.is_finite):
                    continue
                # Přeskočit, pokud samotná funkce je totožná s přímkou y = kx + q
                if sp.simplify(expr - (k * X_SYM + q)) == 0:
                    continue

                results[side_key] = {
                    "k": float(k.evalf()),
                    "q": float(q.evalf()),
                    "k_sym": k,
                    "q_sym": q,
                    "eq_label": _format_line_equation(k, q),
                    "is_horizontal": bool(k == 0),
                }
            except Exception:
                continue

        asymptotes: list[dict] = []
        if "pos" in results and "neg" in results:
            p_res = results["pos"]
            n_res = results["neg"]
            if abs(p_res["k"] - n_res["k"]) < 1e-7 and abs(p_res["q"] - n_res["q"]) < 1e-7:
                kind = "Vodorovná asymptota" if p_res["is_horizontal"] else "Šikmá asymptota"
                asymptotes.append(
                    {
                        "k": p_res["k"],
                        "q": p_res["q"],
                        "x_from": x_min,
                        "x_to": x_max,
                        "label": f"{kind}: {p_res['eq_label']}",
                    }
                )
                return asymptotes

        if "neg" in results:
            n_res = results["neg"]
            kind = "Vodorovná asymptota" if n_res["is_horizontal"] else "Šikmá asymptota"
            asymptotes.append(
                {
                    "k": n_res["k"],
                    "q": n_res["q"],
                    "x_from": x_min,
                    "x_to": min(x_max, 0.0) if "pos" in results else x_max,
                    "label": f"{kind} (x→−∞): {n_res['eq_label']}",
                }
            )
        if "pos" in results:
            p_res = results["pos"]
            kind = "Vodorovná asymptota" if p_res["is_horizontal"] else "Šikmá asymptota"
            asymptotes.append(
                {
                    "k": p_res["k"],
                    "q": p_res["q"],
                    "x_from": max(x_min, 0.0) if "neg" in results else x_min,
                    "x_to": x_max,
                    "label": f"{kind} (x→+∞): {p_res['eq_label']}",
                }
            )
        return asymptotes
    except Exception:
        return []


def _find_real_roots_on_interval(
    eq_expr: sp.Expr,
    x_min: float,
    x_max: float,
) -> list[float]:
    """Najde reálné kořeny rovnice eq_expr = 0 na intervalu (x_min, x_max) symbolicky i numericky."""
    roots: list[float] = []
    num_expr, _ = sp.fraction(sp.together(eq_expr))
    if num_expr == 0:
        return []

    # 1. Symbolické řešení přes solveset
    try:
        sol = sp.solveset(num_expr, X_SYM, domain=sp.Interval.open(x_min, x_max))
        if isinstance(sol, sp.FiniteSet):
            for r in sol:
                if r.is_real:
                    rv = float(r.evalf())
                    if x_min < rv < x_max and math.isfinite(rv):
                        if not any(abs(rv - ex) < 1e-4 for ex in roots):
                            roots.append(rv)
            return sorted(roots)
    except Exception:
        pass

    # 2. Numerický fallback přes změnu znaménka + nsolve pro transcendentní rovnice
    try:
        f_num = sp.lambdify(X_SYM, num_expr, modules=["numpy"])
        xs = np.linspace(x_min + 1e-4, x_max - 1e-4, 400)
        with np.errstate(all="ignore"):
            ys = np.asarray(f_num(xs), dtype=float)
        for i in range(len(xs) - 1):
            y1, y2 = ys[i], ys[i + 1]
            if not (math.isfinite(y1) and math.isfinite(y2)):
                continue
            if abs(y1) < 1e-9:
                rv = float(xs[i])
            elif y1 * y2 < 0 and abs(y1 - y2) < 1e4:
                mid = 0.5 * (float(xs[i]) + float(xs[i + 1]))
                try:
                    sol_n = sp.nsolve(num_expr, X_SYM, mid)
                    rv = float(complex(sol_n).real)
                except Exception:
                    rv = mid
            else:
                continue

            if x_min < rv < x_max and math.isfinite(rv):
                if not any(abs(rv - ex) < 1e-4 for ex in roots):
                    roots.append(rv)
    except Exception:
        pass

    return sorted(roots)


def detect_critical_and_inflection_points(
    expression: str,
    x_min: float = -6.0,
    x_max: float = 6.0,
) -> dict:
    """Určí lokální minima, lokální maxima a inflexní body funkce f(x) na (x_min, x_max)."""
    extrema: list[dict] = []
    inflections: list[dict] = []
    try:
        expr = _parse_plot_expr(expression)
        d1 = sp.simplify(sp.diff(expr, X_SYM))
        d2 = sp.simplify(sp.diff(d1, X_SYM))

        f_fn = sp.lambdify(X_SYM, expr, modules=["numpy"])
        d1_fn = sp.lambdify(X_SYM, d1, modules=["numpy"])
        d2_fn = sp.lambdify(X_SYM, d2, modules=["numpy"])

        eps = max((x_max - x_min) * 1e-4, 1e-4)

        # 1. Lokální extrémy z f'(x) = 0
        for r in _find_real_roots_on_interval(d1, x_min, x_max):
            try:
                with np.errstate(all="ignore"):
                    y0 = float(f_fn(r))
                    left_d1 = float(d1_fn(r - eps))
                    right_d1 = float(d1_fn(r + eps))
                if not (math.isfinite(y0) and abs(y0) < 1e5):
                    continue
                if not (math.isfinite(left_d1) and math.isfinite(right_d1)):
                    continue

                if left_d1 > 1e-8 and right_d1 < -1e-8:
                    extrema.append(
                        {
                            "type": "max",
                            "x": round(r, 4),
                            "y": round(y0, 4),
                            "label": f"Max [{r:g}; {y0:g}]",
                        }
                    )
                elif left_d1 < -1e-8 and right_d1 > 1e-8:
                    extrema.append(
                        {
                            "type": "min",
                            "x": round(r, 4),
                            "y": round(y0, 4),
                            "label": f"Min [{r:g}; {y0:g}]",
                        }
                    )
            except Exception:
                continue

        # 2. Inflexní body z f''(x) = 0 se skutečnou změnou znaménka 2. derivace
        for r in _find_real_roots_on_interval(d2, x_min, x_max):
            try:
                with np.errstate(all="ignore"):
                    y0 = float(f_fn(r))
                    left_d2 = float(d2_fn(r - eps))
                    right_d2 = float(d2_fn(r + eps))
                if not (math.isfinite(y0) and abs(y0) < 1e5):
                    continue
                if not (math.isfinite(left_d2) and math.isfinite(right_d2)):
                    continue

                if left_d2 * right_d2 < 0 and abs(left_d2) > 1e-8 and abs(right_d2) > 1e-8:
                    inflections.append(
                        {
                            "type": "inflection",
                            "x": round(r, 4),
                            "y": round(y0, 4),
                            "label": f"Inflexní [{r:g}; {y0:g}]",
                        }
                    )
            except Exception:
                continue
    except Exception:
        pass

    return {"extrema": extrema, "inflections": inflections}


def _evaluate_expression_curve(
    expr: sp.Expr,
    xs: np.ndarray,
) -> np.ndarray:
    """Vyčíslí SymPy výraz na poli xs a vloží NaN do míst nespojitosti / svislých asymptot."""
    f_num = sp.lambdify(X_SYM, expr, modules=["numpy"])
    with np.errstate(all="ignore"):
        raw_y = f_num(xs)
        if np.ndim(raw_y) == 0:
            ys = np.full_like(xs, float(np.real(raw_y)), dtype=float)
        else:
            raw_arr = np.asarray(raw_y)
            if np.iscomplexobj(raw_arr):
                ys = np.where(np.abs(raw_arr.imag) < 1e-7, raw_arr.real, np.nan).astype(float)
            else:
                ys = raw_arr.astype(float)

    ys = np.where(np.isfinite(ys), ys, np.nan)
    ys = np.where(np.abs(ys) > 1e5, np.nan, ys)

    # Přerušení čáry u skokových nespojitostí a svislých asymptot
    finite_vals = ys[np.isfinite(ys)]
    if finite_vals.size > 10:
        q10, q90 = np.percentile(finite_vals, [10, 90])
        spread = max(float(q90 - q10), 4.0)
        jump_limit = spread * 3.5
        diffs = np.abs(np.diff(ys))
        jump_indices = np.where(diffs > jump_limit)[0]
        for idx in jump_indices:
            ys[idx] = np.nan
            if idx + 1 < len(ys):
                ys[idx + 1] = np.nan

    return ys


def _compute_robust_y_bounds(
    y_arrays: list[np.ndarray],
    anchor_ys: list[float],
) -> tuple[float, float]:
    """Vypočítá rozumný rozsah osy y, aby póly racionálních funkcí nezploštily křivku."""
    clipped_chunks = []
    for arr in y_arrays:
        fin = arr[np.isfinite(arr)]
        if fin.size > 0:
            p5, p95 = np.percentile(fin, [5, 95])
            span = max(float(p95 - p5), 2.0)
            reasonable = fin[(fin >= p5 - 1.5 * span) & (fin <= p95 + 1.5 * span)]
            if reasonable.size > 0:
                clipped_chunks.append(reasonable)

    if not clipped_chunks:
        return -6.0, 6.0

    all_y = np.concatenate(clipped_chunks)
    lo = float(np.min(all_y))
    hi = float(np.max(all_y))

    for ay in anchor_ys:
        if math.isfinite(ay) and abs(ay) < 500:
            lo = min(lo, ay)
            hi = max(hi, ay)

    # Zahrnout osu x (y = 0), pokud je blízko
    if lo > 0 and lo < 3.0:
        lo = 0.0
    if hi < 0 and hi > -3.0:
        hi = 0.0

    span = max(hi - lo, 2.0)
    pad = 0.16 * span
    return lo - pad, hi + pad


def generate_function_plot(
    expressions: list[str],
    labels: Optional[list[str]] = None,
    x_min: float = -5.0,
    x_max: float = 5.0,
    y_min: Optional[float] = None,
    y_max: Optional[float] = None,
    title: str = "Graf funkce",
    vertical_asymptotes: Optional[list[float]] = None,
    shade_interval: Optional[list[float]] = None,
    highlight_points: Optional[list[list[float]]] = None,
    auto_curve_analysis: bool = False,
    oblique_asymptotes: Optional[list[dict]] = None,
    taylor_center: Optional[float] = None,
    taylor_degrees: Optional[list[int]] = None,
    tangent_at: Optional[float] = None,
) -> dict:
    """Vykreslí přesný graf jedné nebo více funkcí včetně asymptot, extrémů, inflexních bodů, tečny a Taylorových polynomů."""
    try:
        if not expressions:
            return {"ok": False, "error": "Nebyl zadán žádný předpis funkce k vykreslení."}

        x_lo = float(x_min)
        x_hi = float(x_max)
        if x_lo >= x_hi:
            x_lo, x_hi = -5.0, 5.0

        parsed_exprs: list[sp.Expr] = []
        clean_labels: list[str] = []
        for idx, raw_e in enumerate(expressions):
            pe = _parse_plot_expr(raw_e)
            parsed_exprs.append(pe)
            if labels and idx < len(labels) and labels[idx]:
                clean_labels.append(str(labels[idx]))
            else:
                prefix = "f(x)" if idx == 0 else f"g_{idx}(x)"
                clean_labels.append(f"{prefix} = {_format_czech_expr_label(pe)}")

        primary_expr_str = expressions[0]
        primary_expr = parsed_exprs[0]

        # Automatická detekce svislých asymptot, šikmých asymptot a významných bodů při průběhu funkce
        vas_list: list[float] = list(vertical_asymptotes) if vertical_asymptotes else []
        oblique_list: list[dict] = list(oblique_asymptotes) if oblique_asymptotes else []
        extrema_pts: list[dict] = []
        inflection_pts: list[dict] = []

        if auto_curve_analysis:
            if not vas_list:
                vas_list = detect_vertical_asymptotes(primary_expr_str, x_min=x_lo, x_max=x_hi)
            if not oblique_list:
                oblique_list = detect_oblique_asymptotes(primary_expr_str, x_min=x_lo, x_max=x_hi)
            crit = detect_critical_and_inflection_points(primary_expr_str, x_min=x_lo, x_max=x_hi)
            extrema_pts = crit.get("extrema", [])
            inflection_pts = crit.get("inflections", [])

        # Příprava pomocných křivek: Taylorovy polynomy 1., 3., 5. stupně a tečna
        extra_curves: list[tuple[sp.Expr, str, str, str]] = []
        taylor_anchor_pt: Optional[tuple[float, float, str]] = None

        if taylor_center is not None:
            x0_val = float(taylor_center)
            x0_sym = sp.Rational(str(x0_val)) if abs(x0_val - round(x0_val)) > 1e-9 else sp.Integer(int(round(x0_val)))
            degs = taylor_degrees if taylor_degrees else [1, 3, 5]
            taylor_palette = ["#fbbf24", "#38bdf8", "#c084fc", "#fb7185"]
            taylor_styles = ["--", "-.", ":", "--"]
            for idx_d, deg in enumerate(degs):
                try:
                    t_poly = sp.series(primary_expr, X_SYM, x0_sym, int(deg) + 1).removeO()
                    t_label = f"T_{int(deg)}(x) = {_format_czech_expr_label(t_poly)}"
                    if len(t_label) > 42:
                        t_label = f"Taylorův polynom T_{int(deg)}(x) v x₀ = {x0_val:g}"
                    extra_curves.append(
                        (
                            t_poly,
                            t_label,
                            taylor_palette[idx_d % len(taylor_palette)],
                            taylor_styles[idx_d % len(taylor_styles)],
                        )
                    )
                except Exception:
                    continue
            try:
                y0_t = float(primary_expr.subs(X_SYM, x0_sym).evalf())
                if math.isfinite(y0_t):
                    taylor_anchor_pt = (x0_val, y0_t, f"Střed x₀ = {x0_val:g}")
            except Exception:
                pass

        if tangent_at is not None:
            xt_val = float(tangent_at)
            xt_sym = sp.Rational(str(xt_val)) if abs(xt_val - round(xt_val)) > 1e-9 else sp.Integer(int(round(xt_val)))
            try:
                yt_sym = primary_expr.subs(X_SYM, xt_sym)
                slope_sym = sp.diff(primary_expr, X_SYM).subs(X_SYM, xt_sym)
                tang_expr = sp.simplify(yt_sym + slope_sym * (X_SYM - xt_sym))
                tang_label = f"Tečna v x₀={xt_val:g}: {_format_line_equation(slope_sym, yt_sym - slope_sym * xt_sym)}"
                extra_curves.append((tang_expr, tang_label, "#fbbf24", "--"))
                yt_val = float(yt_sym.evalf())
                if math.isfinite(yt_val) and taylor_anchor_pt is None:
                    taylor_anchor_pt = (xt_val, yt_val, f"Dotyk [{xt_val:g}; {yt_val:g}]")
            except Exception:
                pass

        # Vyčíslení křivek na husté mřížce
        xs = np.linspace(x_lo, x_hi, 1600)
        main_y_arrays = [_evaluate_expression_curve(pe, xs) for pe in parsed_exprs]
        extra_y_arrays = [_evaluate_expression_curve(ec[0], xs) for ec in extra_curves]

        anchor_ys: list[float] = []
        for pt in extrema_pts + inflection_pts:
            anchor_ys.append(float(pt["y"]))
        if highlight_points:
            for hp in highlight_points:
                if len(hp) >= 2:
                    anchor_ys.append(float(hp[1]))
        if taylor_anchor_pt is not None:
            anchor_ys.append(taylor_anchor_pt[1])

        auto_y_lo, auto_y_hi = _compute_robust_y_bounds(main_y_arrays, anchor_ys)
        final_y_lo = float(y_min) if y_min is not None else auto_y_lo
        final_y_hi = float(y_max) if y_max is not None else auto_y_hi
        if final_y_lo >= final_y_hi:
            final_y_lo, final_y_hi = -6.0, 6.0

        # Tmavý křídový styl ladící s UI aplikace
        bg_fig = "#0f1e18"
        bg_ax = "#14261f"
        grid_col = "#29463a"
        axis_col = "#8fb3a3"
        text_col = "#e8f3ee"
        curve_colors = ["#4ade80", "#38bdf8", "#f472b6", "#facc15"]

        fig, ax = plt.subplots(figsize=(8.2, 4.9), dpi=160)
        fig.patch.set_facecolor(bg_fig)
        ax.set_facecolor(bg_ax)

        # Souřadnicové osy x = 0 a y = 0
        ax.axhline(0, color=axis_col, linewidth=1.0, alpha=0.65, zorder=2)
        ax.axvline(0, color=axis_col, linewidth=1.0, alpha=0.65, zorder=2)
        ax.grid(True, linestyle=":", linewidth=0.75, color=grid_col, alpha=0.85, zorder=1)

        # Vybarvení plochy pod první křivkou u určitého integrálu
        if shade_interval and len(shade_interval) >= 2:
            a_s, b_s = sorted([float(shade_interval[0]), float(shade_interval[1])])
            mask_shade = (xs >= a_s) & (xs <= b_s) & np.isfinite(main_y_arrays[0])
            ax.fill_between(
                xs[mask_shade],
                0,
                main_y_arrays[0][mask_shade],
                color="#4ade80",
                alpha=0.22,
                label=f"Plocha na [{a_s:g}, {b_s:g}]",
                zorder=2,
            )

        # Hlavní křivky funkcí
        for idx, (ys, lbl) in enumerate(zip(main_y_arrays, clean_labels)):
            ax.plot(
                xs,
                ys,
                color=curve_colors[idx % len(curve_colors)],
                linewidth=2.3,
                label=lbl,
                zorder=4,
            )

        # Taylorovy polynomy / tečna
        for (ec_expr, ec_label, ec_color, ec_style), ec_ys in zip(extra_curves, extra_y_arrays):
            ax.plot(
                xs,
                ec_ys,
                color=ec_color,
                linestyle=ec_style,
                linewidth=1.8,
                alpha=0.92,
                label=ec_label,
                zorder=3,
            )

        # Svislé asymptoty
        for idx_va, va_x in enumerate(vas_list):
            if x_lo <= va_x <= x_hi:
                ax.axvline(
                    va_x,
                    color="#f87171",
                    linestyle="--",
                    linewidth=1.45,
                    alpha=0.9,
                    label=f"Svislá asymptota: x = {va_x:g}" if idx_va < 3 else None,
                    zorder=3,
                )

        # Šikmé a vodorovné asymptoty
        for asym in oblique_list:
            xa = np.linspace(float(asym["x_from"]), float(asym["x_to"]), 300)
            ya = float(asym["k"]) * xa + float(asym["q"])
            ax.plot(
                xa,
                ya,
                color="#fb923c",
                linestyle="--",
                linewidth=1.55,
                alpha=0.92,
                label=asym["label"],
                zorder=3,
            )

        # Lokální extrémy (minima a maxima)
        plotted_max_legend = False
        plotted_min_legend = False
        for idx_e, ep in enumerate(extrema_pts):
            ex, ey = float(ep["x"]), float(ep["y"])
            if not (x_lo <= ex <= x_hi and final_y_lo <= ey <= final_y_hi):
                continue
            is_max = ep["type"] == "max"
            pt_col = "#f43f5e" if is_max else "#34d399"
            leg_lbl = None
            if is_max and not plotted_max_legend:
                leg_lbl = "Lokální maximum"
                plotted_max_legend = True
            elif not is_max and not plotted_min_legend:
                leg_lbl = "Lokální minimum"
                plotted_min_legend = True

            ax.scatter([ex], [ey], color=pt_col, edgecolor="#ffffff", linewidth=1.1, s=58, zorder=6, label=leg_lbl)
            dy_off = 12 if is_max else -16
            dx_off = 8 if ex < (x_lo + x_hi) * 0.65 else -68
            ax.annotate(
                ep["label"],
                xy=(ex, ey),
                xytext=(dx_off, dy_off),
                textcoords="offset points",
                fontsize=8.2,
                fontweight="bold",
                color=pt_col,
                bbox=dict(boxstyle="round,pad=0.2", fc=bg_fig, ec=pt_col, alpha=0.88, lw=0.8),
                zorder=7,
            )

        # Inflexní body
        for idx_i, ip in enumerate(inflection_pts):
            ix, iy = float(ip["x"]), float(ip["y"])
            if not (x_lo <= ix <= x_hi and final_y_lo <= iy <= final_y_hi):
                continue
            ax.scatter(
                [ix],
                [iy],
                marker="D",
                color="#fbbf24",
                edgecolor="#ffffff",
                linewidth=1.0,
                s=52,
                zorder=6,
                label="Inflexní bod" if idx_i == 0 else None,
            )
            dx_off = 8 if ix < (x_lo + x_hi) * 0.65 else -72
            dy_off = -16 if (idx_i % 2 == 0) else 12
            ax.annotate(
                ip["label"],
                xy=(ix, iy),
                xytext=(dx_off, dy_off),
                textcoords="offset points",
                fontsize=8.0,
                color="#fbbf24",
                bbox=dict(boxstyle="round,pad=0.2", fc=bg_fig, ec="#fbbf24", alpha=0.88, lw=0.8),
                zorder=7,
            )

        # Ručně předané významné body (highlight_points) nebo střed Taylorova rozvoje / tečny
        if highlight_points:
            for idx_hp, hp in enumerate(highlight_points):
                if len(hp) < 2:
                    continue
                hx, hy = float(hp[0]), float(hp[1])
                if x_lo <= hx <= x_hi and final_y_lo <= hy <= final_y_hi:
                    ax.scatter(
                        [hx],
                        [hy],
                        color="#38bdf8",
                        edgecolor="#ffffff",
                        linewidth=1.1,
                        s=55,
                        zorder=6,
                        label="Významný bod" if idx_hp == 0 else None,
                    )
                    ax.annotate(
                        f"[{hx:g}; {hy:g}]",
                        xy=(hx, hy),
                        xytext=(7, 9),
                        textcoords="offset points",
                        fontsize=8.0,
                        color="#38bdf8",
                        zorder=7,
                    )

        if taylor_anchor_pt is not None:
            tx, ty, tlbl = taylor_anchor_pt
            if x_lo <= tx <= x_hi and final_y_lo <= ty <= final_y_hi:
                ax.scatter([tx], [ty], color="#ffffff", edgecolor="#fbbf24", linewidth=1.6, s=60, zorder=6)
                ax.annotate(
                    tlbl,
                    xy=(tx, ty),
                    xytext=(8, 10),
                    textcoords="offset points",
                    fontsize=8.2,
                    fontweight="bold",
                    color="#fef08a",
                    bbox=dict(boxstyle="round,pad=0.2", fc=bg_fig, ec="#fbbf24", alpha=0.9, lw=0.8),
                    zorder=7,
                )

        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(final_y_lo, final_y_hi)
        ax.set_xlabel("x", color=text_col, fontsize=10, fontweight="bold")
        ax.set_ylabel("y", color=text_col, fontsize=10, fontweight="bold")
        ax.set_title(title, color=text_col, fontsize=11.5, fontweight="bold", pad=10)

        ax.tick_params(colors=axis_col, labelsize=8.8)
        for spine in ax.spines.values():
            spine.set_color(grid_col)
            spine.set_linewidth(1.0)

        handles, leg_labels = ax.get_legend_handles_labels()
        if handles:
            leg = ax.legend(
                loc="best",
                fontsize=8.2,
                framealpha=0.88,
                facecolor=bg_fig,
                edgecolor=grid_col,
            )
            for txt in leg.get_texts():
                txt.set_color(text_col)

        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=160, facecolor=fig.get_facecolor())
        plt.close(fig)

        return {
            "ok": True,
            "image_bytes": buf.getvalue(),
            "detected_vertical_asymptotes": vas_list,
            "detected_oblique_asymptotes": [a["label"] for a in oblique_list],
            "detected_extrema": [e["label"] for e in extrema_pts],
            "detected_inflections": [i["label"] for i in inflection_pts],
        }
    except Exception as exc:
        try:
            plt.close("all")
        except Exception:
            pass
        return {
            "ok": False,
            "error": f"Chyba při vykreslování grafu: {exc}",
        }