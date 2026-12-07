#!/usr/bin/env python3
"""Robust symbolic + numeric MATH-500 \\boxed{} answer extractor and equivalence grader.

Handles:
- Nested braces in \\boxed{...} and \\fbox{...}
- LaTeX formatting cleanup (\\left, \\right, \\text{}, \\mathrm{}, \\dfrac/\\tfrac, \\$, \\,, \\!, %)
- Tuple / interval / comma-separated list comparison element-by-element
- Equation strips (e.g., x = 5 vs 5)
- SymPy symbolic equivalence + high-precision numeric equivalence fallback
"""
from __future__ import annotations

import math
import re
from typing import Any

import sympy as sp
from sympy.parsing.sympy_parser import (
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

_TRANSFORMS = standard_transformations + (implicit_multiplication_application,)


def extract_boxed(text: str) -> str | None:
    """Extract the last \\boxed{...} (or \\fbox{...}) payload with balanced brace matching."""
    for macro in ("\\boxed{", "\\fbox{"):
        idx = text.rfind(macro)
        if idx >= 0:
            i = idx + len(macro)
            depth = 1
            out: list[str] = []
            while i < len(text) and depth > 0:
                ch = text[i]
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        break
                out.append(ch)
                i += 1
            if depth == 0:
                return "".join(out).strip()
    # Fallback: \boxed single token like \boxed 5
    m = list(re.finditer(r"\\boxed\s+([^\s\$\.,;]+)", text))
    if m:
        return m[-1].group(1).strip()
    return None


def _strip_braced_cmd(s: str, cmd: str) -> str:
    """Replace \\cmd{content} -> content with balanced braces."""
    out = s
    pat = "\\" + cmd + "{"
    while True:
        idx = out.find(pat)
        if idx < 0:
            break
        i = idx + len(pat)
        depth = 1
        inner = []
        while i < len(out) and depth > 0:
            ch = out[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    break
            inner.append(ch)
            i += 1
        out = out[:idx] + "".join(inner) + out[i + 1 :]
    return out


def _convert_fracs(s: str) -> str:
    """Convert \\frac{a}{b}, \\dfrac{a}{b}, \\tfrac{a}{b}, and shorthand \\frac12 to ((a)/(b))."""
    out = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    # Shorthand \frac12 -> \frac{1}{2}
    out = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*([0-9a-zA-Z])", r"\\frac{\1}{\2}", out)
    out = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*\{", r"\\frac{\1}{", out)
    while "\\frac" in out:
        idx = out.find("\\frac")
        i = idx + len("\\frac")
        while i < len(out) and out[i].isspace():
            i += 1
        if i >= len(out) or out[i] != "{":
            break
        # Read numerator
        i += 1
        depth = 1
        num = []
        while i < len(out) and depth > 0:
            ch = out[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    break
            num.append(ch)
            i += 1
        i += 1
        while i < len(out) and out[i].isspace():
            i += 1
        if i >= len(out) or out[i] != "{":
            break
        i += 1
        depth = 1
        den = []
        while i < len(out) and depth > 0:
            ch = out[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    break
            den.append(ch)
            i += 1
        repl = f"(({''.join(num)})/({''.join(den)}))"
        out = out[:idx] + repl + out[i + 1 :]
    return out


def _convert_sqrt(s: str) -> str:
    """Convert \\sqrt{x} and \\sqrt[n]{x} and \\sqrt2 to SymPy syntax."""
    out = s
    # \sqrt[n]{x} -> (x)**(1/(n))
    while "\\sqrt[" in out:
        idx = out.find("\\sqrt[")
        end_br = out.find("]", idx + 6)
        if end_br < 0:
            break
        n_str = out[idx + 6 : end_br]
        i = end_br + 1
        while i < len(out) and out[i].isspace():
            i += 1
        if i >= len(out) or out[i] != "{":
            break
        i += 1
        depth = 1
        arg = []
        while i < len(out) and depth > 0:
            ch = out[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    break
            arg.append(ch)
            i += 1
        out = out[:idx] + f"(({''.join(arg)})**(1/({n_str})))" + out[i + 1 :]
    # Shorthand \sqrt2 -> \sqrt{2}
    out = re.sub(r"\\sqrt\s*([0-9a-zA-Z])", r"\\sqrt{\1}", out)
    while "\\sqrt{" in out:
        idx = out.find("\\sqrt{")
        i = idx + 6
        depth = 1
        arg = []
        while i < len(out) and depth > 0:
            ch = out[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    break
            arg.append(ch)
            i += 1
        out = out[:idx] + f"sqrt({''.join(arg)})" + out[i + 1 :]
    return out


def normalize_latex_str(raw: str) -> str:
    s = raw.strip()
    s = s.replace("\n", " ").replace("\r", " ")
    # Remove outer $ or \( \)
    s = s.strip("$")
    if s.startswith("\\(") and s.endswith("\\)"):
        s = s[2:-2].strip()
    if s.startswith("\\[") and s.endswith("\\]"):
        s = s[2:-2].strip()
    # Trailing punctuation
    s = s.rstrip(". ")
    # Remove formatting commands
    for cmd in ("text", "textrm", "mathrm", "mathbf", "textbf", "mathit", "mbox", "hbox", "operatorname", "displaystyle"):
        s = _strip_braced_cmd(s, cmd)
    s = s.replace("\\displaystyle", "")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\bigl", "").replace("\\bigr", "").replace("\\Bigl", "").replace("\\Bigr", "")
    s = s.replace("\\,", "").replace("\\!", "").replace("\\;", "").replace("\\:", "").replace("\\ ", " ")
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("\\div", "/")
    s = s.replace("^{\\circ}", "").replace("^\\circ", "").replace("\\circ", "").replace("°", "")
    s = s.replace("\\%", "").replace("%", "")
    s = s.replace("\\$", "").replace("$", "")
    s = s.replace("\\infty", "oo")
    s = s.replace("\\pi", "pi").replace("π", "pi")
    s = s.replace("\\theta", "theta").replace("\\alpha", "alpha").replace("\\beta", "beta")
    # Remove thousand commas inside pure numbers like 1,000 -> 1000 (not tuples like (3, 4))
    if "(" not in s and "[" not in s:
        s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    # Strip trailing units like "inches", "dollars", "degrees", "cm", "sq units" if preceded by number
    s = re.sub(r"\s+(degrees?|dollars?|cents?|units?|cm|m|ft|in|km|hours?|minutes?|seconds?|ways?|meters?|miles?)$", "", s, flags=re.IGNORECASE)
    return s.strip()


def _latex_to_sympy(s: str) -> sp.Expr | None:
    expr_str = normalize_latex_str(s)
    # Strip leading variable assignment like "x = 5" -> "5"
    if "=" in expr_str and expr_str.count("=") == 1:
        lhs, rhs = expr_str.split("=", 1)
        if re.fullmatch(r"\s*[a-zA-Z_][a-zA-Z0-9_]*(\([a-zA-Z0-9_, ]*\))?\s*", lhs):
            expr_str = rhs.strip()
    expr_str = _convert_fracs(expr_str)
    expr_str = _convert_sqrt(expr_str)
    # Convert ^{...} and ^x to **
    expr_str = expr_str.replace("^", "**")
    # Convert remaining braces { ... } -> ( ... )
    expr_str = expr_str.replace("{", "(").replace("}", ")")
    # Replace \sin, \cos, \tan, \ln, \log
    for fn in ("sin", "cos", "tan", "cot", "sec", "csc", "arcsin", "arccos", "arctan", "ln", "log", "exp"):
        expr_str = expr_str.replace("\\" + fn, fn)
    expr_str = expr_str.replace(" ", "")
    if not expr_str:
        return None
    local_dict = {
        "pi": sp.pi,
        "e": sp.E,
        "i": sp.I,
        "oo": sp.oo,
        "sqrt": sp.sqrt,
        "sin": sp.sin,
        "cos": sp.cos,
        "tan": sp.tan,
        "cot": sp.cot,
        "sec": sp.sec,
        "csc": sp.csc,
        "ln": sp.log,
        "log": sp.log,
        "exp": sp.exp,
    }
    try:
        return parse_expr(expr_str, local_dict=local_dict, transformations=_TRANSFORMS, evaluate=True)
    except Exception:
        return None


def _split_top_level_commas(s: str) -> list[str]:
    parts: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in s:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        if ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur).strip())
    return parts


def _exprs_equal(e1: sp.Expr, e2: sp.Expr, tol: float = 1e-6) -> bool:
    try:
        if e1 == e2:
            return True
        diff = sp.simplify(e1 - e2)
        if diff == 0:
            return True
        if diff.is_Number and abs(complex(diff.evalf())) < tol:
            return True
        # Numeric fallback if free symbols match or empty
        if not (e1.free_symbols or e2.free_symbols):
            v1 = complex(e1.evalf(30))
            v2 = complex(e2.evalf(30))
            if abs(v1 - v2) <= tol * max(1.0, abs(v1), abs(v2)):
                return True
        elif e1.free_symbols == e2.free_symbols:
            # Random numerical probing on identical symbol sets
            syms = sorted(e1.free_symbols, key=lambda x: x.name)
            for seed_val in (1.37, 2.71, 4.19):
                subs = {sym: seed_val + 0.31 * k for k, sym in enumerate(syms)}
                v1 = complex(e1.subs(subs).evalf(20))
                v2 = complex(e2.subs(subs).evalf(20))
                if not (math.isfinite(v1.real) and math.isfinite(v2.real)):
                    return False
                if abs(v1 - v2) > tol * max(1.0, abs(v1), abs(v2)):
                    return False
            return True
    except Exception:
        return False
    return False


def grade_math_answer(pred: str | None, gold: str) -> bool:
    """Return True iff predicted answer is mathematically equivalent to gold MATH-500 answer."""
    if pred is None:
        return False
    p_norm = normalize_latex_str(pred)
    g_norm = normalize_latex_str(gold)
    if not p_norm:
        return False
    # Exact normalized string match (ignoring spaces)
    if p_norm.replace(" ", "").lower() == g_norm.replace(" ", "").lower():
        return True

    # Handle ordered tuples / intervals like (3, pi/2) or [0, 1)
    if (
        len(p_norm) >= 2
        and len(g_norm) >= 2
        and p_norm[0] == g_norm[0]
        and p_norm[-1] == g_norm[-1]
        and p_norm[0] in "([{"
        and p_norm[-1] in ")]}"
    ):
        p_parts = _split_top_level_commas(p_norm[1:-1])
        g_parts = _split_top_level_commas(g_norm[1:-1])
        if len(p_parts) == len(g_parts) and len(p_parts) > 1:
            return all(grade_math_answer(a, b) for a, b in zip(p_parts, g_parts))

    # Handle bare comma-separated lists (e.g., "1, -2" vs "-2, 1" for "find all integers..." questions;
    # ordered tuples/intervals wrapped in (), [], {} were already handled strictly in-order above)
    p_parts = _split_top_level_commas(p_norm)
    g_parts = _split_top_level_commas(g_norm)
    if len(p_parts) == len(g_parts) and len(p_parts) > 1:
        if all(grade_math_answer(a, b) for a, b in zip(p_parts, g_parts)):
            return True
        # Unordered multiset matching for bare comma-separated solution sets
        used = [False] * len(g_parts)
        all_matched = True
        for a in p_parts:
            found = False
            for j, b in enumerate(g_parts):
                if not used[j] and grade_math_answer(a, b):
                    used[j] = True
                    found = True
                    break
            if not found:
                all_matched = False
                break
        if all_matched:
            return True

    # Handle LaTeX base subscript like 1011_2 vs 1011_{2}
    if re.sub(r"[\{\}\s]", "", p_norm) == re.sub(r"[\{\}\s]", "", g_norm):
        return True

    # SymPy equivalence
    ep = _latex_to_sympy(pred)
    eg = _latex_to_sympy(gold)
    if ep is not None and eg is not None:
        return _exprs_equal(ep, eg)
    return False


if __name__ == "__main__":
    # Built-in self-tests
    cases = [
        ("\\left( 3, \\frac{\\pi}{2} \\right)", "(3, \\pi/2)", True),
        ("p - q", "p-q", True),
        ("\\frac{14}{3}", "14/3", True),
        ("\\dfrac{1}{2} + \\dfrac{1}{3}", "5/6", True),
        ("x = 42", "42", True),
        ("\\sqrt{12}", "2\\sqrt{3}", True),
        ("45^\\circ", "45", True),
        ("0.5", "\\frac{1}{2}", True),
        ("1,024", "1024", True),
        ("\\frac{14}{3}", "4", False),
        ("(3, \\pi/2)", "(3, \\pi)", False),
        ("-2, 1", "1,-2", True),
        ("(1, 2)", "(2, 1)", False),
        (None, "5", False),
    ]
    for a, b, exp in cases:
        got = grade_math_answer(a, b)
        assert got == exp, f"Failed on ({a!r}, {b!r}): expected {exp}, got {got}"
    print(f"All {len(cases)} math_grader self-tests PASSED!")
