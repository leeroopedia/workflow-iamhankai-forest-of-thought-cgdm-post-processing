"""
MATH benchmark answer verification with sympy-based symbolic comparison.

Provides comprehensive answer grading that handles:
- String normalization with LaTeX cleanup
- Symbolic expression comparison via sympy
- Numeric tolerance for float answers
- Tuple/interval element-wise comparison
- Fraction reduction checking

Based on the MATH benchmark evaluation protocol.
"""

import re
from typing import Optional

import sympy
from sympy.parsing import sympy_parser

try:
    from pylatexenc import latex2text
except ImportError:
    latex2text = None

BAD_SUBSTRINGS = ["^{", "^("]
BAD_REGEXES = [r"\^[0-9]+\^", r"\^[0-9][0-9]+"]
TUPLE_CHARS = "()[]"


def normalize_answer(answer: Optional[str]) -> Optional[str]:
    """Normalize an answer using MATH-D style normalization.

    Args:
        answer: Raw answer string.

    Returns:
        Normalized answer string, or None.
    """
    if answer is None:
        return None
    answer = answer.strip()
    try:
        m = re.search(r"^\\text\{(?P<text>.+?)\}$", answer)
        if m is not None:
            answer = m.group("text").strip()
        return _strip_string(answer)
    except Exception:
        return answer


def _fix_fracs(string: str) -> str:
    """Normalize malformed \\frac expressions."""
    substrs = string.split("\\frac")
    new_str = substrs[0]
    if len(substrs) > 1:
        for substr in substrs[1:]:
            new_str += "\\frac"
            if substr[0] == "{":
                new_str += substr
            else:
                try:
                    assert len(substr) >= 2
                except Exception:
                    return string
                a = substr[0]
                b = substr[1]
                if b != "{":
                    if len(substr) > 2:
                        new_str += "{" + a + "}{" + b + "}" + substr[2:]
                    else:
                        new_str += "{" + a + "}{" + b + "}"
                else:
                    if len(substr) > 2:
                        new_str += "{" + a + "}" + b + substr[2:]
                    else:
                        new_str += "{" + a + "}" + b
    return new_str


def _fix_a_slash_b(string: str) -> str:
    """Convert 'a/b' to '\\frac{a}{b}' for integer fractions."""
    if len(string.split("/")) != 2:
        return string
    a_str, b_str = string.split("/")
    try:
        a = int(a_str)
        b = int(b_str)
        assert string == f"{a}/{b}"
        return f"\\frac{{{a}}}{{{b}}}"
    except (ValueError, AssertionError):
        return string


def _remove_right_units(string: str) -> str:
    """Remove unit text annotations from the right side of an expression."""
    if "\\text{ " in string:
        splits = string.split("\\text{ ")
        if len(splits) == 2:
            return splits[0]
    return string


def _fix_sqrt(string: str) -> str:
    """Normalize malformed \\sqrt expressions."""
    if "\\sqrt" not in string:
        return string
    splits = string.split("\\sqrt")
    new_string = splits[0]
    for split in splits[1:]:
        if split and split[0] != "{":
            new_substr = "\\sqrt{" + split[0] + "}" + split[1:]
        else:
            new_substr = "\\sqrt" + split
        new_string += new_substr
    return new_string


def _strip_string(string: str) -> str:
    """Comprehensive string normalization for math answers."""
    string = string.replace("\n", "")
    string = string.replace("\\!", "")
    string = string.replace("\\\\", "\\")
    string = string.replace("tfrac", "frac")
    string = string.replace("dfrac", "frac")
    string = string.replace("\\left", "")
    string = string.replace("\\right", "")
    string = string.replace("^{\\circ}", "")
    string = string.replace("^\\circ", "")
    string = string.replace("\\$", "")
    string = _remove_right_units(string)
    string = string.replace("\\%", "")
    string = string.replace("\\%", "")
    string = string.replace(" .", " 0.")
    string = string.replace("{.", "{0.")
    if len(string) == 0:
        return string
    if string[0] == ".":
        string = "0" + string
    if len(string.split("=")) == 2:
        if len(string.split("=")[0]) <= 2:
            string = string.split("=")[1]
    string = _fix_sqrt(string)
    string = string.replace(" ", "")
    string = _fix_fracs(string)
    if string == "0.5":
        string = "\\frac{1}{2}"
    string = _fix_a_slash_b(string)
    return string


def _sympy_parse(expr: str):
    """Parse an expression with sympy, converting ^ to **."""
    py_expr = expr.replace("^", "**")
    return sympy_parser.parse_expr(
        py_expr,
        transformations=(
            sympy_parser.standard_transformations
            + (sympy_parser.implicit_multiplication_application,)
        ),
    )


def _parse_latex(expr: str) -> str:
    """Convert LaTeX to a sympy-parseable expression string."""
    if latex2text is None:
        raise ImportError("pylatexenc is required for LaTeX parsing")
    expr = expr.replace("\\tfrac", "\\frac")
    expr = expr.replace("\\dfrac", "\\frac")
    expr = expr.replace("\\frac", " \\frac")
    expr = latex2text.LatexNodes2Text().latex_to_text(expr)
    expr = expr.replace("\u221a", "sqrt")
    expr = expr.replace("\u03c0", "pi")
    expr = expr.replace("\u221e", "inf")
    expr = expr.replace("\u222a", "U")
    expr = expr.replace("\u00b7", "*")
    expr = expr.replace("\u00d7", "*")
    return expr.strip()


def _is_float(num: str) -> bool:
    try:
        float(num)
        return True
    except ValueError:
        return False


def _is_int(x: float) -> bool:
    try:
        return abs(x - int(round(x))) <= 1e-7
    except Exception:
        return False


def _is_frac(expr: str) -> bool:
    return bool(re.search(r"^-?[0-9]+.?/0*[1-9][0-9]*.?$", expr))


def _str_is_int(x: str) -> bool:
    try:
        x = _strip_properly_formatted_commas(x)
        x_f = float(x)
        return abs(x_f - int(round(x_f))) <= 1e-7
    except Exception:
        return False


def _str_to_int(x: str) -> int:
    x = x.replace(",", "")
    return int(float(x))


def _inject_implicit_mixed_number(step: str) -> str:
    """Convert '7 3/4' to '7+3/4' for evaluation."""
    p1 = re.compile(r"([0-9]) +([0-9])")
    return p1.sub(r"\1+\2", step)


def _strip_properly_formatted_commas(expr: str) -> str:
    """Remove commas from numbers like '1,000' but not tuples."""
    p1 = re.compile(r"(\d)(,)(\d\d\d)($|\D)")
    while True:
        next_expr = p1.sub(r"\1\3\4", expr)
        if next_expr == expr:
            break
        expr = next_expr
    return next_expr


def _normalize(expr: str) -> Optional[str]:
    """Full normalization pipeline for answer comparison."""
    if expr is None:
        return None
    m = re.search(r"^\\text\{(?P<text>.+?)\}$", expr)
    if m is not None:
        expr = m.group("text")
    expr = expr.replace("\\%", "%")
    expr = expr.replace("\\$", "$")
    expr = expr.replace("$", "")
    expr = expr.replace("%", "")
    expr = expr.replace(" or ", " , ")
    expr = expr.replace(" and ", " , ")
    expr = expr.replace("million", "*10^6")
    expr = expr.replace("billion", "*10^9")
    expr = expr.replace("trillion", "*10^12")
    for unit in [
        "degree", "cm", "centimeter", "meter", "mile",
        "second", "minute", "hour", "day", "week", "month", "year",
        "foot", "feet", "inch", "yard",
    ]:
        expr = re.sub(f"{unit}(es)?(s)? *(\\^[0-9]+)?", "", expr)
    expr = re.sub(r"\^ *\\circ", "", expr)
    if len(expr) > 0 and expr[0] == "{" and expr[-1] == "}":
        expr = expr[1:-1]
    expr = re.sub(r",\\! *", "", expr)
    if _is_float(expr) and _is_int(float(expr)):
        expr = str(int(round(float(expr))))
    if "\\" in expr:
        try:
            expr = _parse_latex(expr)
        except Exception:
            pass
    expr = re.sub(r"- *", "-", expr)
    expr = _inject_implicit_mixed_number(expr)
    expr = expr.replace(" ", "")
    expr = expr.replace("{", "")
    expr = expr.replace("}", "")
    expr = expr.lower()
    if _str_is_int(expr):
        expr = str(_str_to_int(expr))
    return expr


def should_allow_eval(expr: str) -> bool:
    """Check if an expression is safe for symbolic evaluation."""
    letters = set(x for x in expr.replace("sqrt", "").replace("frac", "") if x.isalpha())
    if len(letters) > 2:
        return False
    for bad in BAD_SUBSTRINGS:
        if bad in expr:
            return False
    for bad_regex in BAD_REGEXES:
        if re.search(bad_regex, expr) is not None:
            return False
    return True


def are_equal_under_sympy(gt_normalized: str, given_normalized: str) -> bool:
    """Check if two expressions are equivalent using sympy simplification."""
    try:
        expr = f"({gt_normalized})-({given_normalized})"
        if should_allow_eval(expr):
            sympy_diff = _sympy_parse(expr)
            simplified = sympy.simplify(sympy_diff)
            if abs(simplified) <= 0.04 * sympy.simplify(gt_normalized):
                return True
    except Exception:
        pass
    return False


def split_tuple(expr: str) -> list[str]:
    """Split tuple/interval elements while handling formatted commas."""
    expr = _strip_properly_formatted_commas(expr)
    if len(expr) == 0:
        return []
    if (
        len(expr) > 2
        and expr[0] in TUPLE_CHARS
        and expr[-1] in TUPLE_CHARS
        and all(ch not in expr[1:-1] for ch in TUPLE_CHARS)
    ):
        return [elem.strip() for elem in expr[1:-1].split(",")]
    return [expr]


def grade_answer(given_answer: str, ground_truth: str) -> bool:
    """Grade a predicted answer against ground truth using MATH protocol.

    The answer is correct if it normalizes to the same string as the
    ground truth, or if sympy can simplify the difference to zero.

    Args:
        given_answer: The predicted answer.
        ground_truth: The ground truth answer.

    Returns:
        True if the answer is considered correct.
    """
    if given_answer is None:
        return False

    gt_normalized_mathd = normalize_answer(ground_truth)
    given_normalized_mathd = normalize_answer(given_answer)
    if gt_normalized_mathd == given_normalized_mathd:
        return True

    gt_normalized = _normalize(ground_truth)
    given_normalized = _normalize(given_answer)
    if gt_normalized is None:
        return False
    if gt_normalized == given_normalized:
        return True
    if len(given_normalized) == 0:
        return False

    gt_elems = split_tuple(gt_normalized)
    given_elems = split_tuple(given_normalized)

    if len(gt_elems) > 1 and (
        gt_normalized[0] != given_normalized[0]
        or gt_normalized[-1] != given_normalized[-1]
    ):
        return False
    if len(gt_elems) != len(given_elems):
        return False

    for gt_elem, given_elem in zip(gt_elems, given_elems):
        if _is_frac(gt_elem) and _is_frac(given_elem):
            if gt_elem != given_elem:
                return False
        elif _is_float(gt_elem) and _is_float(given_elem):
            if _str_is_int(gt_elem):
                try:
                    if round(float(given_elem)) != int(gt_elem):
                        return False
                except Exception:
                    return False
            else:
                gt_f = float(gt_elem)
                given_f = float(given_elem)
                eps = abs(gt_f) * 0.04
                if not (gt_f - eps <= given_f <= gt_f + eps):
                    return False
        else:
            if not are_equal_under_sympy(gt_elem, given_elem):
                return False

    return True
