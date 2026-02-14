"""
Answer equivalence checking with multiple normalization strategies.

Provides both string-level and symbolic-level comparison of math answers.
Handles LaTeX normalization, fraction conversion, expression simplification,
and numeric tolerance comparison.
"""

import re
from typing import Optional

from sympy import symbols, simplify, Rational

from src.extraction.answer_extractor import extract_label, extract_boxed_answer


def parse_latex_vector(latex_str: str) -> tuple:
    """Parse a LaTeX-formatted vector/tuple into Python values.

    Args:
        latex_str: LaTeX string like "\\left(\\frac{1}{2}, 3\\right)".

    Returns:
        Tuple of numeric values.
    """
    clean_str = latex_str.replace("\\left(", "").replace("\\right)", "")
    frac_pattern = r"\\frac\{(\d+)\}\{(\d+)\}"
    clean_str = re.sub(frac_pattern, r"\1/\2", clean_str)
    elements = clean_str.split(",")
    parsed_elements = []
    for el in elements:
        el = el.strip()
        try:
            num = float(el)
        except ValueError:
            num = Rational(el).evalf()
        parsed_elements.append(num)
    return tuple(parsed_elements)


def fix_fracs(string: str) -> str:
    """Fix malformed \\frac expressions like \\frac12 -> \\frac{1}{2}."""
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
                except AssertionError:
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


def fix_a_slash_b(string: str) -> str:
    """Convert simple fractions like '1/2' to '\\frac{1}{2}'."""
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


def remove_right_units(string: str) -> str:
    """Remove unit annotations like '\\text{ cm}' from the right side."""
    if "\\text{ " in string:
        splits = string.split("\\text{ ")
        if len(splits) == 2:
            return splits[0]
    return string


def fix_sqrt(string: str) -> str:
    """Fix malformed \\sqrt expressions like \\sqrt3 -> \\sqrt{3}."""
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


def strip_string(string: str) -> str:
    """Normalize a math string by removing formatting and standardizing notation.

    Applies a cascade of normalization steps: linebreak removal, LaTeX cleanup,
    unit removal, fraction normalization, spacing, etc.

    Args:
        string: Raw math string.

    Returns:
        Normalized string for equivalence comparison.
    """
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
    string = remove_right_units(string)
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
    string = fix_sqrt(string)
    string = string.replace(" ", "")
    string = fix_fracs(string)
    if string == "0.5":
        string = "\\frac{1}{2}"
    string = fix_a_slash_b(string)
    string = string.replace("x \\in", "").strip()
    if string.find("_") >= 0:
        p = string.split("_")
        p[1] = p[1].replace("{", "").replace("}", "")
        string = "_".join(p)
    if string.strip().find(" ") == -1 and string.find("(") == -1:
        string = string.replace(",", "")
    return string


def is_equiv(str1: Optional[str], str2: Optional[str], verbose: bool = False) -> bool:
    """Check if two math answer strings are equivalent after normalization.

    Args:
        str1: First answer string.
        str2: Second answer string.
        verbose: If True, print debug info.

    Returns:
        True if the strings normalize to the same form.
    """
    if str1 is None and str2 is None:
        return False
    if str1 is None or str2 is None:
        return False
    try:
        ss1 = strip_string(str1)
        ss2 = strip_string(str2)
        return ss1 == ss2
    except Exception:
        return str1 == str2


def check(gt: str, ans: str, data_name: str) -> bool:
    """Check if a predicted answer matches the ground truth.

    Uses multiple comparison strategies in order of specificity:
    1. Direct string match
    2. LaTeX vector/tuple comparison
    3. Symbolic simplification (for expressions with variables)
    4. Numeric float comparison
    5. Label extraction + type-aware comparison

    Args:
        gt: Ground truth answer string.
        ans: Predicted answer string.
        data_name: Dataset name (e.g., 'math', 'gsm8k').

    Returns:
        True if the answers are considered equivalent.
    """
    if data_name == "math":
        if str(gt) == str(ans):
            return True
        try:
            gt_tuple = parse_latex_vector(gt)
            pred_tuple = eval(ans)  # noqa: S307
            if gt_tuple == pred_tuple:
                return True
        except Exception:
            pass
        try:
            if "x" in gt and "x" in ans:
                x = symbols("x")
                gt_expr = gt.replace("x", "*x").replace(" ", "")
                ans_expr = ans.replace("x", "*x").replace(" ", "")
                if simplify(gt_expr) == simplify(ans_expr):
                    return True
            elif simplify(gt) == simplify(ans):
                return True
        except Exception:
            pass
        try:
            if float(gt) == float(ans):
                return True
        except Exception:
            pass

    gt_label = extract_label(data_name, gt)
    if gt_label is None:
        return False

    if gt_label.isdigit():
        label_type = "digit"
    elif gt_label.isupper() and gt_label.isalpha():
        label_type = "option"
    elif gt_label.lower() in ("yes", "no"):
        gt_label = gt_label.lower()
        label_type = "yesorno"
    else:
        label_type = "formula"

    ans_label = extract_label(data_name, ans)
    if ans_label:
        if label_type == "option":
            ans_label = ans_label.strip()[0]
        elif label_type == "yesorno":
            ans_label = ans_label.lower()
        elif label_type == "formula":
            ans_label = ans_label.replace("$", "")

    if "gsm" not in data_name and label_type != "digit":
        return is_equiv(gt_label, ans_label)

    if gt_label is None or ans_label is None:
        return False
    try:
        if ans_label == gt_label or abs(float(ans_label) - float(gt_label)) < 1e-5:
            return True
        return False
    except Exception:
        return False
