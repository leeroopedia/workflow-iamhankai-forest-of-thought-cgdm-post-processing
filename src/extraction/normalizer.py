"""
Normalize extracted answer labels by cleaning LaTeX artifacts and formatting.

Handles removal of \\text{}, dollar signs, whitespace normalization,
and other common formatting issues in math answer strings.
"""

import re
from typing import Optional

from src.extraction.answer_extractor import extract_label


def process_answer(ans: str) -> Optional[str]:
    """Process a raw answer string into a normalized label.

    Extracts the answer label using math-mode extraction, then strips
    dollar signs and backslashes from LaTeX formatting.

    Args:
        ans: Raw answer string from FoT output.

    Returns:
        Normalized answer label, or the original if empty.
    """
    if not ans:
        return ans
    ans_label = extract_label("math", ans)
    if ans_label and "$" in str(ans_label):
        ans_label = ans_label.replace("$", "").replace("\\", "")
    return ans_label


def clean_label(label: str) -> str:
    """Remove \\text{} wrappers from a label string.

    Args:
        label: Answer label potentially containing \\text{} markup.

    Returns:
        Label with \\text{} wrappers removed (inner content preserved).
    """
    return re.sub(r"\\text\{([^}]*)\}", r"\1", label)


def classify_label(label: str) -> str:
    """Classify the type of an answer label.

    Args:
        label: Normalized answer label string.

    Returns:
        One of: 'digit', 'option', 'yesorno', 'formula'.
    """
    if label.isdigit():
        return "digit"
    elif label.isupper() and label.isalpha():
        return "option"
    elif label.lower() in ("yes", "no"):
        return "yesorno"
    else:
        return "formula"


def adjust_labels(final_ans: str, gt_label: str) -> tuple[str, str]:
    """Adjust final answer and ground truth labels for consistent comparison.

    Strips \\text{} wrappers and whitespace from both labels. If the
    predicted answer is purely numeric but the ground truth is not,
    extracts the first number from the ground truth for comparison.

    Args:
        final_ans: Predicted final answer label.
        gt_label: Ground truth answer label.

    Returns:
        Tuple of (adjusted_final_ans, adjusted_gt_label).
    """
    if final_ans:
        final_ans = re.sub(r"\\text\{([^}]*)\}", r"\1", final_ans).replace(" ", "")
        gt_label = re.sub(r"\\text\{([^}]*)\}", r"\1", gt_label).replace(" ", "")

    if final_ans.isdigit() and not gt_label.isdigit():
        numbers = re.findall(r"\d+", gt_label)
        if numbers:
            gt_label = str(numbers[0])
    return final_ans, gt_label
