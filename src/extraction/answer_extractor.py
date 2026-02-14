"""
Extract structured answer labels from raw LLM-generated text.

Handles multiple answer formats commonly found in math reasoning outputs:
- LaTeX \\boxed{} answers
- #### delimited answers (GSM8K format)
- "The answer is" prefixed answers
- Plain numeric answers (last number fallback)
"""

import re
from typing import Optional


_NUMERIC_PATTERN = re.compile(r"\-?\d+\.\d+|\-?\d+")


def last_boxed_only_string(string: str) -> Optional[str]:
    """Find the last \\boxed{} or \\fbox{} expression in a string.

    Args:
        string: Raw text potentially containing LaTeX boxed expressions.

    Returns:
        The matched boxed expression including delimiters, or None.
    """
    idx = string.rfind("\\boxed")
    if idx < 0:
        idx = string.rfind("\\fbox")
        if idx < 0:
            return None

    i = idx
    right_brace_idx = None
    num_left_braces_open = 0
    while i < len(string):
        if string[i] == "{":
            num_left_braces_open += 1
        if string[i] == "}":
            num_left_braces_open -= 1
            if num_left_braces_open == 0:
                right_brace_idx = i
                break
        i += 1

    if right_brace_idx is None:
        return None
    return string[idx : right_brace_idx + 1]


def remove_boxed(s: str) -> Optional[str]:
    """Remove the \\boxed{} wrapper and return the inner content.

    Args:
        s: A string starting with '\\boxed{' and ending with '}'.

    Returns:
        The content inside the box, or None if format doesn't match.
    """
    left = "\\boxed{"
    try:
        assert s[: len(left)] == left
        assert s[-1] == "}"
        return s[len(left) : -1]
    except Exception:
        return None


def extract_boxed_answer(
    pred_str: str, strip_double_curly_brace: bool = False
) -> Optional[str]:
    """Extract the answer from a \\boxed{} expression in the prediction.

    Args:
        pred_str: Raw prediction text.
        strip_double_curly_brace: If True, strip outer curly braces from the answer.

    Returns:
        The extracted answer string, or None if no boxed answer found.
    """
    boxed_str = last_boxed_only_string(pred_str)
    if boxed_str is None:
        boxed_pattern = r"\\boxed{([^}]+)}"
        match = re.search(boxed_pattern, pred_str)
        if match:
            boxed_str = str(match.group(1)).replace("{", "").replace("}", "")
        if boxed_str:
            return boxed_str
    if boxed_str is None:
        return None
    answer = remove_boxed(boxed_str)
    if answer is None:
        return None
    if strip_double_curly_brace:
        match = re.match(r"^\{(.*)\}$", answer)
        if match:
            answer = match.group(1)
    return answer


class Extractor:
    """Multi-strategy answer extractor for LLM reasoning outputs."""

    def extract_matching_bracket(self, target_str: str) -> str:
        """Extract content within balanced curly braces.

        Args:
            target_str: String starting after an opening brace.

        Returns:
            Content up to the matching closing brace.
        """
        if not target_str:
            return target_str
        current_nest_level = 1
        for i, ch in enumerate(target_str):
            if ch == "{":
                current_nest_level += 1
            elif ch == "}":
                current_nest_level -= 1
            if current_nest_level == 0:
                break
        return target_str[:i]

    def clean(self, target_str: str) -> str:
        """Clean extracted answer string by removing artifacts.

        Args:
            target_str: Raw extracted string.

        Returns:
            Cleaned string with trailing punctuation and doubled braces removed.
        """
        opt = target_str.strip().replace("{{", "{").replace("}}", "}")
        if not opt:
            return opt
        if opt[-1] in (".", "\u3002"):
            return opt[:-1]
        return opt

    def extract_answer(self, pred: str, extract_last_num: bool = False) -> Optional[str]:
        """Try multiple extraction strategies in priority order.

        Tries: "The final answer is $...$" > "The answer is" > "# Answer" >
               "####" > \\boxed{} > last number fallback.

        Args:
            pred: Raw prediction text from an LLM.
            extract_last_num: If True, fall back to extracting the last number.

        Returns:
            Extracted answer string, or None if nothing could be extracted.
        """
        if pred.find("The final answer is ") >= 0:
            x = pred[pred.find("The final answer is ") + len("The final answer is "):]
            x = x[1 : x.find("$.")]
            return self.clean(x)
        if pred.find("\n\nQuestion:") >= 0:
            pred = pred.split("\n\nQuestion:")[0]
            if pred.find("The answer is"):
                pred = pred[pred.find("The answer is") + len("The answer is"):]
                return self.clean(pred)
        if pred.find("# Answer") >= 0:
            return self.clean(pred[pred.find("# Answer") + len("# Answer"):])
        if pred.find("The answer is:") >= 0:
            return self.clean(pred[pred.find("The answer is:") + len("The answer is:"):])
        if pred.find("####") >= 0:
            return self.clean(pred[pred.find("####") + 4:])
        left = "\\boxed{"
        if pred.find(left) >= 0:
            pred = pred[pred.find(left) + len(left):]
            return self.clean(self.extract_matching_bracket(pred))

        if extract_last_num:
            nums = []
            opt = ""

            def contain_digit(s: str) -> bool:
                return any(ch.isdigit() for ch in s)

            for ch in pred:
                if ch.isdigit() or ch in " ,.":
                    opt = opt + ch
                else:
                    if contain_digit(opt):
                        nums.append(opt)
                    opt = ""
            if contain_digit(opt):
                return self.clean(opt)
            if nums:
                return self.clean(nums[-1])
        return None


_extractor = Extractor()


def extract_label(data_name: str, text: str, type: str = "") -> Optional[str]:
    """Extract a normalized answer label from raw text using dataset-specific logic.

    The extraction cascade differs based on the dataset:
    - For non-GSM datasets: tries #### split > "The answer is" split > boxed extraction > raw text
    - For GSM8K: tries #### split > "The answer is" split > last number

    Args:
        data_name: Dataset identifier (e.g., 'math', 'gsm8k').
        text: Raw answer text from the LLM.
        type: Optional label type hint (e.g., 'digit').

    Returns:
        Extracted label string, or None if extraction fails.
    """
    if "gsm" not in data_name and type != "digit":
        if "####" in text:
            text = text.split("####")[-1]
        elif "The answer is" in text:
            text = text.split("The answer is")[-1]
            if "####" in text:
                text = text.split("####")[-1]
        if "box" in text:
            return extract_boxed_answer(text)
        else:
            return text
    if "\n####" in text:
        text = text.split("\n####")[-1].replace(",", "")
    elif "The answer is" in text:
        text = text.split("The answer is")[-1].replace(",", "")
    elif "\\text{ pm}" in text or "pm" in text:
        text = re.sub(r"\\boxed\{|\\text\{|\}", "", text).split(":")[0]
        return text.replace(" ", "")
    numbers = _NUMERIC_PATTERN.findall(text)
    if not numbers:
        return None
    if "\n####" in text or "The answer is" in text:
        return numbers[0]
    else:
        return numbers[-1]
