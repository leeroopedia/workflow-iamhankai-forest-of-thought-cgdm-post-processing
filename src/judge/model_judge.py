"""
LLM-as-judge for resolving ambiguous answer selections.

When majority voting produces a tie or no valid answer, a separate
(potentially stronger) LLM acts as an expert judge to select the best
answer from the candidates, or generate a fresh answer if needed.
"""

import json
import logging
from typing import Optional

from src.extraction.answer_extractor import extract_label
from src.evaluation.equivalence import is_equiv

logger = logging.getLogger(__name__)


class ModelJudge:
    """Expert judge that uses an LLM to select the best answer from candidates.

    The judge receives the original question and all candidate answers,
    then selects the most correct one. If the LLM is unavailable, a
    mock mode is provided for testing the pipeline without GPU resources.

    Args:
        model_path: Path to the HuggingFace model checkpoint.
        model_type: Model architecture type (e.g., 'qwen', 'llama').
        use_mock: If True, use mock responses instead of a real model.
    """

    def __init__(
        self,
        model_path: str = "",
        model_type: str = "qwen",
        use_mock: bool = False,
    ):
        self.model_path = model_path
        self.model_type = model_type
        self.use_mock = use_mock
        self._pipeline = None

        if not use_mock and model_path:
            self._load_model()

    def _load_model(self) -> None:
        """Load the judge model pipeline."""
        try:
            from src.judge.pipeline_wrapper import PipelineWrapper
            self._pipeline = PipelineWrapper(self.model_path, self.model_type)
            logger.info("Judge model loaded from %s", self.model_path)
        except Exception as e:
            logger.warning(
                "Failed to load judge model: %s. Falling back to mock mode.", e
            )
            self.use_mock = True

    def _generate(
        self, prompt: str, history: Optional[list[str]] = None, truncate: bool = True
    ) -> tuple[str, list[str]]:
        """Generate a response from the judge model.

        Args:
            prompt: The prompt to send to the model.
            history: Optional conversation history.
            truncate: If True, only keep the last 2 history entries.

        Returns:
            Tuple of (response_text, updated_history).
        """
        if history is None:
            history = []

        if self.use_mock:
            return self._mock_generate(prompt, history)

        history_ = [
            {"role": "user" if i % 2 == 0 else "assistant", "content": h}
            for i, h in enumerate(history)
        ]
        messages = (history_[-2:] if truncate else history_) + [
            {"role": "user", "content": prompt}
        ]
        content = self._pipeline.get_respond(messages, max_length=4096)
        return content, history + [prompt, content]

    def _mock_generate(self, prompt: str, history: list[str]) -> tuple[str, list[str]]:
        """Generate a mock response for testing without a GPU model.

        Returns the first candidate answer from the prompt, or a placeholder.
        """
        response = "The best answer is Answer 0"
        return response, history + [prompt, response]

    def get_best_answer(self, question: str, all_answer_str: str) -> tuple[str, list]:
        """Ask the judge to select the best answer from candidates.

        Args:
            question: The original math problem.
            all_answer_str: Formatted string of candidate answers.

        Returns:
            Tuple of (response_text, conversation_history).
        """
        query = (
            f"You are a highly specialized mathematics expert. "
            f"Question: {question}\nAnswers:{all_answer_str}\n"
            f"The best answer is [answer]\n"
        )
        return self._generate(query)

    def get_new_answer(self, question: str) -> tuple[str, list]:
        """Generate a fresh answer when the judge cannot select from candidates.

        Args:
            question: The original math problem.

        Returns:
            Tuple of (response_text, conversation_history).
        """
        return self._generate(question)

    def judge_cases(
        self, input_file: str, output_file: str
    ) -> int:
        """Process all cases requiring model judgment.

        Reads problems flagged for judge intervention, invokes the model
        for each, and writes results to the output file.

        Args:
            input_file: Path to the JSONL file with cases needing judgment.
            output_file: Path to write the judge results.

        Returns:
            Number of correctly judged cases.
        """
        correct_num = 0
        with open(input_file, "r") as f_in, open(output_file, "w") as f_out:
            for line in f_in:
                line = line.replace(": null", ": 'null'")
                line = line.replace(": false", ": 'false'")
                line = line.replace(": true", ": 'true'")
                try:
                    label = json.loads(line.strip())
                except json.JSONDecodeError:
                    # Fall back to eval for non-standard JSON
                    label = eval(line.strip())  # noqa: S307

                question = label["query"]
                gt_label = label["gt_label"]
                answers_list = label["pred_ans"]

                if answers_list:
                    formatted = "\n".join(
                        f"Answer {idx}: {ans}"
                        for idx, ans in enumerate(answers_list)
                    )
                    expert_ans, _ = self.get_best_answer(question, formatted)
                else:
                    expert_ans, _ = self.get_new_answer(question)

                best_ans = extract_label("math", expert_ans)
                is_equal = is_equiv(gt_label, best_ans)

                logger.info(
                    "gt_label=%s, best_ans=%s, is_equal=%s",
                    gt_label, best_ans, is_equal,
                )

                result = {
                    "query": question,
                    "gt": gt_label,
                    "model_choice": expert_ans,
                    "ex_pred": best_ans,
                    "is_correct": str(is_equal),
                }
                json.dump(result, f_out, ensure_ascii=False)
                f_out.write("\n")
                correct_num += is_equal

        logger.info("Judge correct_num=%d", correct_num)
        return correct_num
