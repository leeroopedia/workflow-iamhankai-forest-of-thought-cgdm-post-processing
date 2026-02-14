#!/usr/bin/env python3
"""
Model Judge Fallback - Second Pass

Processes problems that couldn't be resolved by majority voting.
Uses a separate LLM (e.g., QwQ-32B-Preview) as an expert judge to
select the best answer from candidates.

Usage:
    python scripts/run_judge.py --model-path /path/to/QwQ-32B-Preview
    python scripts/run_judge.py --model-path /path/to/model --input output/need_model_judge.json
    python scripts/run_judge.py --mock  # Test without GPU
    python scripts/run_judge.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.judge.model_judge import ModelJudge

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model-path",
        default="",
        help="Path to the judge model checkpoint (e.g., QwQ-32B-Preview)",
    )
    parser.add_argument(
        "--model-type",
        default="qwen",
        choices=["qwen", "llama", "deepseek"],
        help="Model architecture type (default: qwen)",
    )
    parser.add_argument(
        "--input",
        default="output/need_model_judge.json",
        help="Path to the JSONL file with cases needing judgment (default: output/need_model_judge.json)",
    )
    parser.add_argument(
        "--output",
        default="output/model_choose_results.json",
        help="Path to write judge results (default: output/model_choose_results.json)",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use mock responses instead of a real model (for testing)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose (DEBUG) logging",
    )
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    input_path = Path(args.input)
    if not input_path.exists():
        logger.error("Input file not found: %s", args.input)
        logger.info("Run scripts/run_pipeline.py first to generate need_model_judge.json")
        sys.exit(1)

    if input_path.stat().st_size == 0:
        logger.info("No cases need model judgment. All resolved by majority voting.")
        sys.exit(0)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    use_mock = args.mock or not args.model_path
    if use_mock and not args.mock:
        logger.warning(
            "No --model-path provided. Using mock mode. "
            "Pass --model-path to use a real model, or --mock to suppress this warning."
        )

    judge = ModelJudge(
        model_path=args.model_path,
        model_type=args.model_type,
        use_mock=use_mock,
    )

    correct_num = judge.judge_cases(args.input, args.output)

    logger.info("=" * 60)
    logger.info("Model Judge Results")
    logger.info("=" * 60)
    logger.info("Correct answers: %d", correct_num)
    logger.info("Results written to: %s", args.output)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
