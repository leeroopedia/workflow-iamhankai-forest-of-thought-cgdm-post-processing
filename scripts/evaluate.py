#!/usr/bin/env python3
"""
Standalone Accuracy Evaluation

Evaluate final answers against ground truth using multiple equivalence
checking strategies. Can be used to re-evaluate results from either
the majority voting stage or the model judge stage.

Usage:
    python scripts/evaluate.py --predictions output/predictions.jsonl --dataset data/math/test.jsonl
    python scripts/evaluate.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.equivalence import check, is_equiv
from src.evaluation.math_verify import grade_answer
from src.extraction.normalizer import process_answer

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
        "--predictions", "-p",
        required=True,
        help="Path to JSONL file with predictions (fields: query, gt, ex_pred or pred_ans)",
    )
    parser.add_argument(
        "--dataset-name",
        default="math",
        help="Dataset name for type-aware comparison (default: math)",
    )
    parser.add_argument(
        "--method",
        default="check",
        choices=["check", "is_equiv", "grade_answer"],
        help="Equivalence checking method to use (default: check)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose (DEBUG) logging",
    )
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    pred_path = Path(args.predictions)
    if not pred_path.exists():
        logger.error("Predictions file not found: %s", args.predictions)
        sys.exit(1)

    correct = 0
    total = 0

    with open(pred_path, "r") as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line.strip())
            gt = record.get("gt") or record.get("gt_label", "")
            pred = record.get("ex_pred") or record.get("pred_ans", "")

            if not gt or not pred:
                continue

            total += 1

            if args.method == "check":
                is_correct = check(gt, pred, args.dataset_name)
            elif args.method == "is_equiv":
                is_correct = is_equiv(gt, pred)
            else:
                is_correct = grade_answer(pred, gt)

            if is_correct:
                correct += 1
            else:
                logger.debug("WRONG: gt=%s, pred=%s", gt, pred)

    if total == 0:
        logger.warning("No predictions to evaluate.")
        sys.exit(0)

    accuracy = correct / total
    logger.info("=" * 60)
    logger.info("Evaluation Results (%s)", args.method)
    logger.info("=" * 60)
    logger.info("Total:    %d", total)
    logger.info("Correct:  %d", correct)
    logger.info("Accuracy: %.4f (%.2f%%)", accuracy, accuracy * 100)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
