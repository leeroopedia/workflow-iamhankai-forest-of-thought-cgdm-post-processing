#!/usr/bin/env python3
"""
CGDM Post-Processing Pipeline - Main Entry Point

Runs the full two-stage post-processing pipeline on Forest-of-Thought results:
1. Load FoT result files
2. Extract and normalize answers from all trees
3. Majority voting (first pass)
4. Flag ties for model judge fallback
5. Evaluate accuracy against ground truth

Usage:
    python scripts/run_pipeline.py --input results.json --dataset data/math/test.jsonl
    python scripts/run_pipeline.py --input results.json --dataset data/math/test.jsonl --output-dir output/
    python scripts/run_pipeline.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.extraction.answer_extractor import extract_label
from src.extraction.normalizer import process_answer, clean_label, adjust_labels
from src.voting.majority import determine_best_answer
from src.evaluation.equivalence import check
from src.utils.io import load_fot_results, load_ground_truth, write_json

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Placeholder answers to filter
PLACEHOLDER_ANSWERS = {
    "I Don't Know",
    "I can't understand this question.",
    "I can't help with this question.",
    "I don't know how to solve this question.",
    "I don't know the answer to this question.",
    "I don't know the answer to this question, sorry.",
}


def process_single_label(
    label: list[dict], need_judge_file
) -> tuple[str, str] | None:
    """Process a single problem's tree results through extraction and voting.

    Args:
        label: List of per-tree result dicts for one problem.
        need_judge_file: Open file handle to write judge-needed cases.

    Returns:
        Tuple of (final_answer, gt_label) or None if judge is needed.
    """
    raw_answers_list = []
    to_explore_reward = {}
    query = ""
    ground_truth = ""
    gt_label = ""

    for label_per_tree in label:
        query = label_per_tree["query"]
        ground_truth = label_per_tree["ground_truth"]
        raw_answers_list += label_per_tree["answers_list"]
        to_explore_reward.update(label_per_tree["to_explore_reward"])
        gt_label = process_answer(ground_truth)

    # Extract and normalize all answers
    answers_list = [extract_label("math", ans) for ans in raw_answers_list]
    tree_ans = [process_answer(ans) for ans in answers_list if ans]

    # Majority voting
    best_ans = determine_best_answer(tree_ans, to_explore_reward)

    if best_ans in PLACEHOLDER_ANSWERS:
        best_ans = None

    if best_ans is None:
        # Flag for model judge
        need_model_judge = {
            "query": query,
            "gt_label": gt_label,
            "pred_ans": tree_ans,
            "raw_label": label[-1] if label else {},
        }
        json.dump(need_model_judge, need_judge_file, ensure_ascii=False)
        need_judge_file.write("\n")
        return None

    gt_label = clean_label(gt_label)
    final_ans = clean_label(best_ans)
    final_ans, gt_label = adjust_labels(final_ans, gt_label)
    return final_ans, gt_label


def run_pipeline(
    input_file: str,
    dataset_path: str,
    output_dir: str,
    max_samples: int,
) -> dict:
    """Run the full CGDM post-processing pipeline.

    Args:
        input_file: Path to FoT result JSON file.
        dataset_path: Path to ground truth JSONL dataset.
        output_dir: Directory for output files.
        max_samples: Maximum ground truth samples to load (0=all).

    Returns:
        Summary dict with accuracy statistics.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Step 1: Load data
    labels = load_fot_results(input_file)
    gt_answers = load_ground_truth(dataset_path, max_samples=max_samples)

    correct_num = 0
    total_processed = 0
    judge_needed = 0
    badcase_list = []

    need_judge_path = output_path / "need_model_judge.json"
    badcase_path = output_path / "badcase_list.json"

    # Steps 2-3: Process each problem
    with open(need_judge_path, "w") as fw:
        for idx, label in enumerate(labels):
            is_equal = False
            result = process_single_label(label, fw)

            if result is None:
                judge_needed += 1
                continue

            final_ans, gt_label = result
            total_processed += 1

            # Use ground truth from dataset file for authoritative comparison
            if idx < len(gt_answers):
                gt_from_dataset = gt_answers[idx]
                if "\\mbox" in gt_from_dataset:
                    gt_label = gt_from_dataset.split("\\mbox")[0]
                else:
                    gt_label = process_answer(gt_from_dataset)

            logger.debug("final_ans=%s, gt_label=%s", final_ans, gt_label)

            try:
                final_ans, gt_label = adjust_labels(final_ans, gt_label)
                is_equal = check(gt_label, final_ans, "math")
            except Exception:
                is_equal = check(gt_label, final_ans, "math")

            if is_equal:
                correct_num += 1
            else:
                badcase_list.append({
                    "query": label[0]["query"],
                    "gt_label": gt_label,
                    "pred_ans": final_ans,
                })

    # Step 5: Report results
    write_json(badcase_list, str(badcase_path))

    summary = {
        "total_problems": len(labels),
        "majority_resolved": total_processed,
        "judge_needed": judge_needed,
        "correct": correct_num,
        "accuracy": correct_num / total_processed if total_processed > 0 else 0.0,
        "badcase_count": len(badcase_list),
    }

    logger.info("=" * 60)
    logger.info("CGDM Post-Processing Results")
    logger.info("=" * 60)
    logger.info("Total problems:     %d", summary["total_problems"])
    logger.info("Majority resolved:  %d", summary["majority_resolved"])
    logger.info("Judge needed:       %d", summary["judge_needed"])
    logger.info("Correct:            %d", summary["correct"])
    logger.info("Accuracy:           %.4f", summary["accuracy"])
    logger.info("Bad cases:          %d", summary["badcase_count"])
    logger.info("=" * 60)
    logger.info("Outputs written to: %s", output_dir)
    logger.info("  - need_model_judge.json: cases requiring LLM judge")
    logger.info("  - badcase_list.json: incorrect predictions for analysis")

    summary_path = output_path / "summary.json"
    write_json(summary, str(summary_path))

    return summary


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input", "-i",
        required=True,
        help="Path to FoT result JSON file (output of Forest-of-Thought inference)",
    )
    parser.add_argument(
        "--dataset", "-d",
        required=True,
        help="Path to ground truth JSONL dataset file (e.g., math/test.jsonl)",
    )
    parser.add_argument(
        "--output-dir", "-o",
        default="output",
        help="Directory for output files (default: output/)",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="Maximum ground truth samples to load, 0 for all (default: 0)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose (DEBUG) logging",
    )
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    run_pipeline(
        input_file=args.input,
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        max_samples=args.max_samples,
    )


if __name__ == "__main__":
    main()
