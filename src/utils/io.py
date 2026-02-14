"""
I/O utilities for loading FoT result files and writing outputs.
"""

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def load_fot_results(input_file: str) -> list[list[dict]]:
    """Load Forest-of-Thought result JSON file.

    The result file contains a nested list where each element is a list of
    per-tree result dicts with keys: query, ground_truth, answers_list,
    to_explore_reward.

    Args:
        input_file: Path to the FoT output JSON file.

    Returns:
        Nested list of per-problem, per-tree result dictionaries.

    Raises:
        FileNotFoundError: If the input file doesn't exist.
        json.JSONDecodeError: If the file is not valid JSON.
    """
    path = Path(input_file)
    if not path.exists():
        raise FileNotFoundError(f"FoT result file not found: {input_file}")

    logger.info("Loading FoT results from %s", input_file)
    with open(path, "r") as f:
        data = json.load(f)

    logger.info("Loaded %d problem results", len(data))
    return data


def load_ground_truth(dataset_path: str, max_samples: int = 0) -> list[str]:
    """Load ground truth answers from a JSONL dataset file.

    Args:
        dataset_path: Path to the JSONL dataset file.
        max_samples: Maximum number of samples to load (0 = all).

    Returns:
        List of ground truth answer strings.
    """
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

    gt_answers = []
    with open(path, "r") as f:
        for i, line in enumerate(f):
            if max_samples > 0 and i >= max_samples:
                break
            record = json.loads(line)
            gt_answers.append(record["answer"])

    logger.info("Loaded %d ground truth answers from %s", len(gt_answers), dataset_path)
    return gt_answers


def write_jsonl(data: list[dict], output_path: str) -> None:
    """Write a list of dicts as a JSONL file.

    Args:
        data: List of dictionaries to write.
        output_path: Output file path.
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for record in data:
            json.dump(record, f, ensure_ascii=False)
            f.write("\n")
    logger.info("Wrote %d records to %s", len(data), output_path)


def write_json(data: Any, output_path: str) -> None:
    """Write data as a formatted JSON file.

    Args:
        data: Data to serialize.
        output_path: Output file path.
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    logger.info("Wrote JSON to %s", output_path)
