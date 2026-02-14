"""
Majority voting logic for answer aggregation.

Implements frequency-based voting across extracted answer labels from
all trees in the Forest-of-Thought output. When a clear majority exists,
that answer is selected. Ties trigger fallback to the model judge.
"""

from collections import Counter
from typing import Optional


# Placeholder answers that should be filtered out before voting
PLACEHOLDER_ANSWERS = frozenset([
    "I Don't Know",
    "I can't understand this question.",
    "I can't help with this question.",
    "I don't know how to solve this question.",
    "I don't know the answer to this question.",
    "I don't know the answer to this question, sorry.",
])


def most_frequent_elements(lst: list[str]) -> list[str]:
    """Find the element(s) with the highest frequency in a list.

    Filters out None values before counting. If multiple elements
    share the maximum count, all are returned (indicating a tie).

    Args:
        lst: List of answer label strings.

    Returns:
        List of the most frequent element(s). Empty list if input is empty.
    """
    if not lst:
        return []
    lst = [x for x in lst if x is not None]
    if not lst:
        return []
    counter = Counter(lst)
    max_count = max(counter.values())
    return [item for item, count in counter.items() if count == max_count]


def highest_score_elements(scores: list[list[float]]) -> list[int]:
    """Find indices of sublists containing the highest individual score.

    Args:
        scores: Nested list of scores, one sublist per tree.

    Returns:
        List of sublist indices that contain the global maximum score.
    """
    flattened_with_index = [
        (score, idx)
        for idx, sublist in enumerate(scores)
        for score in sublist
    ]
    if not flattened_with_index:
        return []
    max_score, _ = max(flattened_with_index, key=lambda x: x[0])
    return [idx for score, idx in flattened_with_index if score == max_score]


def determine_best_answer(
    tree_ans: list[str], to_explore_reward: Optional[dict] = None
) -> Optional[str]:
    """Select the best answer via majority voting.

    If a single answer has the highest frequency, it is returned.
    If there is a tie (multiple answers share the max count), returns None
    to signal that the model judge fallback should be used.

    Placeholder answers (e.g., "I Don't Know") are filtered out after voting.

    Args:
        tree_ans: List of extracted answer labels from all trees.
        to_explore_reward: MCTS reward scores (reserved for future use).

    Returns:
        The majority answer string, or None if voting is inconclusive.
    """
    most_common = most_frequent_elements(tree_ans)
    if len(most_common) == 1:
        answer = most_common[0]
    else:
        return None

    if answer in PLACEHOLDER_ANSWERS:
        return None
    return answer
