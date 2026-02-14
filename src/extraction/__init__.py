"""Answer extraction and normalization from raw LLM outputs."""

from src.extraction.answer_extractor import extract_label, extract_boxed_answer
from src.extraction.normalizer import process_answer, clean_label

__all__ = ["extract_label", "extract_boxed_answer", "process_answer", "clean_label"]
