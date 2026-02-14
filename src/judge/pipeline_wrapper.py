"""
Thin wrapper around HuggingFace Transformers for the judge model.

Loads a causal language model and provides a simple chat-completion
interface used by the ModelJudge.
"""

import logging
import os
import time
from typing import Optional

logger = logging.getLogger(__name__)

SYSTEM_PROMPTS = {
    "qwen": {
        "role": "system",
        "content": "Please reason step by step, and put your final answer within \\boxed{}.",
    },
}


class PipelineWrapper:
    """Wrapper for loading and querying a HuggingFace causal LM.

    Args:
        model_path: Path to the model checkpoint.
        model_type: Architecture type ('qwen', 'llama', etc.).
    """

    def __init__(self, model_path: str, model_type: str = "qwen"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_path = model_path
        self.model_name = os.path.basename(model_path).lower()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # Auto-detect model type from name
        if "qwen" in self.model_name:
            self.model_type = "qwen"
        elif "llama" in self.model_name:
            self.model_type = "llama"
        elif "deepseek" in self.model_name:
            self.model_type = "deepseek"
        else:
            self.model_type = model_type

        logger.info("Loading model from %s (type=%s)...", model_path, self.model_type)

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
            device_map="auto",
        ).eval()

        logger.info("Model loaded successfully.")

    def get_respond(self, messages: list[dict], max_length: int = 4096) -> str:
        """Generate a response for the given chat messages.

        Args:
            messages: List of chat message dicts with 'role' and 'content'.
            max_length: Maximum number of new tokens to generate.

        Returns:
            Generated response text.
        """
        import torch

        system_prompt = SYSTEM_PROMPTS.get(self.model_type)
        if system_prompt:
            messages = [system_prompt] + messages

        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer([text], return_tensors="pt").to(self.device)

        start_time = time.time()
        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_length,
                do_sample=True,
                top_p=0.8,
                temperature=0.7,
            )
        elapsed = time.time() - start_time
        num_tokens = generated_ids.shape[-1] - inputs["input_ids"].shape[-1]
        logger.debug(
            "Generated %d tokens in %.2fs (%.1f tok/s)",
            num_tokens, elapsed, num_tokens / elapsed if elapsed > 0 else 0,
        )

        outputs = generated_ids[:, inputs["input_ids"].shape[1]:]
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return response
