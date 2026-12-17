"""Separate text-only LLM for instruction parsing (runs BEFORE the VLM and the simulator are started, then frees its memory).
Any chat model from the Hugging Face hub works, e.g. Qwen/Qwen2.5-1.5B-Instruct (recommended), Qwen/Qwen3-1.7B,
meta-llama/Llama-3.2-3B-Instruct, microsoft/Phi-3.5-mini-instruct, HuggingFaceTB/SmolLM2-1.7B-Instruct.
device: "cpu" (float32, never touches the GPU), "cuda" (float16) or "auto" (cuda when available)."""
from __future__ import annotations

import gc
import logging
import time

log = logging.getLogger("vlnav.textllm")


class TextLLM:
    def __init__(self, model_id: str, device: str = "cpu", max_new_tokens: int = 400):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.model_id, self.max_new = torch, model_id, max_new_tokens
        cuda = device == "cuda" or (device == "auto" and torch.cuda.is_available())
        self.device = "cuda" if cuda else "cpu"
        t0 = time.monotonic()
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16 if cuda else torch.float32).to(self.device).eval()
        log.info("text model %s loaded on %s in %.1f s", model_id, self.device, time.monotonic() - t0)

    def ask(self, prompt: str) -> str:
        msgs = [{"role": "user", "content": prompt}]
        try:                                              # Qwen3: switch the 'thinking' mode off (ignored by other templates)
            text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self.tok(text, return_tensors="pt").to(self.device)
        t0 = time.monotonic()
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new, do_sample=False)
        res = self.tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        log.info("text model answered in %.1f s", time.monotonic() - t0)
        return res

    def free(self) -> None:
        self.model = None
        gc.collect()
        if self.device == "cuda":
            self.torch.cuda.empty_cache()
