"""Text LLM through llama.cpp (llama-cpp-python, GGUF, 4-bit): a third runtime besides Hugging Face transformers and Ollama.
Runs on the CPU (n_gpu_layers=0), no CUDA needed, no separate server.  Optional grammar-constrained JSON output.
  pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
  pip install huggingface_hub
Same interface as vlnav.text_llm.TextLLM:  .ask(prompt) -> str,  .free()."""
from __future__ import annotations

import gc
import logging
import os
import time

log = logging.getLogger("vlnav.llamacpp")


class LlamaCppLLM:
    def __init__(self, source: str, filename: str = None, n_threads: int = None, n_gpu_layers: int = 0,
                 constrained_json: bool = False, max_new_tokens: int = 400, n_ctx: int = 2048):
        """source: a local .gguf path, or a Hugging Face repo id (then `filename` is the .gguf inside it)."""
        from llama_cpp import Llama
        path = source
        if not os.path.isfile(source):
            if not filename:
                raise ValueError("pass the .gguf file name inside the repo")
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(repo_id=source, filename=filename)
        self.path, self.size_mb = path, round(os.path.getsize(path) / 1e6, 1)
        self.constrained, self.max_new = constrained_json, max_new_tokens
        t0 = time.monotonic()
        self.llm = Llama(model_path=path, n_ctx=n_ctx, n_threads=n_threads or max(1, (os.cpu_count() or 4) // 2),
                         n_gpu_layers=n_gpu_layers, verbose=False)
        log.info("llama.cpp model %s loaded in %.1f s", path, time.monotonic() - t0)

    def ask(self, prompt: str) -> str:
        kw = {"response_format": {"type": "json_object"}} if self.constrained else {}
        r = self.llm.create_chat_completion(messages=[{"role": "user", "content": prompt}], max_tokens=self.max_new,
                                            temperature=0.0, **kw)
        return r["choices"][0]["message"]["content"] or ""

    def free(self) -> None:
        self.llm = None
        gc.collect()
