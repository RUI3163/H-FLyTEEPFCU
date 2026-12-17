"""VLM worker: a priority-queued client in the flight process + the model in a SEPARATE OS process.

Priority: ARRIVAL (1) > GROUNDING (2) > CAPTION (3). One request is in flight at a time (4 GB VRAM). Every request
carries node_id, plan_id and a creation time; a result is dropped if it is older than its TTL or if a newer request
with the same key was submitted (superseded). Nothing here blocks the caller: submit() returns an id at once and
result() is a non-blocking lookup; `VLMVerifier` is the asyncio adapter the mission manager awaits (the control loop
never does).

Modes (VLMCfg.mode):
  "rule"   no model. Arrival answers YES with backend name "rule": the VISUAL arrival check is NOT performed, so a
           run in this mode must be reported as "arrival = localiser + odometry only".
  "qwen"   Qwen3-VL-2B-Instruct, 4-bit (bitsandbytes NF4) in a spawned subprocess. If the subprocess fails to load,
           crashes or times out, the client switches to the rule backend and records why (never blocks flight).
  "test"   deterministic fake model for tests (sleep / answer / crash are read from the request payload)."""
from __future__ import annotations

import asyncio
import heapq
import itertools
import logging
import multiprocessing as mp
import queue
import re
import threading
import time
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Dict, List, Optional

import numpy as np

log = logging.getLogger("vlnav.vlm")

ARRIVAL_PROMPT = "Is the drone above or at a road intersection? Answer YES or NO."
GROUND_PROMPT = "Is this view above or at a road intersection, where two or more roads meet? Answer YES or NO."
CAPTION_PROMPT = "Describe this aerial view of a residential road in one short sentence."


class VLMKind(IntEnum):
    ARRIVAL = 1
    GROUNDING = 2
    CAPTION = 3
    TEXT = 4                           # text-only generation (instruction decomposition); no image


@dataclass
class VLMRequest:
    req_id: int
    kind: VLMKind
    payload: dict                      # rgb (HxWx3 BGR uint8) + node_id/plan_id/... (+ test-backend controls)
    created: float                     # time.monotonic() at submit
    ttl_s: float
    key: str


@dataclass
class VLMResult:
    req_id: int
    kind: VLMKind
    answer: Any                        # "YES"/"NO" for arrival+grounding, str for caption, None on failure
    latency_s: float
    backend: str
    node_id: Optional[int] = None
    plan_id: Optional[int] = None
    error: Optional[str] = None
    raw: Optional[str] = None          # raw model text (Qwen) - for debugging yes/no parsing


@dataclass
class VLMCfg:
    mode: str = "rule"                 # rule | qwen | test
    model_id: str = "Qwen/Qwen3-VL-2B-Instruct"
    device: str = "auto"               # "auto" | "cuda" | "cpu"  (cpu = no 4-bit; slow, fp32/bf16)
    load_4bit: bool = True
    max_side_px: int = 448             # longest image side sent to the model (VRAM / latency)
    load_timeout_s: float = 180.0      # first request waits at most this long for the model to load
    request_timeout_s: float = 30.0    # per-request round trip before the subprocess is declared dead
    first_request_timeout_s: float = 120.0   # the FIRST request after loading includes CUDA warm-up: allow longer
    ttl_s: Dict[int, float] = field(default_factory=lambda: {1: 12.0, 2: 60.0, 3: 120.0, 4: 180.0})


def parse_yes_no(text: str) -> str:
    """First alphabetic word decides ("**Yes**", '"Yes."', "yes, there is" -> YES; "Maybe yes" -> NO)."""
    m = re.match(r"[^A-Za-z]*([A-Za-z]+)", text or "")
    return "YES" if m and m.group(1).upper() == "YES" else "NO"


# ------------------------------------------------------------------------------------------------ backends
class RuleBackend:
    name = "rule"

    def run(self, req: VLMRequest) -> Any:
        if req.kind is VLMKind.CAPTION:
            return "(rule backend: no caption)"
        if req.kind is VLMKind.TEXT:
            return ""                                   # no model: the caller falls back to its rule parser
        return "YES"                                    # no visual check is performed in this mode


class TestBackend:
    """Fake model: payload may carry sleep (s), answer, crash (bool)."""
    name = "test"
    __test__ = False                                    # not a pytest class

    def run(self, req: VLMRequest) -> Any:
        p = req.payload
        if p.get("crash"):
            raise SystemExit(3)
        time.sleep(float(p.get("sleep", 0.0)))
        self.last_raw = "raw:" + str(p.get("answer", "YES"))
        return p.get("answer", "YES")


class QwenBackend:
    last_raw: Optional[str] = None

    """Qwen3-VL-2B-Instruct via transformers (API checked against the transformers Qwen3-VL docs: Qwen3VLForConditionalGeneration,
    AutoProcessor, apply_chat_template(..., return_dict=True), generate, trim the prompt tokens, batch_decode).
    4-bit = bitsandbytes NF4 (the reference repo already uses bitsandbytes on this laptop). NOT RUN here: needs your GPU."""
    name = "qwen"

    def __init__(self, cfg: VLMCfg):
        import torch
        from transformers import AutoProcessor, BitsAndBytesConfig
        self.cfg, self.torch = cfg, torch
        cuda = cfg.device == "cuda" or (cfg.device == "auto" and torch.cuda.is_available())
        kw: Dict[str, Any] = {"attn_implementation": "sdpa"}
        if cuda and cfg.load_4bit:
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
            kw["device_map"] = {"": 0}
        elif cuda:
            kw["torch_dtype"] = torch.float16
            kw["device_map"] = {"": 0}
        else:
            kw["torch_dtype"] = torch.float32
        if "qwen3-vl" in cfg.model_id.lower():
            from transformers import Qwen3VLForConditionalGeneration as ModelCls
        else:                                           # e.g. SmolVLM-256M/500M: generic image-text model, same chat-template API
            from transformers import AutoModelForImageTextToText as ModelCls
        self.model = ModelCls.from_pretrained(cfg.model_id, **kw).eval()
        self.proc = AutoProcessor.from_pretrained(cfg.model_id)
        self.name = ("qwen" if "qwen" in cfg.model_id.lower() else cfg.model_id.split("/")[-1].lower()) + ("-4bit" if (cuda and cfg.load_4bit) else "-cpu" if not cuda else "-fp16")

    def _pil(self, bgr: np.ndarray):
        import cv2
        from PIL import Image
        h, w = bgr.shape[:2]
        s = self.cfg.max_side_px / max(h, w)
        if s < 1.0:
            bgr = cv2.resize(bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    def _ask_text(self, prompt: str, max_new: int) -> str:
        """Text-only generation (greedy). No n-gram blocking: JSON legitimately repeats its keys."""
        msgs = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        inputs = self.proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                               return_dict=True, return_tensors="pt")
        inputs.pop("token_type_ids", None)
        inputs = inputs.to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
        trimmed = [o[len(i):] for i, o in zip(inputs["input_ids"], out)]
        return self.proc.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]

    def _ask(self, bgr: np.ndarray, prompt: str, max_new: int) -> str:
        msgs = [{"role": "user", "content": [{"type": "image", "image": self._pil(bgr)},
                                             {"type": "text", "text": prompt}]}]
        inputs = self.proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                               return_dict=True, return_tensors="pt")
        inputs.pop("token_type_ids", None)
        inputs = inputs.to(self.model.device)
        with self.torch.no_grad():
            extra = {"no_repeat_ngram_size": 4} if max_new > 8 else {}      # free-text answers only: stops 'black, black, black, ...' loops
            out = self.model.generate(**inputs, max_new_tokens=max_new, do_sample=False, **extra)
        trimmed = [o[len(i):] for i, o in zip(inputs["input_ids"], out)]
        return self.proc.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]

    def run(self, req: VLMRequest) -> Any:
        if req.kind is VLMKind.TEXT:
            self.last_raw = self._ask_text(req.payload["prompt"], int(req.payload.get("max_new", 400)))
            return self.last_raw
        rgb = req.payload["rgb"]
        if req.kind is VLMKind.CAPTION:
            self.last_raw = self._ask(rgb, req.payload.get("prompt", CAPTION_PROMPT), 60).strip()
            return self.last_raw
        default = ARRIVAL_PROMPT if req.kind is VLMKind.ARRIVAL else GROUND_PROMPT
        self.last_raw = self._ask(rgb, req.payload.get("prompt", default), 8)
        return parse_yes_no(self.last_raw)


def _make_backend(cfg: VLMCfg):
    if cfg.mode == "test_fatal":
        raise RuntimeError("simulated model load failure")
    if cfg.mode == "qwen":
        return QwenBackend(cfg)
    if cfg.mode == "test":
        return TestBackend()
    return RuleBackend()


def worker_main(req_q, res_q, cfg: VLMCfg) -> None:
    """Subprocess entry point (spawned: clean, CUDA-safe GPU context)."""
    try:
        backend = _make_backend(cfg)
    except BaseException as e:                          # noqa: BLE001 - report ANY load failure to the parent
        res_q.put(("fatal", repr(e)))
        return
    res_q.put(("ready", backend.name))
    while True:
        req = req_q.get()
        if req is None:
            return
        t0 = time.monotonic()
        try:
            ans = backend.run(req)
            res_q.put(("ok", VLMResult(req.req_id, req.kind, ans, time.monotonic() - t0, backend.name,
                                       req.payload.get("node_id"), req.payload.get("plan_id"),
                                       raw=getattr(backend, "last_raw", None))))
        except Exception as e:                          # noqa: BLE001
            res_q.put(("err", req.req_id, repr(e)))


# ------------------------------------------------------------------------------------------------ client
class VLMClient:
    """Non-blocking façade. Thread-safe. `clock` is injectable for tests."""

    def __init__(self, cfg: VLMCfg, clock=time.monotonic):
        self.cfg, self._clock = cfg, clock
        self._heap: List[tuple] = []
        self._seq = itertools.count(1)
        self._cv = threading.Condition()
        self._latest: Dict[str, int] = {}
        self._reqs: Dict[int, VLMRequest] = {}
        self._results: Dict[int, VLMResult] = {}
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._proc = None
        self._req_q = self._res_q = None
        self.backend_name = "rule"
        self.degraded_reason: Optional[str] = None
        self.latencies: List[float] = []
        self.n_dropped_stale = 0
        self._rule = RuleBackend()
        self._ready = False
        self.completed_order: List[int] = []
        self._served_first = False

    # ---- lifecycle ----
    def start(self) -> None:
        if self.cfg.mode in ("qwen", "test", "test_fatal"):
            ctx = mp.get_context("spawn")
            self._req_q, self._res_q = ctx.Queue(maxsize=2), ctx.Queue()
            self._proc = ctx.Process(target=worker_main, args=(self._req_q, self._res_q, self.cfg), daemon=True)
            self._proc.start()
        self._thread = threading.Thread(target=self._dispatch, name="vlm-dispatch", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        with self._cv:
            self._cv.notify_all()
        if self._req_q is not None:
            try:
                self._req_q.put_nowait(None)
            except Exception:                           # noqa: BLE001
                pass
        if self._proc is not None:
            self._proc.join(timeout=3)
            if self._proc.is_alive():
                self._proc.terminate()
        if self._thread is not None:
            self._thread.join(timeout=3)

    # ---- API (never blocks) ----
    def submit(self, kind: VLMKind, payload: dict, key: Optional[str] = None, ttl_s: Optional[float] = None) -> int:
        rid = next(self._seq)
        key = key or kind.name
        req = VLMRequest(rid, kind, payload, self._clock(), ttl_s or self.cfg.ttl_s[int(kind)], key)
        with self._cv:
            self._latest[key] = rid                     # supersedes older same-key requests
            self._reqs[rid] = req
            heapq.heappush(self._heap, (int(kind), rid, req))
            self._cv.notify()
        return rid

    def result(self, rid: int) -> Optional[VLMResult]:
        """Non-blocking. None = not finished yet (or dropped as stale: check is_stale)."""
        with self._cv:
            return self._results.get(rid)

    def is_stale(self, rid: int) -> bool:
        with self._cv:
            req = self._reqs.get(rid)
            if req is None:
                return True
            return (self._clock() - req.created > req.ttl_s) or self._latest.get(req.key) != rid

    def cancel(self, rid: int) -> None:
        """Discard the answer to `rid` (and skip it if it has not been dispatched yet)."""
        with self._cv:
            req = self._reqs.get(rid)
            if req is not None and self._latest.get(req.key) == rid:
                self._latest[req.key] = -rid

    def latency_stats(self) -> Dict[str, float]:
        with self._cv:
            a = np.array(self.latencies, float)
        if not len(a):
            return {"n": 0}
        return {"n": int(len(a)), "p50_s": float(np.percentile(a, 50)), "p95_s": float(np.percentile(a, 95)),
                "max_s": float(a.max())}

    def pending(self) -> int:
        with self._cv:
            return len(self._heap)

    def pending_kinds(self) -> List[str]:
        with self._cv:
            return [VLMKind(k).name for k, _, _ in sorted(self._heap)]

    # ---- internals ----
    def _finish(self, req: VLMRequest, res: VLMResult) -> None:
        stale = (self._clock() - req.created > req.ttl_s) or self._latest.get(req.key) != req.req_id
        with self._cv:
            self.completed_order.append(req.req_id)
            if stale:
                self.n_dropped_stale += 1
                log.info("drop stale VLM result %s #%d", req.kind.name, req.req_id)
                self._results[req.req_id] = VLMResult(req.req_id, req.kind, None, res.latency_s, res.backend,
                                                      res.node_id, res.plan_id, error="stale")
            else:
                self._results[req.req_id] = res
                if res.error is None:
                    self.latencies.append(res.latency_s)

    def _degrade(self, why: str) -> None:
        if self.degraded_reason is None:
            self.degraded_reason = why
            log.error("VLM degraded to the rule backend: %s", why)
        self.backend_name = "rule"
        self._proc_dead = True

    def _wait_msg(self, timeout: float):
        try:
            return self._res_q.get(timeout=timeout)
        except queue.Empty:
            return None

    def _dispatch(self) -> None:
        self._proc_dead = self._req_q is None
        while not self._stop.is_set():
            with self._cv:
                while not self._heap and not self._stop.is_set():
                    self._cv.wait(0.2)
                if self._stop.is_set():
                    return
                _, _, req = heapq.heappop(self._heap)
            if self._clock() - req.created > req.ttl_s or self._latest.get(req.key) != req.req_id:
                self._finish(req, VLMResult(req.req_id, req.kind, None, 0.0, self.backend_name,
                                            req.payload.get("node_id"), req.payload.get("plan_id")))
                continue
            if self._proc_dead:
                self._finish(req, self._rule_result(req))
                continue
            self._finish(req, self._roundtrip(req))

    def _rule_result(self, req: VLMRequest) -> VLMResult:
        t0 = time.monotonic()
        return VLMResult(req.req_id, req.kind, self._rule.run(req), time.monotonic() - t0,
                         "rule" if self.cfg.mode == "rule" else "rule-fallback",
                         req.payload.get("node_id"), req.payload.get("plan_id"))

    def _roundtrip(self, req: VLMRequest) -> VLMResult:
        if not self._ready:                             # wait for the model to finish loading (first request only)
            deadline = time.monotonic() + self.cfg.load_timeout_s
            while time.monotonic() < deadline and not self._stop.is_set():
                if not self._proc.is_alive():
                    self._degrade("subprocess died while loading")
                    return self._rule_result(req)
                msg = self._wait_msg(0.5)
                if msg is None:
                    continue
                if msg[0] == "ready":
                    self._ready, self.backend_name = True, msg[1]
                    break
                if msg[0] == "fatal":
                    self._degrade(f"model load failed: {msg[1]}")
                    return self._rule_result(req)
            if not self._ready:
                self._degrade(f"model not loaded after {self.cfg.load_timeout_s:.0f} s")
                return self._rule_result(req)
        t0 = time.monotonic()
        try:
            self._req_q.put(req, timeout=2.0)
        except Exception as e:                          # noqa: BLE001
            self._degrade(f"could not send request: {e!r}")
            return self._rule_result(req)
        limit = self.cfg.request_timeout_s if self._served_first else max(self.cfg.first_request_timeout_s, self.cfg.request_timeout_s)
        limit = max(limit, float(req.payload.get("timeout_s", 0.0)))      # e.g. text generation on a GPU shared with the simulator
        deadline = time.monotonic() + limit
        while time.monotonic() < deadline and not self._stop.is_set():
            if not self._proc.is_alive():
                self._degrade("subprocess died during a request")
                return self._rule_result(req)
            msg = self._wait_msg(0.2)
            if msg is None:
                continue
            if msg[0] == "ok" and msg[1].req_id == req.req_id:
                res = msg[1]
                res.latency_s = time.monotonic() - t0   # round trip as the flight process sees it
                self._served_first = True
                return res
            if msg[0] == "err" and msg[1] == req.req_id:
                return VLMResult(req.req_id, req.kind, None, time.monotonic() - t0, self.backend_name,
                                 req.payload.get("node_id"), req.payload.get("plan_id"), error=msg[2])
        self._degrade(f"request timed out after {limit:.0f} s")
        return self._rule_result(req)


class VLMVerifier:
    """asyncio adapter implementing runtime.Verifier: YES from the model -> True. A model error or stale result -> False
    (a veto: never stop on an answer we did not get)."""

    def __init__(self, client: VLMClient, poll_s: float = 0.05):
        self.client, self.poll_s = client, poll_s

    async def verify(self, rgb: np.ndarray, node_id: int, plan_id: int) -> bool:
        rid = self.client.submit(VLMKind.ARRIVAL, {"rgb": rgb, "node_id": node_id, "plan_id": plan_id}, key="arrival")
        try:
            while True:
                r = self.client.result(rid)
                if r is not None:
                    return r.error is None and r.answer == "YES" and r.plan_id == plan_id
                await asyncio.sleep(self.poll_s)
        except asyncio.CancelledError:                  # manager timed out: make sure the answer is discarded
            self.client.cancel(rid)
            raise
