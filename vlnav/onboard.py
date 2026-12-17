"""Onboard lightweight AI: answers "what and where" for every camera frame, nothing more.

    frame -> detector (YOLO nano) -> HSV colour classifier -> IoU tracker -> detections with
             {category, bounding box, confidence, colour, left/centre/right, track id, track age}

What it does NOT do: decide whether the observation satisfies a natural-language sub-goal. That is the ground-side
VLM/LLM's job (vlnav/ground_link.py). The sequential executor (vlnav/mission_exec.py) keeps its existing interface:
`to_blobs()` turns the detections of the wanted colour into the same blob dicts the red-blob recogniser produced
(area = number of pixels of the wanted colour inside the box, so the executor's area thresholds mean the same thing in
both modes), plus the extra fields label / conf / colour / side / track_id / age.

Backends are plug-ins with one method, `detect(bgr) -> [RawDet]`:
  YoloBackend  Ultralytics YOLO (default yolo11n.pt, the nano class); imported lazily so the tests and the simulator-free
               tools run without it. NOT RUN in the test suite: it needs `pip install ultralytics` and the weights.
  ListBackend  deterministic fake for the tests."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# object word of the instruction -> detector labels that count as that object (COCO names)
VEHICLE_LABELS: Dict[str, Tuple[str, ...]] = {
    "car": ("car", "truck"), "truck": ("truck", "bus", "car"), "van": ("car", "truck", "bus"), "bus": ("bus", "truck"),
}
COLOUR_NAMES = ("red", "orange", "yellow", "green", "blue", "purple", "white", "black", "grey")
CHROMATIC = ("red", "orange", "yellow", "green", "blue", "purple")


@dataclass
class RawDet:
    label: str
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass
class Detection:
    label: str
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float
    W: int
    H: int
    colour: str = "unknown"                       # dominant colour name (chromatic colours win over grey asphalt)
    colour_frac: float = 0.0                      # fraction of the box pixels in `colour`
    fractions: Dict[str, float] = field(default_factory=dict)
    colour_px: Dict[str, int] = field(default_factory=dict)
    red_blob_px: int = 0                          # largest connected red component in the box = what the red-blob recogniser would call its area
    track_id: int = -1
    age: int = 0                                  # frames in which this track has been matched

    @property
    def w(self) -> float:
        return self.x2 - self.x1

    @property
    def h(self) -> float:
        return self.y2 - self.y1

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2.0 / self.W

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2.0 / self.H

    @property
    def side(self) -> str:
        return side_of(self.cx)

    def to_dict(self) -> Dict:
        return {"label": self.label, "conf": round(self.conf, 3), "x1": round(self.x1, 1), "y1": round(self.y1, 1),
                "x2": round(self.x2, 1), "y2": round(self.y2, 1), "cx": round(self.cx, 3), "cy": round(self.cy, 3),
                "side": self.side, "colour": self.colour, "colour_frac": round(self.colour_frac, 3),
                "track_id": self.track_id, "age": self.age}


def side_of(cx: float, left: float = 0.40, right: float = 0.60) -> str:
    """Relative position in the image: left / centre / right (thirds of the executor are decided by geometry, this is the report)."""
    return "left" if cx < left else "right" if cx > right else "centre"


# ------------------------------------------------------------------------------------------------ colour (HSV, no model)
def colour_label_map(bgr: np.ndarray) -> np.ndarray:
    """Per-pixel colour class index into COLOUR_NAMES. OpenCV hue is 0..179. Red uses the same thresholds as
    vlnav.redblob so that 'red' means the same thing for the blob recogniser and for the onboard AI."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0].astype(np.int16), hsv[..., 1].astype(np.int16), hsv[..., 2].astype(np.int16)
    out = np.full(h.shape, COLOUR_NAMES.index("grey"), np.uint8)
    idx = {n: i for i, n in enumerate(COLOUR_NAMES)}
    chroma = s >= 70
    out[(s < 45) & (v > 190)] = idx["white"]
    out[v < 50] = idx["black"]
    red = ((h <= 8) | (h >= 172)) & (s >= 120) & (v >= 70)
    out[chroma & (v >= 50) & (h >= 9) & (h <= 20)] = idx["orange"]
    out[chroma & (v >= 50) & (h >= 21) & (h <= 34)] = idx["yellow"]
    out[chroma & (v >= 50) & (h >= 35) & (h <= 85)] = idx["green"]
    out[chroma & (v >= 50) & (h >= 86) & (h <= 130)] = idx["blue"]
    out[chroma & (v >= 50) & (h >= 131) & (h <= 171)] = idx["purple"]
    out[red] = idx["red"]
    return out


RED_MIN_FRAC = 0.03
RED_MIN_PX = 12


def classify_colour(bgr: np.ndarray, box: Tuple[float, float, float, float], min_chromatic: float = 0.10
                    ) -> Tuple[str, Dict[str, float], Dict[str, int]]:
    """Dominant colour of the pixels inside `box` (x1, y1, x2, y2 in pixels).
    A box around a car also holds asphalt and grass, so a chromatic colour wins as soon as it covers `min_chromatic` of the
    box; otherwise the biggest of white / black / grey is reported. Returns (name, fractions, pixel counts)."""
    H, W = bgr.shape[:2]
    x1, y1 = max(0, int(np.floor(box[0]))), max(0, int(np.floor(box[1])))
    x2, y2 = min(W, int(np.ceil(box[2]))), min(H, int(np.ceil(box[3])))
    if x2 - x1 < 1 or y2 - y1 < 1:
        return "unknown", {}, {}
    lab = colour_label_map(bgr[y1:y2, x1:x2])
    n = lab.size
    counts = np.bincount(lab.ravel(), minlength=len(COLOUR_NAMES))
    px = {c: int(counts[i]) for i, c in enumerate(COLOUR_NAMES)}
    fr = {c: px[c] / n for c in COLOUR_NAMES}
    chro = max(CHROMATIC, key=lambda c: fr[c])
    # A dark or shaded red car inside a wide box (grass, shadow, glass) rarely covers 10 % of it, but a few dozen red pixels
    # are decisive evidence for a car: red wins when it clears a small absolute and relative floor (same idea as the blob area).
    if fr["red"] >= RED_MIN_FRAC and px["red"] >= RED_MIN_PX:
        return "red", fr, px
    if fr[chro] >= min_chromatic:
        return chro, fr, px
    return max(("white", "black", "grey"), key=lambda c: fr[c]), fr, px


def red_blob_area(bgr: np.ndarray, box: Tuple[float, float, float, float], pad: int = 4) -> int:
    """Area of the largest red connected component inside `box`, computed exactly like vlnav.redblob (same mask, same open/close),
    so that the executor's area thresholds (seen / approaching / stop) mean the same for both front-ends. Counting every red pixel
    of the box instead would be 1.4 x larger at long range (fragments, thin parts) and would make the stop level fire early."""
    H, W = bgr.shape[:2]
    x1, y1 = max(0, int(np.floor(box[0])) - pad), max(0, int(np.floor(box[1])) - pad)
    x2, y2 = min(W, int(np.ceil(box[2])) + pad), min(H, int(np.ceil(box[3])) + pad)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return 0
    hsv = cv2.cvtColor(bgr[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m = (((h <= 8) | (h >= 172)) & (s >= 120) & (v >= 70)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 5), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(m)
    return int(st[1:, 4].max()) if n > 1 else 0


# ------------------------------------------------------------------------------------------------ tracking
def iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


class IouTracker:
    """Greedy association by IoU, with a centre-distance fallback for the fast-growing boxes of an approaching car at ~3 Hz.
    A track survives `max_miss` frames without a match. `age` = number of matched frames, the stability evidence."""

    def __init__(self, iou_min: float = 0.15, max_miss: int = 3):
        self.iou_min, self.max_miss = iou_min, max_miss
        self.tracks: Dict[int, Dict] = {}
        self._next = 1

    def _match(self, tb: Sequence[float], db: Sequence[float]) -> Optional[Tuple[int, float]]:
        """None = no match; else a sort key (real overlap ranks above the centre-distance fallback)."""
        s = iou(tb, db)
        if s >= self.iou_min:
            return 1, s
        tw, th, dw, dh = tb[2] - tb[0], tb[3] - tb[1], db[2] - db[0], db[3] - db[1]
        if min(tw, th, dw, dh) <= 0:
            return None
        ratio = (dw * dh) / (tw * th)
        dist = float(np.hypot((tb[0] + tb[2] - db[0] - db[2]) / 2, (tb[1] + tb[3] - db[1] - db[3]) / 2))
        lim = 0.5 * max(tw, dw)
        if 0.4 <= ratio <= 2.5 and dist <= lim:
            return 0, 1.0 - dist / lim
        return None

    def update(self, dets: List[Detection]) -> List[Detection]:
        pairs = []
        for tid, t in self.tracks.items():
            for j, d in enumerate(dets):
                m = self._match(t["box"], (d.x1, d.y1, d.x2, d.y2))
                if m is not None:
                    pairs.append((m, tid, j))
        used_t, used_d = set(), set()
        for _, tid, j in sorted(pairs, reverse=True):
            if tid in used_t or j in used_d:
                continue
            used_t.add(tid); used_d.add(j)
            t = self.tracks[tid]
            t["box"] = (dets[j].x1, dets[j].y1, dets[j].x2, dets[j].y2); t["age"] += 1; t["miss"] = 0
            dets[j].track_id, dets[j].age = tid, t["age"]
        for tid in list(self.tracks):                                        # unmatched tracks age out
            if tid not in used_t:
                self.tracks[tid]["miss"] += 1
                if self.tracks[tid]["miss"] > self.max_miss:
                    del self.tracks[tid]
        for j, d in enumerate(dets):                                         # unmatched detections start new tracks
            if j not in used_d:
                tid = self._next; self._next += 1
                self.tracks[tid] = {"box": (d.x1, d.y1, d.x2, d.y2), "age": 1, "miss": 0}
                d.track_id, d.age = tid, 1
        return dets


# ------------------------------------------------------------------------------------------------ detector backends
class ListBackend:
    """Test backend: `script` is a list (one entry per call, last entry repeats) or a callable(bgr) -> [RawDet]."""
    name = "list"

    def __init__(self, script):
        self.script, self.calls = script, 0

    def detect(self, bgr: np.ndarray) -> List[RawDet]:
        self.calls += 1
        if callable(self.script):
            return list(self.script(bgr))
        return list(self.script[min(self.calls - 1, len(self.script) - 1)])


class YoloBackend:
    """Ultralytics YOLO nano. First use downloads the weights (about 5 MB) unless `model` is a local file.
    `device`: 'cpu' (default: the GPU is already shared by the simulator and the VLM) | 'cuda' | '0'."""
    name = "yolo"

    def __init__(self, model: str = "yolo11n.pt", imgsz: int = 640, conf: float = 0.25, device: str = "cpu",
                 labels: Optional[Iterable[str]] = None):
        try:
            from ultralytics import YOLO
        except ImportError as e:                                           # pragma: no cover - needs the package
            raise RuntimeError("the onboard detector needs the 'ultralytics' package: pip install ultralytics "
                               "(use --perception redblob to fly without it)") from e
        self.model_name, self.imgsz, self.conf, self.device = model, imgsz, conf, device
        self.model = YOLO(model)
        self.names = dict(self.model.names) if hasattr(self.model, "names") else {}
        wanted = set(labels) if labels else None
        self.class_ids = [i for i, n in self.names.items() if (wanted is None or n in wanted)] or None
        self.detect(np.full((480, 640, 3), 127, np.uint8))                 # warm-up: the first call loads kernels

    def detect(self, bgr: np.ndarray) -> List[RawDet]:                    # pragma: no cover - needs the package
        r = self.model.predict(bgr, imgsz=self.imgsz, conf=self.conf, device=self.device, classes=self.class_ids,
                               verbose=False)[0]
        b = r.boxes
        if b is None or len(b) == 0:
            return []
        xyxy, cf, cl = b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int)
        return [RawDet(self.names.get(int(c), str(c)), float(s), *[float(v) for v in box]) for box, s, c in zip(xyxy, cf, cl)]


# ------------------------------------------------------------------------------------------------ the onboard AI
class OnboardPerception:
    """detector -> colour -> tracker. `process(bgr)` returns {"dets": [Detection], "latency_ms": {...}}."""

    def __init__(self, backend, labels: Optional[Iterable[str]] = None, min_conf: float = 0.25,
                 tracker: Optional[IouTracker] = None, min_chromatic: float = 0.10):
        self.backend, self.min_conf, self.min_chromatic = backend, min_conf, min_chromatic
        self.labels = set(labels) if labels else {l for v in VEHICLE_LABELS.values() for l in v}
        self.tracker = tracker or IouTracker()
        self.lat: Dict[str, List[float]] = {"detect": [], "colour": [], "track": [], "total": []}
        self.n_frames = 0
        self.n_frames_with_det = 0
        self.track_ids: set = set()

    def process(self, bgr: np.ndarray) -> Dict:
        H, W = bgr.shape[:2]
        t0 = time.perf_counter()
        raw = self.backend.detect(bgr)
        t1 = time.perf_counter()
        dets = [Detection(r.label, r.conf, r.x1, r.y1, r.x2, r.y2, W, H) for r in raw
                if r.label in self.labels and r.conf >= self.min_conf and r.x2 > r.x1 and r.y2 > r.y1]
        for d in dets:
            d.colour, d.fractions, d.colour_px = classify_colour(bgr, (d.x1, d.y1, d.x2, d.y2), self.min_chromatic)
            d.colour_frac = d.fractions.get(d.colour, 0.0)
            d.red_blob_px = red_blob_area(bgr, (d.x1, d.y1, d.x2, d.y2))
        t2 = time.perf_counter()
        self.tracker.update(dets)
        t3 = time.perf_counter()
        lat = {"detect": (t1 - t0) * 1e3, "colour": (t2 - t1) * 1e3, "track": (t3 - t2) * 1e3, "total": (t3 - t0) * 1e3}
        for k, v in lat.items():
            self.lat[k].append(v)
        self.n_frames += 1
        self.n_frames_with_det += 1 if dets else 0
        self.track_ids.update(d.track_id for d in dets)
        return {"dets": dets, "latency_ms": lat}

    def stats(self) -> Dict:
        def q(v: List[float]) -> Dict:
            if not v:
                return {"median": None, "p95": None, "max": None}
            a = np.asarray(v)
            return {"median": round(float(np.median(a)), 2), "p95": round(float(np.percentile(a, 95)), 2), "max": round(float(a.max()), 2)}
        return {"backend": getattr(self.backend, "name", "?"), "model": getattr(self.backend, "model_name", None),
                "device": getattr(self.backend, "device", None), "imgsz": getattr(self.backend, "imgsz", None),
                "frames": self.n_frames, "frames_with_vehicle": self.n_frames_with_det, "tracks": len(self.track_ids),
                "latency_ms": {k: q(v) for k, v in self.lat.items()}}


def labels_for(obj: str) -> Tuple[str, ...]:
    return VEHICLE_LABELS.get(obj, (obj,))


def to_blobs(dets: Sequence[Detection], colour: str, obj: str = "car", min_colour_frac: float = RED_MIN_FRAC,
             min_colour_px: int = RED_MIN_PX) -> List[Dict]:
    """Detections of the wanted object AND colour -> the blob dicts the executor consumes.
    area = pixels of the wanted colour inside the box (same meaning as a red blob's area), cx/cy = box centre."""
    out = []
    ok = set(labels_for(obj))
    for d in dets:
        if d.label not in ok:
            continue
        px = d.colour_px.get(colour, 0)
        if d.fractions.get(colour, 0.0) < min_colour_frac or px < min_colour_px:
            continue
        area = d.red_blob_px if colour == "red" and d.red_blob_px > 0 else px
        out.append({"area": int(area), "cx": float(d.cx), "cy": float(d.cy), "x": int(d.x1), "y": int(d.y1), "w": int(d.w), "h": int(d.h),
                    "label": d.label, "conf": float(d.conf), "colour": colour, "side": d.side, "track_id": d.track_id, "age": d.age,
                    "box_area": int(d.w * d.h)})
    return sorted(out, key=lambda b: -b["area"])


def draw_detections(bgr: np.ndarray, dets: Sequence[Detection], blobs: Sequence[Dict] = (), width: Optional[int] = None) -> np.ndarray:
    """Overlay for the tools: onboard detections (green box + 'label conf colour side #id') and red blobs (yellow box)."""
    out = bgr.copy()
    for b in blobs[:4]:
        cv2.rectangle(out, (b["x"] - 3, b["y"] - 3), (b["x"] + b["w"] + 3, b["y"] + b["h"] + 3), (0, 255, 255), 1)
    for d in dets:
        cv2.rectangle(out, (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2)), (60, 220, 60), 2)
        cv2.putText(out, f"{d.label} {d.conf:.2f} {d.colour} {d.side[0].upper()}#{d.track_id}", (int(d.x1), max(14, int(d.y1) - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 220, 60), 1, cv2.LINE_AA)
    if width and out.shape[1] != width:
        out = cv2.resize(out, (width, int(out.shape[0] * width / out.shape[1])))
    return out
