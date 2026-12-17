"""Offline: test the instruction decomposition (simulator CLOSED). Writes decomposition_report.json.
  python tools\\t_decompose.py            rule parser only
  python tools\\t_decompose.py --llm      Qwen3-VL-2B text-only (needs the GPU, ~1-2 min to load)"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vlnav.config import Config                                    # noqa: E402
from vlnav.instruction import PlanError, decompose                 # noqa: E402

TEXTS = [
    "Take off and turn left onto the road. Follow it for about 120 metres. You will pass a red car in a front yard on your left. Just after it, there is a red car parked beside the road on your right. Stop next to it.",
    "Lift off, head left and keep going straight for roughly 120 m. A red car will be parked in a yard on the left. Then stop beside the red car on the right side of the road.",
    "Fly up, make a left turn, then follow the road about 120 meters. On your left you will see a red car, and then there is a red car on the right. Stop next to the one on the right.",
    "Take off. Turn left. Go forward 0.12 km. Pass the red car on the left, then halt at the red car parked on your right.",
    "Take off, turn left and follow the street for around 110 metres; you will notice a red car on your left in a driveway, shortly after that a red car is parked at the roadside on your right, land next to it by hovering.",
    "Go up, turn left at the start, fly down the road for approximately 130 metres, the red car on the left is the landmark, the target is the red car on the right, stop beside it.",
    "Please fly to north 5.2 east -116.2 and land.",
    "Fly somewhere nice and come back.",
    "Take off, turn left, follow the road for 120 metres and stop next to the blue truck on the right.",
    "Take off, turn right and follow the road for 120 metres. Stop next to the red car on the left.",
]


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--llm", action="store_true", help="use the VLM backbone (text only)")
    ap.add_argument("--parser-model", default=None, help="separate text model, e.g. Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--parser-device", choices=["cpu", "cuda", "auto"], default="cpu")
    a = ap.parse_args()
    ask, client = None, None
    tl = None
    if a.parser_model:
        from vlnav.text_llm import TextLLM
        tl = TextLLM(a.parser_model, a.parser_device); ask = tl.ask
    if a.llm:
        from vlnav.mission_flight import ask_text_blocking, warm_up
        from vlnav.vlm_worker import VLMClient
        cfg = Config(); cfg.vlm.mode = "qwen"; client = VLMClient(cfg.vlm); client.start()
        print("loading the model ..."); ok = warm_up(client); print("model real:", ok)
        ask = ask_text_blocking(client) if ok else None
    rows = []
    for t in TEXTS:
        t0 = time.monotonic()
        try:
            p = decompose(t, ask)
            rows.append({"text": t, "source": p.source, "plan": p.describe(), "notes": p.notes, "raw_llm": p.raw_llm,
                         "seconds": round(time.monotonic() - t0, 2)})
        except PlanError as e:
            rows.append({"text": t, "source": "REJECTED", "reason": str(e), "seconds": round(time.monotonic() - t0, 2)})
        print(rows[-1]["source"], "|", t[:70])
    if client: client.stop()
    if tl: tl.free()
    json.dump(rows, open("decomposition_report.json", "w"), indent=2)
    print("wrote decomposition_report.json"); return 0


if __name__ == "__main__":
    sys.exit(main())
