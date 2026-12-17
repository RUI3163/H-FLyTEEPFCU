"""Day-1 exploration flight:  python explore_flight.py [--yaw-sign 1|-1] [--alt 10] [--every-m 5]
Fly a candidate route by keyboard; frames + ground-truth poses are saved to runs/explore_<ts>/ (frames/, index.jsonl)."""
import argparse, asyncio, json, logging, os, sys
from datetime import datetime

from vlnav.config import Config
from vlnav.explore import run


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--yaw-sign", type=float, default=1.0, help="-1 if 'j' turns the drone RIGHT")
    ap.add_argument("--alt", type=float, default=10.0)
    ap.add_argument("--every-m", type=float, default=5.0)
    ap.add_argument("--every-deg", type=float, default=30.0)
    ap.add_argument("--name", default="", help="label for the route, e.g. routeA")
    ap.add_argument("--sim-config-path", default=None)
    a = ap.parse_args()
    cfg = Config()
    if a.sim_config_path: cfg.sim.sim_config_path = a.sim_config_path
    out = os.path.join(cfg.runs_dir, f"explore_{a.name + '_' if a.name else ''}{datetime.now():%Y%m%d_%H%M%S}"); os.makedirs(out, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                        handlers=[logging.FileHandler(os.path.join(out, "explore.log")), logging.StreamHandler(sys.stdout)])
    try:
        res = asyncio.run(run(cfg, out, a.yaw_sign, a.alt, a.every_m, a.every_deg))
    except Exception as exc:
        logging.getLogger("explore").error("EXPLORE FAILED: %s", exc); return 1
    print(json.dumps(res, indent=2)); return 0


if __name__ == "__main__":
    sys.exit(main())
