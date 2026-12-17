"""One command: fly N missions with each method, then compare them (SR, OSR, NE, SPL, CR, VLM calls, latency, ...).
  python tools\\t_batch_compare.py --n 10 --scenario scenario_routeA.yaml                       (yolo = ours, redblob)
  python tools\\t_batch_compare.py --n 10 --scenario scenario_M1.yaml --methods yolo,enav       (ours vs the E-Nav-style CLIP baseline)
Flights alternate yolo, enav, yolo, ... so slow drifts (heat, sim state) hit both methods equally. Every flight is a normal
`fly_mission.py --yes` run in its own process (the simulator reloads the scene each time, so each starts at the spawn point).
The simulator must be running. Ctrl+C stops early and still writes the comparison of what has been flown.
A flight that crashes without writing a report (simulator or model error, not a navigation failure) is retried once, then skipped
and listed; it never counts as a success or a failure of the method.
Output (current folder): batch_manifest.json, batch_comparison.md / .json (success rates carry a 95% Wilson interval).
  --resume       skip flights already listed in batch_manifest.json (continue after an interruption)
  --extra "..."  more fly_mission.py flags for BOTH methods, e.g. --extra "--instruction ... --max-time 300" """
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import shlex
import signal
import subprocess
import sys
import time
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from t_compare_missions import build, table                                  # noqa: E402

METHODS = ("yolo", "redblob", "enav")          # enav = the E-Nav-style CLIP baseline (fly_mission.py --perception enav)


def wilson(k: int, n: int, z: float = 1.96):
    """95% Wilson score interval for k successes in n flights."""
    if n == 0:
        return None
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(max(0.0, c - h), 2), round(min(1.0, c + h), 2)


def run_dirs(runs: str) -> set:
    return set(glob.glob(os.path.join(runs, "mission_*")))


INFRA_FAILURES = ("interrupted", "vlm_lost", "clip_error")          # the flight did not test the method: the machine / link failed


def classify(report: dict, method: str) -> str:
    """'' = a valid flight (a success, or a failure of the METHOD: collision, search_exhausted, timeout ...); otherwise why it must be re-flown."""
    if report.get("failure") in INFRA_FAILURES:
        return f"infrastructure failure: {report.get('failure')}"
    v = report.get("vlm") or {}
    if v.get("degraded_reason"):
        return f"VLM degraded during the flight: {v['degraded_reason']}"
    if method != "enav" and v and v.get("real") is False:
        return "no real VLM (the stand-in answers YES to everything)"
    if not (report.get("frames_processed") or 0) > 20:
        return "too few frames processed"
    return ""


def _kill_tree(proc) -> None:
    try:
        if os.name == "nt":
            subprocess.call(["taskkill", "/F", "/T", "/PID", str(proc.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            proc.kill()
    except Exception:                                                # noqa: BLE001
        pass


def say(msg: str, log_path: str = "") -> None:
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    if log_path:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def gpu_state():
    """{'temp_c', 'util', 'mem_used', 'mem_total'} from nvidia-smi, or None when it is not available."""
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=temperature.gpu,utilization.gpu,memory.used,memory.total",
                                       "--format=csv,noheader,nounits"], text=True, timeout=20).strip().splitlines()[0]
        t, u, m, M = [float(x) for x in out.split(",")]
        return {"temp_c": t, "util": u, "mem_used": m, "mem_total": M}
    except Exception:                                               # noqa: BLE001
        return None


def gpu_text(g) -> str:
    return "GPU n/a" if g is None else f"GPU {g['temp_c']:.0f} C, util {g['util']:.0f} %, mem {g['mem_used']:.0f}/{g['mem_total']:.0f} MiB"


def settle_gpu(a, log_path: str) -> None:
    """Before every flight: let the GPU cool down and idle (a 4 GB laptop GPU that runs the simulator and the VLM throttles at ~85 C and the VLM warm-up
    then times out after a few flights). Waits up to --settle-max-s; flies anyway afterwards (logged)."""
    if a.settle_max_s <= 0:
        return
    t0 = time.time(); last = None
    while True:
        g = gpu_state()
        if g is None:
            return
        ok = g["temp_c"] <= a.temp_max and g["util"] <= a.util_max
        if ok or time.time() - t0 > a.settle_max_s:
            say(f"GPU {'settled' if ok else 'did NOT settle (flying anyway)'} after {time.time() - t0:.0f} s: {gpu_text(g)}", log_path)
            return
        if last is None or time.time() - last > 60:
            say(f"waiting for the GPU to cool down / idle: {gpu_text(g)}", log_path); last = time.time()
        time.sleep(10)


def fly(method: str, a, extra) -> tuple:
    before = run_dirs(a.runs)
    cmd = [sys.executable, os.path.join(ROOT, "fly_mission.py"), "--vlm", "qwen", "--perception", method, "--yes",
           "--scenario", a.scenario, *extra]
    proc = subprocess.Popen(cmd, cwd=ROOT)
    try:
        rc = proc.wait(timeout=a.timeout_s)
    except subprocess.TimeoutExpired:                                # a hung flight (simulator or VLM deadlock) must not stall the batch for ever
        say(f"flight exceeded {a.timeout_s:.0f} s: killing it")
        _kill_tree(proc); rc = -9
        try:
            proc.wait(timeout=30)
        except Exception:                                            # noqa: BLE001
            pass
    time.sleep(1.5)
    new = sorted(d for d in run_dirs(a.runs) - before if os.path.isfile(os.path.join(d, "mission_report.json")))
    refused = sorted(d for d in run_dirs(a.runs) - before if os.path.isfile(os.path.join(d, "refusal.json")))
    return rc, (new[-1] if new else None), (refused[-1] if refused else None)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10, help="flights per method (default 10)")
    ap.add_argument("--methods", default="yolo,redblob", help="comma-separated, from yolo, redblob, enav (default yolo,redblob)")
    ap.add_argument("--scenario", default="scenario_routeA.yaml")
    ap.add_argument("--runs", default="runs", help="folder the flights write to (default runs)")
    ap.add_argument("--extra", default="", help="extra fly_mission.py flags for both methods")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--tag", default="", help="name for this batch, e.g. M1: the files become batch_manifest_M1.json, batch_comparison_M1.md/.json (one batch per route does not overwrite the others)")
    ap.add_argument("--pause", type=float, default=5.0, help="seconds between flights")
    ap.add_argument("--attempts", type=int, default=3, help="tries per flight when it fails for a machine reason (no report, a hung or killed flight, a degraded VLM)")
    ap.add_argument("--timeout-s", type=float, default=1500.0, help="kill a flight that runs longer than this (default 1500 s; a normal flight is 250-450 s)")
    ap.add_argument("--backoff", default="30,90,300", help="seconds to wait before the 2nd, 3rd ... attempt of a flight")
    ap.add_argument("--settle-max-s", type=float, default=120.0, help="before each flight wait up to this long for the GPU to cool and idle (0 = off)")
    ap.add_argument("--temp-max", type=float, default=70.0, help="GPU temperature to wait for, C")
    ap.add_argument("--util-max", type=float, default=60.0, help="GPU utilisation to wait for, %% (the idle simulator stays below this)")
    ap.add_argument("--max-bad", type=int, default=6, help="stop the batch (exit code 3, resumable) after this many failed attempts in a row: the machine, not the method, is broken")
    a = ap.parse_args()
    extra = shlex.split(a.extra)
    sfx = f"_{a.tag}" if a.tag else ""
    man_path = f"batch_manifest{sfx}.json"
    man = json.load(open(man_path)) if a.resume and os.path.isfile(man_path) else {"flights": [], "skipped": []}
    methods = [m.strip() for m in a.methods.split(",") if m.strip()]
    bad = [m for m in methods if m not in METHODS]
    if bad:
        print(f"unknown method {bad}; choose from {METHODS}"); return 2
    man.setdefault("refused", [])
    done = {m: sum(1 for f in man["flights"] if f["method"] == m) + sum(1 for f in man["refused"] if f["method"] == m) for m in methods}
    plan = []
    counts = dict(done)
    for i in range(a.n):
        for m in methods:
            if counts[m] <= i < a.n and counts[m] == i:
                plan.append(m); counts[m] += 1
    log_path = f"batch_log{sfx}.txt"
    backoff = [float(x) for x in a.backoff.split(",") if x.strip()] or [30.0]
    man.setdefault("invalid", [])
    say(f"batch {a.tag or a.scenario}: {len(plan)} flights to fly ({a.n} per method, alternating), {sum(done.values())} already done, "
        f"{a.attempts} attempts each, {a.timeout_s:.0f} s limit per flight", log_path)
    bad_in_row, stopped = 0, False
    try:
        for k, m in enumerate(plan, 1):
            ok = False
            for attempt in range(1, a.attempts + 1):
                if attempt > 1:
                    w = backoff[min(attempt - 2, len(backoff) - 1)]
                    say(f"waiting {w:.0f} s before attempt {attempt}", log_path); time.sleep(w)
                settle_gpu(a, log_path)
                say(f"===== flight {k}/{len(plan)}: {m} (attempt {attempt}) =====  {gpu_text(gpu_state())}", log_path)
                try:
                    rc, d, ref = fly(m, a, [*extra, "--seed", str(sum(1 for f in man["flights"] if f["method"] == m))])
                except Exception as exc:                              # noqa: BLE001 - nothing may end an unattended batch except the limit below
                    say(f"launcher error {type(exc).__name__}: {exc}", log_path); rc, d, ref = -1, None, None
                if rc == 2 and ref and not d:                         # the parser refused the instruction: a RESULT, not a machine fault. Record it, never re-fly it
                    try:
                        reason = json.load(open(os.path.join(ref, "refusal.json"), encoding="utf-8")).get("reason", "")
                    except Exception:                                 # noqa: BLE001
                        reason = ""
                    man["refused"].append({"method": m, "run": ref, "reason": reason})
                    ok = True; bad_in_row = 0
                    say(f"flight REFUSED by the parser (recorded as a result, not re-flown): {ref} | {reason[:200]}", log_path)
                    json.dump(man, open(man_path, "w"), indent=2)
                    break
                why = "no mission_report.json written (exit code %s)" % rc
                if d:
                    try:
                        why = classify(json.load(open(os.path.join(d, "mission_report.json"))), m)
                    except Exception as exc:                          # noqa: BLE001
                        why = f"unreadable report: {exc}"
                if d and not why:
                    man["flights"].append({"method": m, "run": d, "exit_code": rc}); ok = True; bad_in_row = 0
                    say(f"flight valid: {d}", log_path); break
                bad_in_row += 1
                man["invalid"].append({"method": m, "run": d, "reason": why, "attempt": attempt})
                say(f"flight NOT valid, will be re-flown: {why}  [{gpu_text(gpu_state())}]", log_path)
                json.dump(man, open(man_path, "w"), indent=2)
                if bad_in_row >= a.max_bad:
                    stopped = True; break
            if stopped:
                say(f"{bad_in_row} failed attempts in a row: stopping. Fix the machine (simulator, GPU, VLM) and run the same command with --resume.", log_path)
                break
            if not ok:
                man["skipped"].append({"method": m, "after_flights": len(man["flights"])})
            json.dump(man, open(man_path, "w"), indent=2)
            time.sleep(a.pause)
    except KeyboardInterrupt:
        print("\nstopped early: comparing what has been flown")
    json.dump(man, open(man_path, "w"), indent=2)
    reps = []
    for f in man["flights"]:
        p = os.path.join(f["run"], "mission_report.json")
        if os.path.isfile(p):
            reps.append((p, json.load(open(p))))
    ref_txt = ""
    if man.get("refused"):
        by = {}
        for x in man["refused"]:
            by[x["method"]] = by.get(x["method"], 0) + 1
        ref_txt = ("\n\nRefused by the instruction parser (no flight; a RESULT of the unclear-prompt test, count them as failures out of the planned N): "
                   + ", ".join(f"{k} {v}" for k, v in sorted(by.items())) + "\n" + "\n".join(f"- {x['method']}: {x['reason'][:300]}" for x in man["refused"]))
    if not reps:
        print("no flights to compare" + ref_txt)
        if ref_txt:
            open(f"batch_comparison{sfx}.md", "w").write("No flown missions in this batch." + ref_txt + "\n")
        return 3 if stopped else (0 if ref_txt else 2)
    res = build(reps)
    md = table(res)
    ci = []
    for m, g in sorted(res.items()):
        s = g["summary"]
        pos = [r for r in g["flights"] if r.get("target_exists") is not False]
        neg = [r for r in g["flights"] if r.get("target_exists") is False]
        if pos:
            k = sum(1 for r in pos if r["sr"]); lo_hi = wilson(k, len(pos))
            ci.append(f"- {m}: SR {k}/{len(pos)}, 95% interval {lo_hi[0]}–{lo_hi[1]}")
            s["SR_ci95"] = lo_hi
        if neg:
            k = sum(1 for r in neg if r.get("correct_rejection")); lo_hi = wilson(k, len(neg))
            ci.append(f"- {m}: correct rejection {k}/{len(neg)}, 95% interval {lo_hi[0]}–{lo_hi[1]}")
            s["CR_ci95"] = lo_hi
    md += "\n\nSuccess rate with 95% Wilson interval:\n" + "\n".join(ci)
    if man.get("invalid"):
        md += f"\n\nFlights discarded and re-flown for a machine reason (not counted): {len(man['invalid'])} -> {[(x['method'], x['reason']) for x in man['invalid']]}"
    if man["skipped"]:
        md += f"\n\nSkipped (no valid flight after {a.attempts} attempts): {len(man['skipped'])} -> {man['skipped']}"
    md += ref_txt
    print("\n" + md)
    json.dump(res, open(f"batch_comparison{sfx}.json", "w"), indent=2, default=float)
    open(f"batch_comparison{sfx}.md", "w").write(md + "\n")
    print(f"\nsaved {man_path}, batch_comparison{sfx}.json and batch_comparison{sfx}.md")
    return 3 if stopped else 0


if __name__ == "__main__":
    sys.exit(main())
