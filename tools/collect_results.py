r"""Collect every Week 15 batch result into ONE clean results folder, so nothing is mixed up.
    python tools\collect_results.py --init                 creates results_W15_<date_time>\ once and writes its name to results_folder.txt (does nothing if that file exists)
    python tools\collect_results.py --out results_W15_...  (re)builds the folder from the batch logs; safe to run any number of times, also while flights are running
    options: --quiet (short output)   --copy (copy the flight folders instead of hard-linking them)   --root <repo root>
What goes in:   <out>\<route>\<tag>\   batch_log / batch_manifest / batch_comparison of that tag, flights.csv (one row per flight event in log order), flights\mission_*\ (the flight folders)
                <out>\refused_old_routes\<oldE2 ...>\   same, for the 80 refused flights of the dropped grey-landmark routes
                <out>\_settings\   wordings.yaml, ROUTES.md, route_names.csv, run scripts, all scenario files of the nine routes, parse_check*.json
                <out>\flights_all.csv, <out>\summary.md   per tag: valid / refused / not-valid attempts, valid flights per method
The flight folders stay in runs\ (the batch --resume needs them there); inside the results folder they are HARD LINKS (no extra disk space; copies if the disk differs or with --copy).
The flight list is read from the batch logs only (format of Dec 8-9: header '===== flight k/N: method (attempt a) =====' then 'flight valid: runs\mission_X', 'flight REFUSED ...: runs\mission_X | reason' or 'flight NOT valid ...').
Nothing is ever deleted or moved by this tool."""
import os, re, sys, csv, glob, shutil, time, platform

args = sys.argv[1:]
def opt(name, default=None):
    return args[args.index(name) + 1] if name in args else default
ROOT = os.path.abspath(opt("--root", os.getcwd()))
QUIET = "--quiet" in args
COPY = "--copy" in args
ROUTES = ["E1", "E2", "E3", "M1", "M2", "M3", "H1", "H2", "H3"]
OLD = ["oldE2", "oldE3", "oldM3", "oldH2"]
FOLDER_FILE = os.path.join(ROOT, "results_folder.txt")

if "--init" in args:
    if os.path.exists(FOLDER_FILE):
        print("results folder already exists:", open(FOLDER_FILE).read().strip()); sys.exit(0)
    name = time.strftime("results_W15_%Y%m%d_%H%M")
    os.makedirs(os.path.join(ROOT, name), exist_ok=True)
    open(FOLDER_FILE, "w").write(name + "\n")
    with open(os.path.join(ROOT, name, "run_info.txt"), "w") as f:
        f.write("created %s\nrepo %s\npython %s on %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), ROOT, platform.python_version(), platform.platform()))
    print("created", name); sys.exit(0)

OUT = opt("--out")
if not OUT and os.path.exists(FOLDER_FILE):
    OUT = open(FOLDER_FILE).read().strip()
if not OUT:
    sys.exit("give --out <folder> or run --init first")
OUT = os.path.join(ROOT, OUT) if not os.path.isabs(OUT) else OUT
os.makedirs(OUT, exist_ok=True)

def link_or_copy(src, dst):
    if os.path.exists(dst):
        return
    if not COPY:
        try:
            os.link(src, dst); return
        except OSError:
            pass
    shutil.copy2(src, dst)

def put_tree(src, dst):
    for d, _, files in os.walk(src):
        rel = os.path.relpath(d, src)
        tgt = dst if rel == "." else os.path.join(dst, rel)
        os.makedirs(tgt, exist_ok=True)
        for f in files:
            link_or_copy(os.path.join(d, f), os.path.join(tgt, f))

HDR = re.compile(r"=====\s*flight\s+(\d+)/(\d+):\s*(\w+)\s*\(attempt\s*(\d+)\)")
RUN = re.compile(r"runs[\\/](mission_\d{8}_\d{6})")
def parse_log(path):
    rows, cur = [], None
    for line in open(path, encoding="utf-8", errors="replace"):
        ts = line[1:20] if line.startswith("[") else ""
        m = HDR.search(line)
        if m:
            cur = dict(k=m.group(1), n=m.group(2), method=m.group(3), attempt=m.group(4)); continue
        if cur is None:
            continue
        if "flight valid:" in line:
            r = RUN.search(line); rows.append(dict(time=ts, status="valid", run=r.group(1) if r else "", reason="", **cur))
        elif "flight REFUSED" in line:
            r = RUN.search(line); why = line.split("|", 1)[1].strip() if "|" in line else ""
            rows.append(dict(time=ts, status="refused", run=r.group(1) if r else "", reason=why, **cur))
        elif "flight NOT valid" in line:
            rows.append(dict(time=ts, status="not_valid", run="", reason=line.split("] ", 1)[-1].strip()[:200], **cur))
    return rows

allrows, summary, warn = [], [], []
tagre = re.compile(r"^batch_log_(W15_(?P<r>%s)_(?P<s>W[123](?:extra)?)(?P<a>_alt10|_wrongprompt)?)\.txt$" % "|".join(ROUTES + OLD))
for f in sorted(os.listdir(ROOT)):
    m = tagre.match(f)
    if not m:
        continue
    tag, route = m.group(1), m.group("r")
    base = os.path.join(OUT, "refused_old_routes" if route in OLD else (("archived_dec8_alt10" if m.group("a") == "_alt10" else "archived_M3_wrongprompt") if m.group("a") else route), tag)
    os.makedirs(os.path.join(base, "flights"), exist_ok=True)
    for ext in ("batch_log_%s.txt", "batch_manifest_%s.json", "batch_comparison_%s.md", "batch_comparison_%s.json"):
        src = os.path.join(ROOT, ext % tag)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(base, os.path.basename(src)))      # small files: always copied, so they are current
    rows = parse_log(os.path.join(ROOT, f))
    final = {}
    for r in rows:
        if r["run"]:
            final[r["run"]] = r                                                # last status of a run folder wins
    missing = []
    for run in final:
        src = os.path.join(ROOT, "runs", run)
        if os.path.isdir(src):
            put_tree(src, os.path.join(base, "flights", run))
        else:
            missing.append(run)
    with open(os.path.join(base, "flights.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["time", "tag", "route", "wave", "method", "flight", "attempt", "status", "run_folder", "reason"])
        for r in rows:
            w.writerow([r["time"], tag, route, m.group("s"), r["method"], "%s/%s" % (r["k"], r["n"]), r["attempt"], r["status"], r["run"], r["reason"]])
            allrows.append([r["time"], tag, route, m.group("s"), r["method"], "%s/%s" % (r["k"], r["n"]), r["attempt"], r["status"], r["run"], r["reason"]])
    cnt = lambda st, me=None: len([1 for r in final.values() if r["status"] == st and (me is None or r["method"] == me)])
    nv = len([1 for r in rows if r["status"] == "not_valid"])
    summary.append((route, m.group("s"), tag, cnt("valid"), cnt("valid", "yolo"), cnt("valid", "enav"), cnt("refused"), nv, len(missing)))
    if missing:
        warn.append("%s: %d flight folders named in the log are missing under runs\\ (%s ...)" % (tag, len(missing), missing[0]))

# settings snapshot
sd = os.path.join(OUT, "_settings"); os.makedirs(sd, exist_ok=True)
pats = ["wordings.yaml", "ROUTES.md", "route_names.csv", "rename_log.txt", "run_wave.bat", "run_all.bat", "preflight.bat", "parse_check*.json", "README_m16*.md"]
pats += ["scenario_%s.yaml" % r for r in ROUTES + OLD] + ["scenario_%s_W[123].yaml" % r for r in ROUTES + OLD]
for p in pats:
    for src in glob.glob(os.path.join(ROOT, p)):
        shutil.copy2(src, os.path.join(sd, os.path.basename(src)))
with open(os.path.join(OUT, "flights_all.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh); w.writerow(["time", "tag", "route", "wave", "method", "flight", "attempt", "status", "run_folder", "reason"]); w.writerows(allrows)
order = {r: i for i, r in enumerate(ROUTES + OLD)}
summary.sort(key=lambda x: (order.get(x[0], 99), x[1]))
with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as fh:
    fh.write("# Week 15 results folder (updated %s)\n\nvalid = finished flights that count; refused = recorded result of a refused route; not_valid = attempts without a report (re-flown, kept in flights.csv).\n\n" % time.strftime("%Y-%m-%d %H:%M:%S"))
    fh.write("| route | wave | tag | valid | yolo | enav | refused | not_valid attempts | folders missing |\n|---|---|---|---|---|---|---|---|---|\n")
    for s in summary:
        fh.write("| " + " | ".join(str(x) for x in s) + " |\n")
if not QUIET:
    print("results folder:", OUT)
    for s in summary:
        print("  %-8s %-9s valid %2d (yolo %2d, enav %2d)  refused %2d  not_valid attempts %2d" % (s[0], s[1], s[3], s[4], s[5], s[6], s[7]))
    for x in warn:
        print("WARNING:", x)
else:
    print("collect_results: %d batches -> %s%s" % (len(summary), os.path.basename(OUT), "  WARNINGS: " + "; ".join(warn) if warn else ""))
