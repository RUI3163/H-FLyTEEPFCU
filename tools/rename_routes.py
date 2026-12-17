r"""One-time clean-up for the final Week 15 route set: E1 E2 E3 | M1 M2 M3 | H1 H2 H3.
Rule: every route flown on Dec 8 KEEPS its name (only A is renamed to E1); the four refused grey-landmark routes (old E2, E3, M3, H2) are put aside as
oldE2, oldE3, oldM3, oldH2 and the four routes mapped on Dec 9 take their names (E2, E3, M3, H2).
Run from the repo root (conda env uavloc), with NO batch running.   python tools\rename_routes.py            -> dry run, changes nothing, prints the plan
                                                                    python tools\rename_routes.py --apply    -> does it
Option --batch-dir <folder> if the batch_log_*/batch_manifest_*/batch_comparison_* files are not in the repo root.
Everything it touches is first copied to backup_before_rename\. It rewrites the old names inside the batch files it renames (W15_<route>_W1, scenario_<route>_W1.yaml, <route>_W1).
NOT touched: runs\, W15U_* / W15T_* batches, scenario_*_L*.yaml and *_s*.yaml (Week 14 tests), parse_check*.json, and the flown routes M1, M2, H1, H3 (no rename needed).
Writes route_names.csv and rename_log.txt."""
import os, re, sys, shutil, csv, glob

ROOT = os.getcwd()
APPLY = "--apply" in sys.argv
BATCH_DIR = ROOT
if "--batch-dir" in sys.argv:
    BATCH_DIR = os.path.abspath(sys.argv[sys.argv.index("--batch-dir") + 1])

KEEP = {"A": "E1"}                                                         # the only flown route that changes its name; M1, M2, H1, H3 keep theirs
DROP = {"E2": "oldE2", "E3": "oldE3", "M3": "oldM3", "H2": "oldH2"}         # refused (grey landmark), records kept
GONE = ["E4", "E5", "M4", "H4"]                                             # unflown drafts, replaced by new_routes\
MAP = {**KEEP, **DROP}
NAMES = "|".join(sorted(list(MAP) + ["routeA"], key=len, reverse=True))
NEW_FILES = ["scenario_E2.yaml", "scenario_E3.yaml", "scenario_M3.yaml", "scenario_H2.yaml"]

def newname(x):
    return "E1" if x == "routeA" else MAP[x]

# one pass, three token forms (so M1 -> M3 and M2 -> M1 never chain):  W15_<r>_W1[extra] | scenario_<r>[_W1].yaml | bare <r>_W1
TOK = re.compile(r"(?P<tag>W15_(?P<r1>%s)_(?P<s1>W[123](?:extra)?)(?![A-Za-z0-9]))"
                 r"|(?P<sc>scenario_(?P<r2>%s)(?P<s2>_W[123])?\.yaml)"
                 r"|(?P<bare>(?<![A-Za-z0-9_])(?P<r3>%s)_(?P<s3>W[123])(?![A-Za-z0-9]))" % (NAMES, NAMES, NAMES))

def retoken(text):
    n = [0]
    def f(m):
        n[0] += 1
        if m.group("tag"):  return "W15_%s_%s" % (newname(m.group("r1")), m.group("s1"))
        if m.group("sc"):   return "scenario_%s%s.yaml" % (newname(m.group("r2")), m.group("s2") or "")
        return "%s_%s" % (newname(m.group("r3")), m.group("s3"))
    return TOK.sub(f, text), n[0]

def fix_name_line(text):
    out, k = [], 0
    for line in text.split("\n"):
        m = re.match(r"^(name:\s*)(\S+)(\s*)$", line.rstrip("\r"))
        if m:
            old = m.group(2)
            if old == "routeA":
                new = "E1"
            elif old in MAP:
                new = MAP[old]
            else:
                new, _ = retoken(old)
            if new != old:
                line = line.replace(old, new, 1)
                k += 1
        out.append(line)
    return "\n".join(out), k

# ---------------------------------------------------------------- plan
ops = []        # (src, dst)           rename
gone = []       # src                  to backup, removed from root
edits = {}      # final path -> kind   content rewrite after the rename
scen_re = re.compile(r"^scenario_(?P<r>%s|%s)(?P<s>_W[123])?\.yaml$" % (NAMES, "|".join(GONE)))
batch_re = re.compile(r"^(?P<k>batch_(?:log|manifest|comparison))_W15_(?P<r>%s|%s)_(?P<s>W[123](?:extra)?)(?P<e>\.\w+)$" % (NAMES, "|".join(GONE)))

for f in sorted(os.listdir(ROOT)):
    m = scen_re.match(f)
    if m:
        r = m.group("r")
        if r in GONE:
            gone.append(os.path.join(ROOT, f)); continue
        dst = "scenario_%s%s.yaml" % (newname(r), m.group("s") or "")
        ops.append((os.path.join(ROOT, f), os.path.join(ROOT, dst))); edits[os.path.join(ROOT, dst)] = "scenario"
for f in sorted(os.listdir(BATCH_DIR)):
    m = batch_re.match(f)
    if m:
        r = m.group("r")
        if r in GONE:
            gone.append(os.path.join(BATCH_DIR, f)); continue
        dst = "%s_W15_%s_%s%s" % (m.group("k"), newname(r), m.group("s"), m.group("e"))
        ops.append((os.path.join(BATCH_DIR, f), os.path.join(BATCH_DIR, dst))); edits[os.path.join(BATCH_DIR, dst)] = "batch"

srcs = {s for s, _ in ops}
problems = []
dsts = [d for _, d in ops]
if len(set(dsts)) != len(dsts):
    problems.append("two files would get the same new name")
for _, d in ops:
    if os.path.exists(d) and d not in srcs:
        problems.append("target exists and is not itself being renamed: " + d)
for n in NEW_FILES:
    if not os.path.exists(os.path.join(ROOT, "new_routes", n)):
        problems.append("missing new_routes\\" + n + " (unzip m16s again)")
if os.path.exists(os.path.join(ROOT, "route_names.csv")) or os.path.exists(os.path.join(ROOT, "backup_before_rename")):
    problems.append("route_names.csv or backup_before_rename\\ exists: the rename was already done. Do not run it twice.")
if not ops and not gone:
    problems.append("found no scenario_*/batch_* files to rename. Run from the repo root (and use --batch-dir if the batch files are elsewhere).")
if not any(os.path.basename(s).startswith("batch_") for s in srcs):
    print("WARNING: no batch_log_W15_* files found in", BATCH_DIR, "(use --batch-dir). The flown W1 data would NOT be renamed.")

print("=== PLAN (%s) ===" % ("APPLY" if APPLY else "DRY RUN"))
for s, d in ops:
    print("  rename  %-48s -> %s" % (os.path.relpath(s, ROOT), os.path.relpath(d, ROOT)))
for g in gone:
    print("  remove  %-48s (unflown draft, copied to backup)" % os.path.relpath(g, ROOT))
for n in NEW_FILES:
    print("  add     new_routes\\%-38s -> %s" % (n, n))
if problems:
    print("\nSTOPPED, nothing changed:")
    for p in problems: print("  -", p)
    sys.exit(1)
# content preview
counts = {}
for s, d in ops:
    if edits[d] == "batch":
        t = open(s, encoding="utf-8", errors="surrogateescape", newline="").read()
        counts[d] = retoken(t)[1]
print("\nold names inside batch files that would be rewritten:")
for d, c in counts.items():
    print("  %-48s %d" % (os.path.relpath(d, ROOT), c))
if not APPLY:
    print("\nDry run only. Check the list above, then run again with --apply.")
    sys.exit(0)

# ---------------------------------------------------------------- apply
bk = os.path.join(ROOT, "backup_before_rename"); os.makedirs(bk)
for p in [s for s, _ in ops] + gone:
    shutil.copy2(p, os.path.join(bk, os.path.basename(p)))
tmp = []
for i, (s, d) in enumerate(ops):
    t = s + ".rename_tmp%d" % i
    os.replace(s, t); tmp.append((t, d))
for t, d in tmp:
    os.replace(t, d)
for g in gone:
    os.remove(g)
for n in NEW_FILES:
    shutil.copy2(os.path.join(ROOT, "new_routes", n), os.path.join(ROOT, n))
log = []
for d, kind in edits.items():
    t = open(d, encoding="utf-8", errors="surrogateescape", newline="").read()
    if kind == "batch":
        t2, k = retoken(t)
    else:
        t2, k = fix_name_line(t)
    if t2 != t:
        open(d, "w", encoding="utf-8", errors="surrogateescape", newline="").write(t2)
    log.append("%s: %d rewrites" % (os.path.relpath(d, ROOT), k))
with open(os.path.join(ROOT, "route_names.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh); w.writerow(["old_name", "new_name", "note"])
    for o, n in KEEP.items(): w.writerow([o if o != "A" else "A (scenario_routeA)", n, "flown in W1, data renamed"])
    for o, n in DROP.items(): w.writerow([o, n, "refused (grey/black landmark), record kept"])
    for o in GONE: w.writerow([o, {"E4": "E2", "E5": "E3", "M4": "M3", "H4": "H2"}[o], "unflown draft name, replaced by the final files"])
open(os.path.join(ROOT, "rename_log.txt"), "w", encoding="utf-8").write(
    "\n".join(["rename %s -> %s" % (os.path.basename(s), os.path.basename(d)) for s, d in ops] + ["removed " + os.path.basename(g) for g in gone] + log) + "\n")
print("\nDONE. Backup of every touched file: backup_before_rename\\. Mapping: route_names.csv. Next: python tools\\make_wordings.py")
