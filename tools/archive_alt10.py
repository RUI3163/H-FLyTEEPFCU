r"""Move the Dec 8 W1 batches (flown at 10 m cruise altitude, NO "Climb 5 metres." in the instruction) out of the way, so the same batch tags can be flown again at 5 m cruise + climb.
    python tools\archive_alt10.py            dry run: shows what would be renamed
    python tools\archive_alt10.py --apply    renames batch_log / batch_manifest / batch_comparison (.md, .json) of W15_<route>_W1 to W15_<route>_W1_alt10 for E1 M1 M2 H1 H3
The flight folders in runs\ are NOT touched (the old tags still point at them; tools\collect_results.py files them under archived_dec8_alt10\). Refuses to run twice. Nothing is deleted."""
import os, sys
ROOT = os.getcwd()
ROUTES = ["E1", "M1", "M2", "H1", "H3"]
EXTS = ["batch_log_%s.txt", "batch_manifest_%s.json", "batch_comparison_%s.md", "batch_comparison_%s.json"]
apply = "--apply" in sys.argv
moves = []
for r in ROUTES:
    tag = f"W15_{r}_W1"
    for e in EXTS:
        src, dst = os.path.join(ROOT, e % tag), os.path.join(ROOT, e % (tag + "_alt10"))
        if os.path.exists(dst):
            sys.exit("already archived (found %s): nothing done" % os.path.basename(dst))
        if os.path.exists(src):
            moves.append((src, dst))
if not moves:
    sys.exit("no W15_<route>_W1 batch files of E1 M1 M2 H1 H3 found in " + ROOT)
for s, d in moves:
    print(("rename  " if apply else "would rename  ") + os.path.basename(s) + "  ->  " + os.path.basename(d))
if apply:
    for s, d in moves:
        os.rename(s, d)
    with open(os.path.join(ROOT, "archive_alt10_log.txt"), "w") as fh:
        fh.write("Dec 8 W1 batches of E1 M1 M2 H1 H3 (10 m cruise, no climb in the instruction) renamed to *_alt10.\n" + "\n".join(os.path.basename(s) + " -> " + os.path.basename(d) for s, d in moves) + "\n")
    print("done: %d files renamed; see archive_alt10_log.txt. Next: python tools\\make_wordings.py, then preflight_all.bat" % len(moves))
else:
    print("dry run only; add --apply to rename")
