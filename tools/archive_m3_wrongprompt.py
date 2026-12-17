r"""Move the M3 W1 batch out of the way: it was flown with a wrong instruction (the wording said the landmark car is on the RIGHT; it is on the LEFT). Nothing is deleted.
    python tools\archive_m3_wrongprompt.py            dry run
    python tools\archive_m3_wrongprompt.py --apply    renames batch_log / batch_manifest / batch_comparison (.md, .json) of W15_M3_W1 to W15_M3_W1_wrongprompt
The flight folders in runs\ are NOT touched; tools\collect_results.py files them under archived_M3_wrongprompt\. Refuses to run twice."""
import os, sys
ROOT = os.getcwd()
EXTS = ["batch_log_%s.txt", "batch_manifest_%s.json", "batch_comparison_%s.md", "batch_comparison_%s.json"]
apply = "--apply" in sys.argv
tag = "W15_M3_W1"
moves = []
for e in EXTS:
    src, dst = os.path.join(ROOT, e % tag), os.path.join(ROOT, e % (tag + "_wrongprompt"))
    if os.path.exists(dst):
        sys.exit("already archived (found %s): nothing done" % os.path.basename(dst))
    if os.path.exists(src):
        moves.append((src, dst))
if not moves:
    sys.exit("no W15_M3_W1 batch files found in " + ROOT)
for s, d in moves:
    print(("rename  " if apply else "would rename  ") + os.path.basename(s) + "  ->  " + os.path.basename(d))
if apply:
    for s, d in moves:
        os.rename(s, d)
    with open(os.path.join(ROOT, "archive_m3_wrongprompt_log.txt"), "w") as fh:
        fh.write("M3 W1 batch (wrong instruction: landmark car on the right in the wording, on the left in the map) renamed to *_wrongprompt.\n" + "\n".join(os.path.basename(s) + " -> " + os.path.basename(d) for s, d in moves) + "\n")
    print("done: %d files renamed. Next: preflight_M3.bat" % len(moves))
else:
    print("dry run only; add --apply to rename")
