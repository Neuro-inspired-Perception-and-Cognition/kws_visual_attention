"""Replay one Set-1 batch (written commands + simulated events) with the live window, commands fed automatically.

Next command is issued after LOCK + a short "reaction" (0.3-0.8 s) or after 3 s without a lock
(the same rule used for the automated Set-1 runs).

Usage:
    python replay_batch.py                       # batch 1, trial 1, commands from the PDF
    python replay_batch.py --batch 1 --cmds pdf  # PDF list for this batch
    python replay_batch.py --batch 1 --cmds user --trial 3   # your sequence from results/00{trial}{batch}.csv
    python replay_batch.py --batch 1 --cmds left,down,up     # any custom list
    python replay_batch.py --batch 1 --record    # also save an .mp4
Results go to results_auto/{trial_id}.csv ('q' in the window quits early).
"""
import argparse, csv, json, os, runpy, sys

C4 = ["top-left", "top-right", "bottom-left", "bottom-right"]
C6 = ["top-left", "top-mid", "top-right", "bottom-left", "bottom-mid", "bottom-right"]
O6 = ["apple", "bottle", "star", "heart", "diamond", "mushroom"]
O9 = ["apple", "bottle", "star", "heart", "diamond", "mushroom", "moon", "tree", "mug"]
GT = "stimuli/ground_truth_masks/"
BATCHES = {
    1:  ("data/4_circles_mono_nobg_346x260.npy",       GT + "4_circles_mono_nobg_346x260.mask.npy", C4),
    2:  ("data/4_circles_mono_bg_jitter_346x260.npy",  GT + "4_circles_mono_bg_jitter_346x260.mask.npy", C4),
    3:  ("data/6_circles_tex_346x260.npy",             GT + "6_circles_tex_346x260.mask.npy", C6),
    4:  ("data/6_circles_bg_jitter_346x260.npy",       GT + "6_circles_mono_bg_jitter_346x260.mask.npy", C6),
    5:  ("data/6_objects_mono_nobg_346x260.npy",       GT + "6_objects_mono_nobg_346x260.mask.npy", O6),
    6:  ("data/6_objects_mono_bg_jitter_346x260.npy",  GT + "6_objects_mono_bg_jitter_346x260.mask.npy", O6),
    7:  ("data/6_objects_color_nobg_346x260.npy",      GT + "6_objects_color_nobg_346x260.mask.npy", O6),
    8:  ("data/6_objects_color_bg_jitter_346x260.npy", GT + "6_objects_color_bg_jitter_346x260.mask.npy", O6),
    9:  ("data/9_objects_color_nobg_346x260.npy",      GT + "9_objects_color_nobg_346x260.mask.npy", O9),
    10: ("data/9_objects_color_bg_jitter_346x260.npy", GT + "9_objects_color_bg_jitter_346x260.mask.npy", O9),
}
L, R, U, D = "left", "right", "up", "down"
CMDS = {
    1:  [L, D, U, R, D, U, D, L, R, D],
    2:  [D, L, D, R, L, D, U, U, L, R],
    3:  [U, L, D, R, R, U, D, L, U, D],
    4:  [R, D, L, U, D, R, U, L, R, D],
    5:  [D, U, R, L, L, D, U, R, D, R],
    6:  [L, U, R, D, U, L, D, U, R, U],
    7:  [R, R, D, L, U, D, L, U, D, R],
    8:  [U, D, L, L, R, U, D, R, U, L],
    9:  [D, R, U, L, D, D, R, U, L, R],
    10: [L, D, R, U, L, R, D, U, R, L],
}
DESC = {1: "4 circles/nobg/mono", 2: "4 circles/bg/mono", 3: "6 circles/nobg/mono", 4: "6 circles/bg/mono",
        5: "6 objects/nobg/mono", 6: "6 objects/bg/mono", 7: "6 objects/nobg/color", 8: "6 objects/bg/color",
        9: "9 objects/nobg/color", 10: "9 objects/bg/color"}

ap = argparse.ArgumentParser()
ap.add_argument("--batch", type=int, default=1, choices=range(1, 11))
ap.add_argument("--trial", type=int, default=1)
ap.add_argument("--cmds", default="pdf", help="pdf | user | comma-separated list")
ap.add_argument("--timeout", type=float, default=3.0, help="s to wait for a lock before the next command")
ap.add_argument("--record", action="store_true")
ap.add_argument("--results", default="results_auto")
a = ap.parse_args()

here = os.path.dirname(os.path.abspath(__file__))
os.chdir(here)
if a.cmds == "pdf":
    cmds = CMDS[a.batch]
elif a.cmds == "user":
    cmds = [r["command"] for r in csv.DictReader(open(f"results/00{a.trial}{a.batch}.csv"))]
else:
    cmds = [c.strip().lower() for c in a.cmds.split(",") if c.strip()]
npy, mask, names = BATCHES[a.batch]
print(f"batch {a.batch} ({DESC[a.batch]}), trial {a.trial}, commands: {', '.join(cmds)}")
os.environ.update(VA_TRIAL=str(a.trial), VA_BATCH=str(a.batch), VA_NPY=npy, VA_MASK=mask,
                  VA_NAMES=json.dumps(names), VA_CMDS=",".join(cmds), VA_RESULTS=a.results,
                  VA_INIT=str(5 + 5 * a.trial), VA_TIMEOUT=str(int(round(a.timeout * 10))),
                  VA_RECORD=str(int(a.record)))
sys.argv = ["auto_exp_gui.py"]
runpy.run_path(os.path.join(here, "auto_exp_gui.py"), run_name="__main__")
