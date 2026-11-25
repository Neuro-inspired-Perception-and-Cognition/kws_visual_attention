"""GSCD + HW-in-the-loop, Set "spoken commands (GSCDv2) + simulated events" - batch 10: 9 objects/bg/color.

Spoken commands = GSCD v2 test-split samples of the command sequence of this trial
(default: the typed-run sequence from results/00{trial}{batch}.csv, or --cmds pdf), played through the jack into the
NAS-KWS on the FPGA (VoiceNAS kws bitstream); recognised words steer the visual attention.
Scoring is against the intended command. Writes results_gscd_hw/10{trial}10.csv (+ _kws.csv).

Usage:
    python GSCD_HW_loop_9_objects_color_bg.py                  # trial 1, live window
    python GSCD_HW_loop_9_objects_color_bg.py --trial 3        # trial 1-5 (selects other GSCD samples)
    python GSCD_HW_loop_9_objects_color_bg.py --headless       # no window (still real-time paced)
    python GSCD_HW_loop_9_objects_color_bg.py --record         # also save an .mp4
    python GSCD_HW_loop_9_objects_color_bg.py --cmds pdf      # PDF command list instead of the typed-run sequence
"""
import argparse, json, os, runpy, sys

# ============================ EXPERIMENT ============================
BATCH     = 10
NPY_PATH  = "data/9_objects_color_bg_jitter_346x260.npy"
MASK_PATH = "stimuli/ground_truth_masks/9_objects_color_bg_jitter_346x260.mask.npy"
NAMES     = ['apple', 'bottle', 'star', 'heart', 'diamond', 'mushroom', 'moon', 'tree', 'mug']
COMMANDS_PDF = ['left', 'down', 'right', 'up', 'left', 'right', 'down', 'up', 'right', 'left']   # PDF list, batch 10
# ====================================================================

ap = argparse.ArgumentParser()
ap.add_argument("--trial", type=int, default=1, choices=range(1, 6))
ap.add_argument("--headless", action="store_true")
ap.add_argument("--record", action="store_true")
ap.add_argument("--results", default="results_gscd_hw")
ap.add_argument("--cmds", default="user", help="user = sequence from results/00{trial}{batch}.csv | pdf = PDF list")
a = ap.parse_args()
here = os.path.dirname(os.path.abspath(__file__))
os.chdir(here)
if a.cmds == "pdf":
    COMMANDS = COMMANDS_PDF
else:
    import csv
    COMMANDS = [r["command"] for r in csv.DictReader(open(f"results/00{a.trial}{BATCH}.csv"))]
print(f"batch {BATCH}, trial {a.trial}, commands ({a.cmds}): {', '.join(COMMANDS)}")
os.environ.update(VA_TRIAL=str(a.trial), VA_BATCH=str(BATCH), VA_NPY=NPY_PATH, VA_MASK=MASK_PATH,
                  VA_NAMES=json.dumps(NAMES), VA_CMDS=",".join(COMMANDS), VA_RESULTS=a.results,
                  VA_GUI="0" if a.headless else "1", VA_RECORD=str(int(a.record)))
sys.argv = [os.path.join(here, "gscd_hw_loop_core.py")]
runpy.run_path(sys.argv[0], run_name="__main__")
