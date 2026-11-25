"""Tables for the impossible-command experiment (run_impossible_rwo4.sh): real objects, 4-object scenes 9-12, written
commands, p_impossible = 0 / 0.25 / 0.5 / 0.75, 10 trials per scene. Groups: no clutter (9, 11), clutter (10, 12), all.

Per p and group (mean ± population std over trials unless "steps"):
  * compliance (as scored: rule 1 for impossible commands), landing rate (on any object), % impossible;
  * compliance for possible commands, overall and split by the PREVIOUS command (after a possible / after an impossible
    one; steps pooled);
  * impossible commands: lenient compliance (rule 1: no jump to another object) and strict compliance (no lock on
    anything but the start object), and the outcome split (steps pooled): stays on the start object / ends without a
    lock on the background / LOCK on the background (distractor) / jumps to another object.
  * strict overall compliance: possible commands as scored, impossible commands with the strict rule.

Usage: python3 written_auto/tables_impossible.py [RESULTS_DIR]   (default written_auto/results_impossible_rwo4)
"""
import csv, glob, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results_impossible_rwo4")
GROUPS = [("no clutter", (9, 11)), ("clutter", (10, 12)), ("all 4-object", (9, 10, 11, 12))]


def outcome(r):
    landed, start = r["landed_id"], r["start_id"]
    if landed != "0" and landed != start:
        return "other object"
    if landed != "0":
        return "start object"
    return "background LOCK" if r["locked_end"] == "1" else "no lock"


def strict_ok(r):
    if r["impossible"] == "1":
        return outcome(r) in ("start object", "no lock")
    return r["correct"] == "1"


def ms(x):
    x = [v for v in x if v is not None]
    return f"{np.mean(x):5.1f} ± {np.std(x):4.1f}" if x else "–"


def pct(x):
    return f"{100 * np.mean(x):5.1f} % ({len(x)})" if len(x) else "– (0)"


ps = [p for p in os.listdir(ROOT) if p.startswith("p") and os.path.isdir(os.path.join(ROOT, p))]
ps = sorted(ps, key=lambda s: float(s[1:]))
data = {}
for p in ps:
    for f in glob.glob(os.path.join(ROOT, p, "*", "01_t*_b*.csv")):
        b = int(os.path.basename(f).split("_b")[1][:2])
        data.setdefault((p, b), []).append(list(csv.DictReader(open(f))))

print(f"### Impossible commands, real objects 4-object scenes, written ({ROOT})\n")
print("| p | group | trials | compliance | strict compliance | landing rate | % impossible | compl. possible | "
      "possible after possible (steps) | possible after impossible (steps) | impossible: lenient | impossible: strict |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for p in ps:
    for g, bs in GROUPS:
        T = [R for b in bs for R in data.get((p, b), [])]
        if not T:
            continue
        C = [100 * np.mean([int(r["correct"]) for r in R]) for R in T]
        S = [100 * np.mean([strict_ok(r) for r in R]) for R in T]
        L = [100 * np.mean([r["landed_id"] != "0" for r in R]) for R in T]
        I = [100 * np.mean([r["impossible"] == "1" for r in R]) for R in T]
        Cp = [100 * np.mean(x) if (x := [int(r["correct"]) for r in R if r["impossible"] == "0"]) else None for R in T]
        Ci = [100 * np.mean(x) if (x := [int(r["correct"]) for r in R if r["impossible"] == "1"]) else None for R in T]
        Cs = [100 * np.mean(x) if (x := [strict_ok(r) for r in R if r["impossible"] == "1"]) else None for R in T]
        aft_p = [int(R[i]["correct"]) for R in T for i in range(1, len(R))
                 if R[i]["impossible"] == "0" and R[i - 1]["impossible"] == "0"]
        aft_i = [int(R[i]["correct"]) for R in T for i in range(1, len(R))
                 if R[i]["impossible"] == "0" and R[i - 1]["impossible"] == "1"]
        print(f"| {p[1:]} | {g} | {len(T)} | {ms(C)} | {ms(S)} | {ms(L)} | {ms(I)} | {ms(Cp)} | {pct(aft_p)} | "
              f"{pct(aft_i)} | {ms(Ci)} | {ms(Cs)} |")

print("\nOutcome of the impossible commands (steps pooled):\n")
print("| p | group | impossible steps | start object | no lock | background LOCK | other object |")
print("|---|---|---|---|---|---|---|")
for p in ps:
    for g, bs in GROUPS:
        rows = [r for b in bs for R in data.get((p, b), []) for r in R if r["impossible"] == "1"]
        if rows:
            n = len(rows)
            cells = [f"{100 * sum(outcome(r) == o for r in rows) / n:5.1f} %"
                     for o in ("start object", "no lock", "background LOCK", "other object")]
            print(f"| {p[1:]} | {g} | {n} | " + " | ".join(cells) + " |")
