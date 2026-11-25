"""Real World Objects with LIVE SPEECH: a person says the commands into a microphone connected to the board's audio
input (instead of the GSCD wavs through the jack). Same protocol, seeds and scoring as the GSCD-HW runs of
run_rwo_random25.py (possible commands only, 5 trials x 10 commands per scenario, rule v2, KWS errors = not
compliant), KWS_UNKNOWN_SUPPRESS = 50 by default.

Per trial the live attention window opens; when a command is due, the word to say appears below the frame in red
("SAY: LEFT") and the KWS listens for --listen seconds (default 2.5 s); the recognised word is applied like before
and shown in green (OK) or orange (wrong). Each trial starts after Enter in the terminal; 'q' in the window aborts the
trial (it is moved to incomplete/ and left out of the tables -- just run that trial again).

Usage (from the repo root):
    venv/bin/python written_auto/run_rwo_live_speech.py --mic-test        # say words, see what the KWS hears
    venv/bin/python written_auto/run_rwo_live_speech.py 7                 # scenario 7, trials 1-5
    venv/bin/python written_auto/run_rwo_live_speech.py 7 --trials 3-5    # only trials 3-5
    venv/bin/python written_auto/run_rwo_live_speech.py --report          # tables of everything recorded so far
Results: written_auto/results_live_speech_s50/11_tTT_bBB.csv (+ _kws.csv, log_*.txt); trials already recorded are
skipped unless --redo. Tables: written_auto/tables_rwo.py (per scenario, groups, KWS outcome split).
"""
import argparse, csv, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import run_rwo_random25 as RWO

OK_PY = os.environ.get("VA_OK_PYTHON", "/home/pwz/Repo/OK-FINAL/NAS-GNN-KWS/SW/ok/ok-venv/bin/python")
SERVER = os.path.join(REPO, "kws", "gscd_hw_server.py")

ap = argparse.ArgumentParser()
ap.add_argument("scene", nargs="?", type=int, help="Real World Objects scenario 1-12")
ap.add_argument("--trials", default="1-5", help="e.g. 1-5, 3, 2,4")
ap.add_argument("--ncmds", default="10")
ap.add_argument("--listen", default="2.5", help="seconds the KWS listens after the word is shown")
ap.add_argument("--suppress", default="50", help="KWS_UNKNOWN_SUPPRESS")
ap.add_argument("--out", default=os.path.join(HERE, "results_live_speech_s50"))
# Default: re-program the FPGA right before every word (the word appears once the capture is open): the wire-0x00
# reset does NOT clear the GRU hidden state h_old nor the graph feature BRAM; only programming does.
# --no-reconfig: as the first live runs -- FPGA programmed once per trial, only the wire-0x00 reset before every word.
ap.add_argument("--no-reconfig", dest="reconfig", action="store_false",
                help="program the FPGA once per trial, only the wire-0x00 reset between words")
ap.add_argument("--settle", default="0.3", help="seconds the board runs after each re-programming before it may "
                                                 "listen again (KWS_CFG_SETTLE_S)")
ap.add_argument("--redo", action="store_true", help="re-record trials that already have results")
ap.add_argument("--mic-test", action="store_true")
ap.add_argument("--report", action="store_true")
a = ap.parse_args()


def report():
    subprocess.run([sys.executable, os.path.join(HERE, "tables_rwo.py"), a.out])


if a.mic_test:
    env = dict(os.environ, KWS_UNKNOWN_SUPPRESS=a.suppress, KWS_RECONFIG_EACH="1" if a.reconfig else "0",
               KWS_CFG_SETTLE_S=a.settle)
    srv = subprocess.Popen([OK_PY, SERVER], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1, env=env)
    if '"ready"' not in srv.stdout.readline():
        sys.exit("KWS server did not start")
    print(f"Mic test (suppress {a.suppress}, listen {a.listen} s, reconfig each word: {a.reconfig}). "
          f"Enter = listen, q + Enter = quit.")
    i = 0
    while input(f"[{i + 1}] > ").strip().lower() != "q":
        i += 1
        srv.stdin.write(json.dumps({"listen": float(a.listen), "t_sent": time.time(), "ack": True}) + "\n")
        srv.stdin.flush()
        r = json.loads(srv.stdout.readline())
        if r.get("listening"):              # capture open (after the re-programming) -> speak now
            print("   speak now ...", flush=True)
            r = json.loads(srv.stdout.readline())
        print(f"   heard: {r.get('label')}  conf {r.get('conf')}  scores up/down/left/right/unknown {r.get('scores')}"
              f"  frames {r.get('n_frames')}  fifo {r.get('fifo_words')}/4095  valid_cnt {r.get('valid_cnt')}"
              f"  cfg {r.get('cfg_s')} s  since cfg {r.get('since_cfg_s')} s")
    srv.stdin.write(json.dumps({"quit": True}) + "\n"); srv.stdin.flush(); srv.wait(5)
    sys.exit(0)

if a.report or a.scene is None:
    report()
    sys.exit(0)

b = a.scene
if b not in RWO.SCENES:
    sys.exit("scenario must be 1-12")
trials = sorted({t for p in a.trials.split(",") for t in range(int(p.split("-")[0]), int(p.split("-")[-1]) + 1)})
os.makedirs(a.out, exist_ok=True)
npy = os.path.join(RWO.RAW, RWO.SCENES[b][0] + ".npy")
if not os.path.exists(npy):
    sys.exit(f"recording not found (KINGSTON drive mounted?): {npy}")
print(f"Scenario {b}: {RWO.desc(b)} | trials {trials} | {a.ncmds} commands | suppress {a.suppress} | -> {a.out}")

for t in trials:
    res = os.path.join(a.out, f"11_t{t:02d}_b{b:02d}.csv")
    if os.path.exists(res) and not a.redo:
        print(f"trial {t}: already recorded ({res}), skipped (--redo to record again)")
        continue
    input(f"\n=== scenario {b}, trial {t}/{trials[-1]}: press Enter to start ")
    env = dict(os.environ, VA_TRIAL=str(t), VA_BATCH=str(b), VA_NPY=npy,
               VA_MASK=f"stimuli/ground_truth_masks/rwo_{RWO.SCENES[b][0]}.mask.npy",
               VA_NAMES=json.dumps(RWO.names(b)), VA_RESULTS=a.out, VA_MODE="random25", VA_LING="1", VA_VIS="1",
               VA_NOISE_US="0", VA_P_IMPOSSIBLE="0", VA_NCMDS=a.ncmds, VA_INIT=str(5 + 5 * ((t - 1) % 5 + 1)),
               VA_RULE="v2", VA_KWS_WRONG="all", VA_GUI="1", VA_SPEECH="live", VA_LISTEN_S=a.listen,
               VA_BANNER=f"scene {b} ({RWO.desc(b)})  trial {t}", KWS_UNKNOWN_SUPPRESS=a.suppress,
               KWS_RECONFIG_EACH="1" if a.reconfig else "0", KWS_CFG_SETTLE_S=a.settle,
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    p = subprocess.run([RWO.PY, RWO.CORE], cwd=REPO, env=env, capture_output=True, text=True)
    open(os.path.join(a.out, f"log_t{t:02d}_b{b:02d}.txt"), "w").write(p.stdout + p.stderr)
    out = [l.strip() for l in p.stdout.splitlines() if "commands correct" in l or l.startswith("KWS:")]
    if p.returncode != 0 or not os.path.exists(res):
        print(f"trial {t}: FAILED (rc={p.returncode}), see log_t{t:02d}_b{b:02d}.txt")
        print("\n".join(p.stderr.strip().splitlines()[-5:]))
        continue
    rows = list(csv.DictReader(open(res)))
    if len(rows) < int(a.ncmds):    # aborted with 'q' -> not a complete trial, moved out of the tables
        inc = os.path.join(a.out, "incomplete")
        os.makedirs(inc, exist_ok=True)
        for f in (res, res.replace(".csv", "_kws.csv")):
            if os.path.exists(f):
                os.replace(f, os.path.join(inc, os.path.basename(f)))
        print(f"trial {t}: only {len(rows)} commands (aborted) -> moved to {inc}, re-run this trial")
        continue
    print(f"trial {t}: " + " | ".join(out))

print()
report()
