#!/bin/bash
# Spoken commands (GSCD v2 test utterances -> NAS -> GNN KWS on the FPGA), ALWAYS possible (VA_P_IMPOSSIBLE = 0),
# rule 2 v2, KWS errors = not compliant. Synthetic (10 scenes), DAVIS on a monitor (10 scenes), DAVIS on real objects
# (12 scenes); sequential (one board + jack).
# Usage: [KWS_UNKNOWN_SUPPRESS=S] written_auto/run_possible_spoken.sh TRIALS NCMDS OUT_DIR
#   e.g. written_auto/run_possible_spoken.sh 5 10 written_auto/results_possible_t5c10_s50   (paper: S = 50, the default)
# The wavs are played on the default audio output; if that is not the jack wired to the board (e.g. HDMI), set
# PULSE_SINK=<sink name from `pactl list short sinks`> for this command only.
# Before the runs, an audio pre-flight plays the 12 wavs of written_auto/kws_check_req.jsonl through the KWS server and
# stops everything if fewer than MIN_OK (default 5) are recognised (jack not working / wrong audio output).
cd "$(dirname "$0")/.." || exit 1
TRIALS=${1:?trials}; export VA_NCMDS=${2:?commands per trial}; OUT=${3:?output dir}
mkdir -p $OUT
export VA_RULE=v2 VA_KWS_WRONG=all KWS_UNKNOWN_SUPPRESS=${KWS_UNKNOWN_SUPPRESS:-50}
OK_PY=${VA_OK_PYTHON:-ok-venv/bin/python}   # Opal Kelly environment (see paths.py)
echo "=== KWS_UNKNOWN_SUPPRESS=$KWS_UNKNOWN_SUPPRESS, $TRIALS trials x $VA_NCMDS commands -> $OUT" | tee -a $OUT/run_all.log

# ---- audio pre-flight
$OK_PY kws/gscd_hw_server.py < written_auto/kws_check_req.jsonl > $OUT/preflight_out.jsonl 2> $OUT/preflight.err
NOK=$(python3 - "$OUT/preflight_out.jsonl" <<'EOF'
import json, sys
want = [json.loads(l)["wav"].split("/")[-2] for l in open("written_auto/kws_check_req.jsonl")]
got = [d["label"] for d in (json.loads(l) for l in open(sys.argv[1]) if l.strip().startswith("{")) if "label" in d]
print(sum(w == g for w, g in zip(want, got)))
EOF
)
echo "=== pre-flight: $NOK / 12 recognised ($(date '+%F %T'))" | tee -a $OUT/run_all.log
if [ "${NOK:-0}" -lt "${MIN_OK:-5}" ]; then
    echo "=== ABORT: audio pre-flight failed (check the jack / audio output / board)" | tee -a $OUT/run_all.log
    exit 2
fi

run() {   # name runner [extra args]
    echo "=== $1 start $(date '+%F %T')" | tee -a $OUT/run_all.log
    venv/bin/python written_auto/$2 --trials $TRIALS --p-impossible 0 --out $OUT/$1 "${@:3}" > $OUT/$1.log 2>&1
    echo "=== $1 end   $(date '+%F %T') rc=$?" | tee -a $OUT/run_all.log
}
run sim_gscd_hw    run_gscd_hw_random25.py
run davis_gscd_hw  run_davis_gscd_hw_random25.py
run rwo_gscd_hw    run_rwo_random25.py --spoken
