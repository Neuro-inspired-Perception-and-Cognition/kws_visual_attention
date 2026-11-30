#!/bin/bash
# Sanity check: Real World Objects, spoken commands exactly as the GSCD-HW runs (wav -> PC audio out -> jack -> board,
# possible commands only, rule v2, KWS errors = not compliant, KWS_UNKNOWN_SUPPRESS=50, FPGA programmed once per trial),
# but the utterances come from vox-agh (recorded on a microphone; ALL files of up/down/left/right, the test/validation
# lists are ignored -- the model has seen none of them). File list: written_auto/vox_agh_udlr_all.txt.
# Usage: written_auto/run_rwo_vox.sh [TRIALS] [NCMDS] [OUT_DIR]   (defaults 5 10 written_auto/results_possible_t5c10_s50_vox)
cd "$(dirname "$0")/.." || exit 1
TRIALS=${1:-5}; export VA_NCMDS=${2:-10}; OUT=${3:-written_auto/results_possible_t5c10_s50_vox}
mkdir -p $OUT
export VA_RULE=v2 VA_KWS_WRONG=all KWS_UNKNOWN_SUPPRESS=${KWS_UNKNOWN_SUPPRESS:-50}
export VA_GSCD_AUDIO=${VA_VOX_AUDIO:-${VA_DATA_ROOT:-paper_data}/vox-agh} VA_GSCD_TEST=written_auto/vox_agh_udlr_all.txt
# vox-agh is not public (VA_VOX_AUDIO: folder with up/ down/ left/ right/ wavs). If the default audio output is not the
# jack wired to the board (e.g. HDMI), set PULSE_SINK=<sink from `pactl list short sinks`> for this command.
OK_PY=${VA_OK_PYTHON:-ok-venv/bin/python}   # Opal Kelly environment (see paths.py)
echo "=== vox-agh, KWS_UNKNOWN_SUPPRESS=$KWS_UNKNOWN_SUPPRESS, $TRIALS trials x $VA_NCMDS commands -> $OUT" | tee -a $OUT/run_all.log

# ---- audio pre-flight (12 vox-agh wavs, 3 per word)
$OK_PY kws/gscd_hw_server.py < written_auto/vox_check_req.jsonl > $OUT/preflight_out.jsonl 2> $OUT/preflight.err
NOK=$(python3 - "$OUT/preflight_out.jsonl" <<'EOF'
import json, sys
want = [json.loads(l)["wav"].split("/")[-2] for l in open("written_auto/vox_check_req.jsonl")]
got = [d["label"] for d in (json.loads(l) for l in open(sys.argv[1]) if l.strip().startswith("{")) if "label" in d]
print(sum(w == g for w, g in zip(want, got)))
EOF
)
echo "=== pre-flight: $NOK / 12 recognised ($(date '+%F %T'))" | tee -a $OUT/run_all.log
if [ "${NOK:-0}" -lt "${MIN_OK:-4}" ]; then
    echo "=== ABORT: audio pre-flight failed (jack on the PC audio output? board free?)" | tee -a $OUT/run_all.log
    exit 2
fi

echo "=== rwo_gscd_hw start $(date '+%F %T')" | tee -a $OUT/run_all.log
venv/bin/python written_auto/run_rwo_random25.py --spoken --trials $TRIALS --p-impossible 0 --out $OUT/rwo_gscd_hw \
    > $OUT/rwo_gscd_hw.log 2>&1
echo "=== rwo_gscd_hw end   $(date '+%F %T') rc=$?" | tee -a $OUT/run_all.log
