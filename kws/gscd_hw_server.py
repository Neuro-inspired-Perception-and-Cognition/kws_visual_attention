"""KWS-on-FPGA server for the GSCD HW-in-the-loop experiments.

Runs in the Opal Kelly python env (needs `ok` + sounddevice), started as a subprocess by
auto_experiment.py (or the pre-flight / mic test). Protocol: one JSON object per line on stdin, one JSON reply per line on stdout.

    request : {"wav": "/path/to/sample.wav"}      play a GSCD utterance through the jack
              {"listen": 2.5}                       live speech: no playback, capture for 2.5 s (microphone on
                                                    the board's audio input; the speaker talks in this window)
    reply   : {"label": "left"|"right"|"up"|"down"|"unknown"|"none", "conf": 0-1,
               "peak_conf": 0-255, "scores": [5 raw uint8], "n_frames": int, "latency_s": float}

Per word: reset the KWS pipeline (wire 0x00) -> arm capture (wire 0x01) -> play the wav through
the jack (same as play_audio_file.py: raw samples, native rate) -> read every frame in the FIFO.
Decision ("peak" rule): class argmax in the frame with the highest confidence, with UNKNOWN_SUPPRESS
subtracted from the 'unknown' score; if that peak confidence <= CONF_THR the word is reported "none".
Frame layout of the 5-class VoiceNAS bitstream: {64'0, valid_cnt, cls[4..0], conf}; FIFO count in 32-bit words.
"""
import json, os, struct, sys, time
import numpy as np
import ok
import sounddevice as sd
from scipy.io import wavfile

CLASSES = ["up", "down", "left", "right", "unknown"]
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # paths.py (appended, so a stray
                                                                                # ok.py in the repo root is never imported)
import paths

BIT_FILE = paths.KWS_BITFILE
CAPTURE_S = float(os.environ.get("KWS_CAPTURE_S", 1.5))
CONF_THR = int(os.environ.get("KWS_CONF_THR", 200))
UNKNOWN_SUPPRESS = int(os.environ.get("KWS_UNKNOWN_SUPPRESS", 25))
# KWS_RECONFIG_EACH=1: re-program the FPGA for EVERY word (not only at start-up), on top of the wire-0x00 reset:
# live speech ({"listen": s}) -> right BEFORE the capture (the client shows the word only once the capture is open);
# wav requests -> after the reply
RECONFIG_EACH = os.environ.get("KWS_RECONFIG_EACH", "0") == "1"
# KWS_CFG_SETTLE_S: after a (re-)programming, let the board run this long before the next capture may start
CFG_SETTLE_S = float(os.environ.get("KWS_CFG_SETTLE_S", 0.3))

sd.default.samplerate = 48000
sd.default.channels = 1
sd.default.dtype = 'float32'
sd.default.latency = ('high', 'high')
sd.default.blocksize = 2048


def log(*a):
    print("[kws]", *a, file=sys.stderr, flush=True)


dev = ok.FrontPanelDevices().Open("")
if dev is None:
    log("no Opal Kelly device"); sys.exit(1)
def configure():
    global dp
    global T_CFG
    rc = dev.ConfigureFPGA(BIT_FILE)
    if rc != 0:
        log("ConfigureFPGA failed", rc); sys.exit(1)
    time.sleep(CFG_SETTLE_S)
    dp = dev.GetFPGADataPortClassic()
    T_CFG = time.time()


dp = None
T_CFG = None        # time.time() at the end of the last (re-)programming
LAST_CFG_S = 0.0    # duration of the last per-word re-programming (KWS_RECONFIG_EACH)
T_SENT = None       # time.time() at which the client sent the current request (optional "t_sent")
if os.environ.get("KWS_NO_CONFIG", "0") != "1":
    configure()
    log("configured", BIT_FILE)
else:
    dp = dev.GetFPGADataPortClassic()


def wire(addr, v):
    dp.SetWireInValue(addr, v, 1); dp.UpdateWireIns()


def classify(wav=None, listen_s=None, ack=False):
    global LAST_CFG_S
    if RECONFIG_EACH and listen_s is not None:      # live speech: fresh bitstream directly before the word
        t_cfg = time.time(); configure(); LAST_CFG_S = round(time.time() - t_cfg, 3)
    t0 = time.time()
    wire(0x00, 1); time.sleep(0.01); wire(0x00, 0)
    wire(0x01, 1)
    if listen_s is not None:        # live speech: just keep the capture open
        if ack:                     # tell the client the capture is open NOW (it shows the word only then)
            print(json.dumps({"listening": True}), flush=True)
        time.sleep(float(listen_s))
        wire(0x01, 0)
    else:
        if not os.path.isabs(wav):          # relative wav (pre-flight lists): inside VA_GSCD_AUDIO
            wav = os.path.join(paths.GSCD_AUDIO, wav)
        sr, audio = wavfile.read(wav)
        sd.play(audio, sr)
        time.sleep(CAPTURE_S)
        wire(0x01, 0)
        sd.wait()
    dp.UpdateWireOuts()
    fifo_words = dp.GetWireOutValue(0x20) & 0xFFF
    n = fifo_words // 4
    fr = np.zeros((0, 7), int)
    if n:
        buf = bytearray(n * 16)
        dp.ReadFromPipeOut(0xA0, buf)
        rows = []
        for i in range(0, len(buf), 16):
            w1, w2, w3, w4 = struct.unpack('<IIII', buf[i:i + 16])
            rows.append([w4 & 0xFF, (w4 >> 8) & 0xFF, (w4 >> 16) & 0xFF, (w4 >> 24) & 0xFF,
                         w3 & 0xFF, (w3 >> 8) & 0xFF, (w3 >> 16) & 0xFF])   # last: valid_cnt (diagnostics)
        fr = np.array(rows)
    out = {"label": "none", "conf": 0.0, "peak_conf": 0, "scores": [], "n_frames": int(len(fr)),
           "fifo_words": int(fifo_words), "cfg_s": LAST_CFG_S,
           # delay between the request being sent (t_sent, same clock) and the capture start, e.g. a re-programming
           # still running when the word was already shown on screen
           "start_delay_s": round(t0 - T_SENT, 3) if T_SENT else None,
           "since_cfg_s": round(t0 - T_CFG, 3) if T_CFG else None,
           "valid_cnt": [int(fr[0, 6]), int(fr[-1, 6])] if len(fr) else []}
    if len(fr):
        i = int(np.argmax(fr[:, 0]))
        s = fr[i, 1:6].astype(float)
        out["peak_conf"] = int(fr[i, 0]); out["scores"] = fr[i, 1:6].tolist()
        out["conf"] = round(fr[i, 0] / 255.0, 3)
        if fr[i, 0] > CONF_THR:
            s[4] -= UNKNOWN_SUPPRESS
            out["label"] = CLASSES[int(np.argmax(s))]
    out["latency_s"] = round(time.time() - t0, 3)
    return out


print(json.dumps({"ready": True}), flush=True)
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    if req.get("quit"):
        break
    try:
        T_SENT = req.get("t_sent")
        res = classify(req.get("wav"), req.get("listen"), req.get("ack", False))
    except Exception as e:  # never kill the experiment on one bad read
        res = {"label": "none", "conf": 0.0, "error": repr(e)}
    print(json.dumps(res), flush=True)
    if RECONFIG_EACH and req.get("listen") is None:   # wav: after the reply, so the client applies the word at once
        t_cfg = time.time(); configure(); LAST_CFG_S = round(time.time() - t_cfg, 3)
wire(0x01, 0)
