# Talk to look: replication of the paper experiments

This branch (`PaperExperiments`) reproduces, 1:1, every attention-modulation experiment of the paper, and holds all
stored results and the scripts that turn them into the paper tables. The system itself (architecture, training of the
KWS-GNN, building the bitstream, the live demo with the camera) is described on the
[`main` branch](https://github.com/Neuro-inspired-Perception-and-Cognition/kws_visual_attention/tree/main).

All experiments drive the original experiment script `kws_mod_live_words_new_exp.py`. Its automated mode is switched on
by the environment variable `VA_MODE`, which the runners in `written_auto/` set. The protocol, scoring rules and file
formats are documented in [`written_auto/README.md`](written_auto/README.md).

## Contents

- [What is reproduced](#what-is-reproduced)
- [What you need](#what-you-need)
- [Step 1: get the code and the data](#step-1-get-the-code-and-the-data)
- [Step 2: attention environment](#step-2-attention-environment)
- [Step 3: Opal Kelly environment and the board](#step-3-opal-kelly-environment-and-the-board-spoken-commands-only)
- [Step 4: written commands](#step-4-written-commands)
- [Step 5: spoken commands (GSCD on the FPGA)](#step-5-spoken-commands-gscd-on-the-fpga)
- [Step 6: live speech into a microphone](#step-6-live-speech-into-a-microphone)
- [Step 7: tables from the stored results](#step-7-tables-from-the-stored-results)
- [Watching a trial](#watching-a-trial)
- [Supplementary experiments](#supplementary-experiments)
- [Paths and environment variables](#paths-and-environment-variables)
- [Troubleshooting](#troubleshooting)

## What is reproduced

Three visual inputs, each with written commands, and spoken commands recognised by the NAS + KWS-GNN on the FPGA.
Only *possible* commands are used (an object always lies in the commanded direction), 5 trials × 10 commands per scene.

| Visual input | Scenes | Commands | Stored results |
|---|---|---|---|
| Synthetic events (`data/*.npy`) | 10 (5 without, 5 with clutter) | written | `written_auto/results_possible_t5c10/sim_written/` |
| | | spoken (GSCD on FPGA) | `written_auto/results_possible_t5c10_s50/sim_gscd_hw/` |
| DAVIS346 recording of a monitor showing the stimuli | 10 (5 + 5) | written | `written_auto/results_possible_t5c10/davis_written/` |
| | | spoken (GSCD on FPGA) | `written_auto/results_possible_t5c10_s50/davis_gscd_hw/` |
| DAVIS346 recording of real objects | 12 (6 + 6) | written | `written_auto/results_possible_t5c10/rwo_written/` |
| | | spoken (GSCD on FPGA) | `written_auto/results_possible_t5c10_s50/rwo_gscd_hw/` |
| | | spoken live into a microphone | `written_auto/results_live_speech_s50/` |

Commands and GSCD utterances are drawn from fixed seeds (per scene and trial), so a rerun gives the same commands
and the same wav files. Runs with written commands give the same CSV files row for row. Spoken runs go through real
audio hardware, so the recognised words, and therefore the scores, vary slightly between runs.

Expected results (compliance and lock rate, %, mean ± std over trials):

| Input | Scene | Written compliance | Written lock rate | GSCD compliance | GSCD lock rate | Live speech compliance |
|---|---|---|---|---|---|---|
| Synthetic | no clutter | 100.0 ± 0.0 | 100.0 ± 0.0 | 80.0 ± 10.6 | 99.2 ± 2.7 | – |
| | clutter | 21.2 ± 16.8 | 40.4 ± 17.5 | 16.4 ± 11.3 | 36.4 ± 17.2 | – |
| Monitor | no clutter | 98.4 ± 3.7 | 98.8 ± 3.2 | 83.6 ± 10.2 | 98.4 ± 6.1 | – |
| | clutter | 68.8 ± 20.1 | 81.6 ± 14.9 | 49.6 ± 20.7 | 74.0 ± 19.0 | – |
| Real objects | no clutter | 99.0 ± 3.0 | 100.0 ± 0.0 | 74.3 ± 13.1 | 98.3 ± 3.7 | 80.3 ± 12.5 |
| | clutter | 90.7 ± 18.8 | 93.3 ± 13.5 | 64.3 ± 15.6 | 82.0 ± 14.5 | 76.3 ± 17.8 |

The per-scene values for the real objects are in
[`written_auto/results_live_speech_s50/paper_table_gscd_spoken.md`](written_auto/results_live_speech_s50/paper_table_gscd_spoken.md).

## What you need

| What | Needed for | Notes |
|---|---|---|
| Linux PC (tested on Ubuntu 22.04) | everything | ~1 GB RAM per trial process |
| Python 3.10 | attention environment | `venv/` in the repo root |
| Data from the [paper's Google Drive](https://drive.google.com/drive/folders/1GRZ5qoTanfBDgTEOaytFajXEMWmhOAzg) | monitor and real-object experiments | folders `Event and Grayscale data - DAVIS` and `Real World Objects`; the synthetic scenes are already in `data/` |
| [Google Speech Commands v2](http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz) | spoken (GSCD) runs | the wav files and `testing_list.txt` |
| Opal Kelly XEM7310-A200 with the NAS audio input | all spoken runs | bitstream included: `bitstreams/kws_voicenas_5cls.bit` |
| Opal Kelly FrontPanel SDK 6.1.0 + Python 3.11 | all spoken runs | `ok-venv/` in the repo root |
| 3.5 mm audio cable: PC headphone output to the board's audio input | GSCD runs | the PC plays the wavs into the NAS |
| Microphone on the board's audio input | live speech only | it needs a strong enough signal, so check it with `--mic-test` |

The DAVIS346 camera itself is not needed: all camera experiments use the stored recordings.

## Step 1: get the code and the data

```bash
git clone -b PaperExperiments https://github.com/Neuro-inspired-Perception-and-Cognition/kws_visual_attention.git
cd kws_visual_attention
mkdir paper_data
```

Download the folders `Event and Grayscale data - DAVIS` and `Real World Objects` from the
[Google Drive](https://drive.google.com/drive/folders/1GRZ5qoTanfBDgTEOaytFajXEMWmhOAzg) into `paper_data/`
(unzip them if Drive packs them as zip files). For spoken runs, also add GSCD v2:

```bash
mkdir paper_data/gsc_v2
wget http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz
tar -xzf speech_commands_v0.02.tar.gz -C paper_data/gsc_v2
```

Expected layout (all paths are relative to the repo root):

```text
paper_data/
├── Event and Grayscale data - DAVIS/raw/events/*_346x260.npy   # monitor recordings
├── Event and Grayscale data - DAVIS/raw/gs_videos/              # APS videos (ground truth only)
├── Real World Objects/raw/events/*_objects_real_*_346x260.npy   # real-object recordings
└── gsc_v2/{up,down,left,right,...}/*.wav + testing_list.txt
```

The data can stay elsewhere: either symlink the folders into `paper_data/`, or set the variables listed in
[Paths and environment variables](#paths-and-environment-variables). The ground-truth masks are already in the repo
(`stimuli/ground_truth_masks/`).

## Step 2: attention environment

The runners call `venv/bin/python`, so the environment must be a `venv/` in the repo root:

```bash
python3.10 -m venv venv
venv/bin/pip install -r requirements.txt
```

`requirements.txt` pins the versions used for the paper. A GPU is not needed.

## Step 3: Opal Kelly environment and the board (spoken commands only)

The KWS server `kws/gscd_hw_server.py` programs the FPGA, plays or captures the audio and reads the recognised
keywords. It runs in a separate Python 3.11 environment with the Opal Kelly API. By default it is `ok-venv/` in the
repo root.

1. Install the FrontPanel SDK 6.1.0 and the udev rules for the board, following the
   [XEM7310-A200 FPGA setup guide](https://github.com/Neuro-inspired-Perception-and-Cognition/XEM7310-A200-FPGA-setup).
2. Create the environment and install the `ok` wheel shipped with the SDK:

   ```bash
   python3.11 -m venv ok-venv
   ok-venv/bin/pip install <FrontPanel-DevKit-6.1.0>/API/Python/ok-6.1.0-cp311-abi3-manylinux_2_35_x86_64.whl
   ok-venv/bin/pip install -r requirements-ok.txt
   ```

3. Connect the XEM7310 by USB. Connect the PC headphone output to the board's audio input with a 3.5 mm cable.
   Nothing else may use the board or the audio output during a run.

The bitstream `bitstreams/kws_voicenas_5cls.bit` (NAS + KWS-GNN, classes up / down / left / right / unknown) is the
exact file used in the paper. The server loads it by itself, so no Vivado is needed. To rebuild it, see the
[NAS-GNN-KWS repository](https://github.com/vision-agh/NAS-GNN-KWS) (branch `VoiceNAS`).

Check the audio path before a long run. The server plays 12 GSCD wavs and prints what it heard:

```bash
ok-venv/bin/python kws/gscd_hw_server.py < written_auto/kws_check_req.jsonl
```

Expect about 6–9 of 12 correct (`"label"` equal to the folder of the wav). If everything is `unknown` or `none`, the
audio does not reach the board. See [Troubleshooting](#troubleshooting).

## Step 4: written commands

The script runs all three visual inputs: 10 + 10 + 12 scenes × 5 trials × 10 commands, about 10–20 min in total.
Before the first run, build the noise-filtered event cache of the monitor recordings with a single job, because
parallel jobs must not build it at the same time:

```bash
venv/bin/python written_auto/run_davis_written_random25.py --trials 1 --batches 1-10 --jobs 1 --p-impossible 0 --out /tmp/cache_warmup
```

Then run all the written experiments:

```bash
written_auto/run_possible_written.sh 5 10 written_auto/results_possible_t5c10
```

The arguments are `TRIALS NCMDS OUT_DIR`. Use a new `OUT_DIR` to keep the stored results, then compare with
[Step 7](#step-7-tables-from-the-stored-results). The written runs reproduce the stored CSV files exactly. Their only
extra column is `locked_end`, added after the stored runs.

## Step 5: spoken commands (GSCD on the FPGA)

These runs need the board and the audio cable ([Step 3](#step-3-opal-kelly-environment-and-the-board-spoken-commands-only)).
They run one after another, in real time, and take about 2.5 h for all three inputs:

```bash
written_auto/run_possible_spoken.sh 5 10 written_auto/results_possible_t5c10_s50_rerun
```

For each command, the script:
1. picks a random GSCD v2 test utterance of the intended word (fixed seed);
2. plays it through the jack into the NAS;
3. applies the word recognised by the KWS-GNN on the FPGA to the attention, even when it is wrong.

The script starts with the 12-wav audio pre-flight and aborts if fewer than 5 are recognised. Settings used in the
paper:
- `KWS_UNKNOWN_SUPPRESS=50`, the default of the script;
- rule v2;
- a KWS error counts as not compliant.

If the default audio output is not the jack (for example HDMI with a monitor attached), choose the sink for this
command only:

```bash
pactl list short sinks
PULSE_SINK=<sink name> written_auto/run_possible_spoken.sh 5 10 written_auto/results_possible_t5c10_s50_rerun
```

## Step 6: live speech into a microphone

Real objects only, same protocol, seeds and scoring as Step 5. Instead of a wav, a person says the word into a
microphone connected to the board's audio input. First check the microphone. Each Enter listens for 2.5 s and prints
the recognised word with the raw scores:

```bash
venv/bin/python written_auto/run_rwo_live_speech.py --mic-test
```

Then record a scenario (1–12). Each trial starts after Enter in the terminal. The attention window shows the next
word in red (`SAY: LEFT`) once the board is listening, then the word heard (green OK / orange wrong):

```bash
venv/bin/python written_auto/run_rwo_live_speech.py 7                  # scenario 7, trials 1-5
venv/bin/python written_auto/run_rwo_live_speech.py 7 --trials 4       # only trial 4
venv/bin/python written_auto/run_rwo_live_speech.py --report           # tables of everything recorded so far
```

Results go to `written_auto/results_live_speech_s50/` (or `--out DIR`). Trials already recorded are skipped unless
`--redo`. `q` in the window aborts a trial: it is moved to `incomplete/` and left out of the tables.

The FPGA is re-programmed right before every word (about 0.9 s). The wire reset between words does not clear the
GRU hidden state nor the graph feature memory of the KWS-GNN, and without re-programming the live words drifted
towards `down` after about 7 words. `--no-reconfig` programs the board once per trial instead.

## Step 7: tables from the stored results

These steps need no hardware or data, only Python 3 with numpy. The commands print markdown tables (mean ± std over
trials, plus a split by KWS outcome):

```bash
python3 written_auto/tables_v2.py  written_auto/results_possible_t5c10           # synthetic + monitor, written
python3 written_auto/tables_v2.py  written_auto/results_possible_t5c10_s50       # synthetic + monitor, GSCD on FPGA
python3 written_auto/tables_rwo.py written_auto/results_possible_t5c10/rwo_written      # real objects, written
python3 written_auto/tables_rwo.py written_auto/results_possible_t5c10_s50/rwo_gscd_hw  # real objects, GSCD
python3 written_auto/tables_rwo.py written_auto/results_live_speech_s50                 # real objects, live speech
```

The same tables are stored next to the results:
- `tables_sim_davis.md`, `tables_rwo_*.md`;
- `results_live_speech_s50/tables_rwo_live.md`;
- the comparison `results_live_speech_s50/compare_live_gscd_vox.md`.

To re-check the scoring of every stored row with an independent re-implementation of the rules (needs `venv/`):

```bash
venv/bin/python written_auto/verify_scoring.py written_auto/results_possible_t5c10/sim_written written_auto/results_live_speech_s50
```

Each CSV file `PP_tTT_bBB.csv` (prefix, trial, scene) has one row per command: intended command, start, expected and
reached object, verdict and the flags of the scoring rules. Spoken runs also write `PP_tTT_bBB_kws.csv`: intended
word, recognised word, KWS confidence and scores, wav file and latency.

## Watching a trial

Replay one trial with written commands in the live attention window (same settings and seeds as the experiment). With
`--compare`, the new CSV is checked against the stored one:

```bash
venv/bin/python written_auto/show_trial.py real 12 1 --compare written_auto/results_possible_t5c10/rwo_written
venv/bin/python written_auto/show_trial.py monitor 4 2 --compare written_auto/results_possible_t5c10/davis_written
venv/bin/python written_auto/show_trial.py sim 1 3 --compare written_auto/results_possible_t5c10/sim_written
```

The arguments are `SET SCENE TRIAL`, where `SET` is `sim`, `monitor` or `real`. Output goes to `written_auto/_check/`.

## Supplementary experiments

| Experiment | Command | Results |
|---|---|---|
| Second, independent seed (real objects, written) | `VA_SEED_SALT=-s2 VA_RULE=v2 VA_KWS_WRONG=all venv/bin/python written_auto/run_rwo_random25.py --trials 5 --p-impossible 0 --out DIR` | `results_possible_t5c10_seed2/` |
| Impossible commands, 4-object real scenes, p = 0 / 0.25 / 0.5 / 0.75 | `written_auto/run_impossible_rwo4.sh`, then `python3 written_auto/tables_impossible.py` | `results_impossible_rwo4/` |
| Microphone recordings (vox-agh) played instead of GSCD, real objects | `VA_VOX_AUDIO=<dir> written_auto/run_rwo_vox.sh` | `results_possible_t5c10_s50_vox/` |

The vox-agh recordings are not public. Their results are stored for reference: compliance 72.5 ± 17.7, KWS accuracy
77.2 %.

## Paths and environment variables

All machine-specific paths are resolved in [`paths.py`](paths.py). Each can be overridden:

| Variable | Default | Content |
|---|---|---|
| `VA_DATA_ROOT` | `paper_data/` | folder with the downloaded data |
| `VA_DAVIS_DIR` | `$VA_DATA_ROOT/Event and Grayscale data - DAVIS/raw/events` | monitor recordings |
| `VA_RWO_DIR` | `$VA_DATA_ROOT/Real World Objects/raw/events` | real-object recordings |
| `VA_GSCD_AUDIO` | `$VA_DATA_ROOT/gsc_v2` | GSCD v2 wavs |
| `VA_GSCD_TEST` | `$VA_GSCD_AUDIO/testing_list.txt` | GSCD v2 test split |
| `VA_OK_PYTHON` | `ok-venv/bin/python` | Python of the Opal Kelly environment |
| `KWS_BITFILE` | `bitstreams/kws_voicenas_5cls.bit` | FPGA bitstream |
| `PULSE_SINK` | system default | audio output used for the wavs (must be the jack wired to the board) |

Experiment settings (set by the scripts; listed for reference):

| Variable | Paper value | Meaning |
|---|---|---|
| `VA_RULE` | `v2` | the start object also counts when the fovea was lost |
| `VA_KWS_WRONG` | `all` | a command the KWS did not recognise correctly is not compliant |
| `VA_NCMDS` | 10 | commands per trial |
| `KWS_UNKNOWN_SUPPRESS` | 50 | subtracted from the `unknown` score before the decision |
| `KWS_CONF_THR` | 200 | below this peak confidence the word is `none` |

The full list of variables is in [`written_auto/README.md`](written_auto/README.md).

## Troubleshooting

- **Pre-flight 0/12, everything `unknown` / `none`.** The wavs are not reaching the board. This happens when the
  default output is HDMI or the volume is muted. Set `PULSE_SINK` to the headphone sink, unmute, and run the
  pre-flight again.
- **`ConfigureFPGA failed` / USB claim error.** Another process (FrontPanel, a second run, a mic test) holds the board.
  Close it.
- **`recording not found`.** `paper_data/` (or `VA_RWO_DIR` / `VA_DAVIS_DIR`) does not point to the downloaded folders.
- **The PC freezes.** Each trial process needs about 1 GB RAM. The written runners use 4 jobs (synthetic) or 2 jobs
  (monitor) at `nice 19`. Lower `--jobs` on a small machine.
- **Live speech recognised much worse than in `--mic-test`.** Speak only when `SAY` is shown: the capture window
  opens then and lasts 2.5 s (`--listen`). A weak microphone signal shows up as scores close to silence in
  `--mic-test`.
