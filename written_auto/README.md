# Automated attention-modulation experiments: protocol reference

Step-by-step replication (environments, data, commands, expected results) is in the [root README](../README.md). This
file documents the protocol, the scoring and the files.

All experiments run the **original** experiment script `kws_mod_live_words_new_exp.py`. An automated run is switched
on by the environment variable `VA_MODE`, which the runners in this folder set. The added logic lives in
`auto_experiment.py` (repo root), and every hook in the original script is marked `# CHANGED (random25)` or
`# CHANGED (camera)`. Without `VA_MODE` the script behaves exactly as before: typed commands, live window, original
scoring, results in `results/`. A manual run there **overwrites** the baseline file of the same trial id.

## 1. Experiments

Three visual inputs, written and spoken commands, **only possible commands** (every command has a target object),
**5 trials × 10 commands per scene**:

| Visual input | Scenes | Commands | Runner | Trial-ID prefix | Results |
|---|---|---|---|---|---|
| Synthetic events (IEBCS, `data/*.npy`) | 10 (5 no clutter, 5 clutter) | written / GSCD-HW | `run_written_random25.py` / `run_gscd_hw_random25.py` | `00_` / `10_` | `results_possible_t5c10/sim_written/`, `results_possible_t5c10_s50/sim_gscd_hw/` |
| DAVIS346 pointed at a monitor showing the same stimuli | 10 (5 + 5) | written / GSCD-HW | `run_davis_written_random25.py` / `run_davis_gscd_hw_random25.py` | `01_` / `11_` | `results_possible_t5c10/davis_written/`, `results_possible_t5c10_s50/davis_gscd_hw/` |
| DAVIS346 pointed at real objects | 12 (6 + 6) | written / GSCD-HW | `run_rwo_random25.py` (`--spoken`) | `01_` / `11_` | `results_possible_t5c10/rwo_written/`, `results_possible_t5c10_s50/rwo_gscd_hw/` |
| DAVIS346 pointed at real objects | 12 (6 + 6) | live speech | `run_rwo_live_speech.py` | `11_` | `results_live_speech_s50/` |

GSCD-HW means that utterances of the keyword from the GSCD v2 test split are played into the NAS and classified by
the KWS-GNN on the FPGA. The batch scripts `run_possible_written.sh` and `run_possible_spoken.sh` run all three inputs
with the paper settings.

The runners can also mix in impossible commands (`--p-impossible`). Their default output folders (`results_random25*`)
come from earlier protocols, so always pass `--p-impossible 0 --out DIR` for paper runs, as the `.sh` scripts do.

Files are named `{prefix}_tTT_bBB.csv` (trial TT, scene/batch BB), one row per command. Spoken runs also write
`..._kws.csv`: intended word, recognised word, KWS confidence, raw scores, wav file (`live` for live speech) and
latency.

### Scenes

Synthetic and monitor scenes (`batches.py`; "bg" is the jittering hatch background `*_bg_jitter`):

| batch | scene | batch | scene |
|---|---|---|---|
| 1 | 4 circles / nobg / mono | 2 | 4 circles / bg / mono |
| 3 | 6 circles / nobg / mono | 4 | 6 circles / bg / mono |
| 5 | 6 objects / nobg / mono | 6 | 6 objects / bg / mono |
| 7 | 6 objects / nobg / color | 8 | 6 objects / bg / color |
| 9 | 9 objects / nobg / color | 10 | 9 objects / bg / color |

Real-object scenes (`run_rwo_random25.SCENES`):
- **Objects:** ball, cube, cylinder and cup on a table. Scenes with 2 or 3 objects have them in one row; 4 objects
  form a 2 × 2 grid.
- **Camera:** moved by hand, either a small jitter or a circular motion.
- **Clutter:** a dark cloth, a cable and folds, mostly at the image border. The camera is farther away, so the
  objects are smaller.

| scene | objects | camera | clutter | scene | objects | camera | clutter |
|---|---|---|---|---|---|---|---|
| 1 | 2 | jitter | no | 2 | 2 | jitter | yes |
| 3 | 2 | circular | no | 4 | 2 | circular | yes |
| 5 | 3 | jitter | no | 6 | 3 | jitter | yes |
| 7 | 3 | circular | no | 8 | 3 | circular | yes |
| 9 | 4 | jitter | no | 10 | 4 | jitter | yes |
| 11 | 4 | circular | no | 12 | 4 | circular | yes |

With only possible commands, the 2- and 3-object scenes allow horizontal commands only (one row).

## 2. Protocol

- **Command generation.** Before every command, the possible directions are computed from the *current* attention
  maximum with the same oracle that is used for scoring. One of them is drawn at random. A direction is possible if an
  object lies that way and the commanded axis dominates: `|dy| > |dx|` for up/down, `|dx| > |dy|` for left/right.
  Draws are seeded per scene and trial (`cmd-{batch}-{trial}`), and the seeds are the same for every visual input and
  both kinds of commands.
- **Timing.**
  - Windows are 100 ms of events.
  - The first command comes 1–3 s (10–30 windows, depending on the trial) after the first fixation.
  - The next command comes 0.3–0.8 s after the controller LOCK, or after 3 s without a lock.
- **Spoken commands, GSCD.**
  - The drawn command is the **intended** one. A random GSCD v2 *test-split* utterance of that word (seed
    `gscd-{batch}-{trial}`) is played through the audio jack into the NAS.
  - The **recognised** word is applied to the attention like a typed one, even when it is the wrong direction.
    `unknown` or no detection does not move the fovea.
  - The KWS pipeline is reset before every utterance (wire 0x00), so the word onset is known.
  - Headless spoken runs are paced in real time, so the KWS latency costs the same number of windows as live.
- **KWS decision** (`kws/gscd_hw_server.py`). Take the frame with the highest confidence. Its class is the argmax
  after `KWS_UNKNOWN_SUPPRESS = 50` is subtracted from the `unknown` score. If that peak confidence is
  ≤ `KWS_CONF_THR = 200`, the word is `none`. Capture: 1.5 s per wav.
- **Live speech.**
  - The intended word is shown in the window once the capture is open, and the KWS listens for 2.5 s.
  - The FPGA is re-programmed right before every word (about 0.9 s including a 0.3 s settle). The wire-0x00 reset
    clears the control logic, but not the GRU hidden state (`h_old`) nor the graph feature memory; only programming
    does.
  - `--no-reconfig` programs the board once per trial instead.

## 3. Metrics and scoring

- **Command compliance:** % of correct commands in a trial, mean ± population std over the trials of a group.
- **Lock rate:** % of commands that end with attention on *any* object (`landed_id != 0`, within the snap
  tolerance). It is a landing rate, not the controller's LOCK flag.
- **KWS accuracy** (spoken): % of commands whose recognised word equals the intended one.

Scoring is done by `auto_experiment.score_step`, called from `write_results()`. A command is correct if attention
ends on the nearest object in the commanded direction:
- `object_near()`: footprint distance plus a snap of 2 × the median object radius, clamped to 0.45 × the edge-to-edge
  gap;
- `oracle()`: the nearest centroid with the commanded axis dominating.

Two extra rules apply:

- **Rule 2 (v2, `VA_RULE=v2`).** When the fovea is "lost" (the last command that moved it ended without a lock), the
  start object also counts as correct if it lies that way. The reason is that the logged reference is the attention
  maximum, not the fovea.
- **Rule 3 (spoken, `VA_KWS_WRONG=all`).** A command the KWS did not recognise correctly (`unknown`, none or a wrong
  direction) is **not compliant**.

An impossible command (only with `--p-impossible > 0`) is scored by **rule 1**: compliant unless attention jumps to
*another object*. The CSV column `locked_end` (lock state when the command ended) gives a strict variant.

`verify_scoring.py DIR ...` re-implements these rules independently and checks every stored row.

## 4. Camera specifics

- **Monitor recordings.**
  - 30 s DAVIS346 recordings of the rendered stimuli shown on a monitor: event `.npy` files with fields `t` [µs],
    `x`, `y`, `p`, plus the APS video.
  - Ground truth `stimuli/ground_truth_masks/davis_*` comes from the APS video (`davis_ground_truth.py`: Otsu /
    top-hat threshold, ids in reading order, a homography for the dim tree).
  - The first monitor run builds noise-filtered event caches in `davis_cache/` (175 MB, not in git). Build them with
    a single job first.
- **Real-object recordings.**
  - 30 s, recorded with the dv background-activity filter already applied (500 µs). The runners therefore set
    `VA_NOISE_US=0`, so there is no second filter pass.
  - Ground truth: the masks shipped with the recordings, copied to `stimuli/ground_truth_masks/rwo_*`. The camera
    motion shifts the objects by only 1–3 px on the 173 × 130 grid, so a static mask is enough.
- **Processing** (`VISUAL == 1`, from `kws_mod_cam_words_exp.py`).
  - `r0 = 7`.
  - The first fixation happens only on a window with ≥ 300 raw events and a peak ≥ 2 × the saliency mean.
  - Before the first command, the fovea follows the saliency peak.
  - The grid is fixed to the sensor (173 × 130).
  - Attention and controller parameters are the same for all inputs.

## 5. Variables of `auto_experiment.py` and the KWS server

| Variable | Meaning |
|---|---|
| `VA_MODE` | `random25` switches the automated mode on (set by the runners) |
| `VA_TRIAL`, `VA_BATCH`, `VA_NPY`, `VA_MASK`, `VA_NAMES`, `VA_RESULTS` | trial, scene, event file, ground truth, object names, output folder (set by the runners) |
| `VA_LING` | 0 = written, 1 = spoken commands |
| `VA_VIS` | 0 = synthetic events, 1 = camera recording |
| `VA_NCMDS` | commands per trial (10) |
| `VA_P_IMPOSSIBLE` | probability of drawing an impossible command (0 in the paper runs) |
| `VA_RULE`, `VA_KWS_WRONG` | scoring rules (`v2`, `all`); `either` / `off` restore earlier rules |
| `VA_INIT` | windows before the first command |
| `VA_TIMEOUT` | windows without a lock before the next command (30) |
| `VA_REACT` | windows after a lock before the next command (`3,8`) |
| `VA_SEED_SALT` | text appended to every seed for an independent, still reproducible draw (`-s2` in `results_possible_t5c10_seed2`) |
| `VA_NOISE_US` | camera noise filter (500 µs; 0 = off) |
| `VA_SPEECH`, `VA_LISTEN_S` | `live` = show the word and listen `VA_LISTEN_S` s (2.5) instead of playing a wav |
| `VA_GUI`, `VA_RECORD`, `VA_BANNER` | live window, `.mp4` recording, banner text |
| `KWS_UNKNOWN_SUPPRESS`, `KWS_CONF_THR`, `KWS_CAPTURE_S` | KWS decision (50, 200, 1.5 s) |
| `KWS_RECONFIG_EACH`, `KWS_CFG_SETTLE_S` | re-program the FPGA for every word (live speech: 1), settle time after programming (0.3 s) |

The data, environment and bitstream paths are in `../paths.py` (see the root README).

## 6. Files

| File | Role |
|---|---|
| `../kws_mod_live_words_new_exp.py` | the original experiment script, with commented `CHANGED` hooks for automated runs |
| `../auto_experiment.py` | automated runs: command generator, spoken commands through the KWS server, live-speech overlay, scoring rules, camera processing |
| `../paths.py` | data / environment / bitstream locations, overridable by environment variables |
| `../kws/gscd_hw_server.py` | KWS-on-FPGA server (Opal Kelly env): program, reset, arm, play wav (or `{"listen": s}` for live speech), read frames, peak-confidence decision |
| `batches.py` | synthetic / monitor batch: `.npy`, mask, object names |
| `run_written_random25.py`, `run_gscd_hw_random25.py`, `run_davis_written_random25.py`, `run_davis_gscd_hw_random25.py`, `run_rwo_random25.py` | runners for one input |
| `run_possible_written.sh`, `run_possible_spoken.sh` | all three inputs, paper settings |
| `run_rwo_live_speech.py` | real objects with live speech, word to say shown in the window, `--mic-test` |
| `run_impossible_rwo4.sh`, `tables_impossible.py` | supplementary: impossible commands on the 4-object real scenes |
| `run_rwo_vox.sh`, `vox_agh_udlr_all.txt`, `vox_check_req.jsonl` | supplementary: vox-agh microphone recordings instead of GSCD (data not public) |
| `kws_check_req.jsonl` | 12 GSCD wavs for the audio pre-flight |
| `tables_v2.py`, `tables_rwo.py` | result tables (synthetic + monitor; real objects per scene and factor) |
| `show_trial.py` | replay one trial with the live window |
| `verify_scoring.py` | independent re-implementation of the scoring, checks every stored row |
| `davis_ground_truth.py` | ground-truth masks for the monitor recordings |

## 7. What changed in pre-existing code

- `kws_mod_live_words_new_exp.py`: hooks only, each marked `CHANGED`. Everything a manual session does is
  untouched. The hooks:
  - import of `auto_experiment`;
  - the EXPERIMENT block is overridden from the environment in automated runs;
  - `r0 = 7` for the camera;
  - headless flags;
  - `AX.Commander` replaces the stdin thread;
  - camera noise filter, sensor grid and raw event counts;
  - logging of intended and recognised words;
  - scoring in `write_results()` (`AX.score_step`), with per-step flag columns;
  - camera fixation gate;
  - `commander.feed(...)` once per window;
  - drawing only when `SHOW`; for live speech, `commander.overlay` adds the word to say;
  - real-time pacing of spoken runs and shutdown of the KWS server.
- New files: `auto_experiment.py`, `paths.py`, `kws/gscd_hw_server.py`, this folder, and the masks
  `stimuli/ground_truth_masks/davis_*` and `rwo_*`.
