# GSCD-HW vs Spoken (live mic), KWS_UNKNOWN_SUPPRESS=50, possible commands, 5 trials x 10, rule v2 (mean ± std over trials)
Sources: results_possible_t5c10_s50/tables_sim_davis.md, results_possible_t5c10_s50/tables_rwo_gscd_hw.md,
results_live_speech_s50 (tables_rwo.py). Spoken was recorded on real objects only.

| setup | scene | GSCD compliance | GSCD lock rate | Spoken compliance |
|---|---|---|---|---|
| Synthetic | no clutter | 80.0 ± 10.6 | 99.2 ± 2.7 | – |
| Synthetic | clutter | 16.4 ± 11.3 | 36.4 ± 17.2 | – |
| Synthetic | all | 48.2 ± 33.6 | 67.8 ± 33.7 | – |
| Monitor | no clutter | 83.6 ± 10.2 | 98.4 ± 6.1 | – |
| Monitor | clutter | 49.6 ± 20.7 | 74.0 ± 19.0 | – |
| Monitor | all | 66.6 ± 23.5 | 86.2 ± 18.6 | – |
| Real | 1: 2 obj/jitter/no clutter | 72.0 ± 11.7 | 100.0 ± 0.0 | 76.0 ± 16.2 |
| Real | 2: 2 obj/jitter/clutter | 70.0 ± 14.1 | 90.0 ± 8.9 | 82.0 ± 9.8 |
| Real | 3: 2 obj/circular/no clutter | 78.0 ± 11.7 | 100.0 ± 0.0 | 82.0 ± 13.3 |
| Real | 4: 2 obj/circular/clutter | 68.0 ± 7.5 | 82.0 ± 9.8 | 80.0 ± 11.0 |
| Real | 5: 3 obj/jitter/no clutter | 74.0 ± 13.6 | 98.0 ± 4.0 | 78.0 ± 7.5 |
| Real | 6: 3 obj/jitter/clutter | 78.0 ± 9.8 | 94.0 ± 8.0 | 86.0 ± 10.2 |
| Real | 7: 3 obj/circular/no clutter | 72.0 ± 7.5 | 96.0 ± 4.9 | 90.0 ± 11.0 |
| Real | 8: 3 obj/circular/clutter | 64.0 ± 16.2 | 78.0 ± 11.7 | 82.0 ± 7.5 |
| Real | 9: 4 obj/jitter/no clutter | 78.0 ± 14.7 | 98.0 ± 4.0 | 76.0 ± 10.2 |
| Real | 10: 4 obj/jitter/clutter | 54.0 ± 13.6 | 76.0 ± 18.5 | 58.0 ± 23.2 |
| Real | 11: 4 obj/circular/no clutter | 72.0 ± 16.0 | 98.0 ± 4.0 | 80.0 ± 8.9 |
| Real | 12: 4 obj/circular/clutter | 52.0 ± 13.3 | 72.0 ± 13.3 | 70.0 ± 21.0 |
| Real | no clutter | 74.3 ± 13.1 | 98.3 ± 3.7 | 80.3 ± 12.5 |
| Real | clutter | 64.3 ± 15.6 | 82.0 ± 14.5 | 76.3 ± 17.8 |
| Real | all | 69.3 ± 15.3 | 90.2 ± 13.4 | 78.3 ± 15.5 |
