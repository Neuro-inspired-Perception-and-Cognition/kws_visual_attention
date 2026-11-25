### GSCD-HW, possible commands only, 5 trials x 10 commands: KWS_UNKNOWN_SUPPRESS 35 vs 50
(S=35: results_possible_t5c10, S=50: results_possible_t5c10_s50; same seeds, i.e. the same utterances.)

KWS outcome per step (all 1600 steps: synthetic 500, monitor 500, real objects 600):

| S | heard correctly | not recognised (unknown / no output) | wrong direction |
|---|---|---|---|
| 35 | 1173 (73.3 %) | 344 (21.5 %) | 83 (5.2 %) |
| 50 | 1251 (78.2 %) | 223 (13.9 %) | 126 (7.9 %) |

Synthetic + monitor only: unknown 163 -> 79, no output 49 -> 55.

Compliance / lock rate / KWS acc (mean over trials):

| input | group | S=35 C | S=50 C | S=35 L | S=50 L | S=35 KWS | S=50 KWS | heard correctly: S=35 / S=50 |
|---|---|---|---|---|---|---|---|---|
| synthetic | no clutter | 72.4 | 80.0 | 98.8 | 99.2 | 72.8 | 80.4 | 99.5 / 99.5 % |
| synthetic | clutter | 15.6 | 16.4 | 40.8 | 36.4 | 74.0 | 77.6 | 21.1 / 21.1 % |
| monitor | no clutter | 77.6 | 83.6 | 99.6 | 98.4 | 79.6 | 84.4 | 97.5 / 99.1 % |
| monitor | clutter | 42.4 | 49.6 | 73.2 | 74.0 | 68.0 | 79.2 | 62.4 / 62.6 % |
| real | no clutter | 69.7 | 74.3 | 99.0 | 98.3 | 71.3 | 76.3 | 97.7 / 97.4 % |
| real | clutter | 67.3 | 64.3 | 90.0 | 82.0 | 74.3 | 72.7 | 90.6 / 88.5 % |
| real | all | 68.5 | 69.3 | 94.5 | 90.2 | 72.8 | 74.5 | 94.1 / 93.1 % |
