
### 1 synthetic + written: no results in results_possible_t5c10_s50/sim_written

### 2 synthetic + GSCD-HW (rule v2)

| batch | scene | n | compliance | lock rate | compl. possible | compl. impossible | % impossible | KWS acc |
|---|---|---|---|---|---|---|---|---|
| 1 | 4 circles/nobg/mono | 5 |  84.0 ± 13.6 | 100.0 ±  0.0 |  84.0 ± 13.6 | – |   0.0 ±  0.0 |  84.0 ± 13.6 |
| 2 | 4 circles/bg/mono | 5 |  18.0 ± 14.7 |  28.0 ± 16.0 |  18.0 ± 14.7 | – |   0.0 ±  0.0 |  84.0 ±  8.0 |
| 3 | 6 circles/nobg/mono | 5 |  84.0 ±  8.0 | 100.0 ±  0.0 |  84.0 ±  8.0 | – |   0.0 ±  0.0 |  84.0 ±  8.0 |
| 4 | 6 circles/bg/mono | 5 |   4.0 ±  4.9 |  28.0 ± 11.7 |   4.0 ±  4.9 | – |   0.0 ±  0.0 |  74.0 ± 20.6 |
| 5 | 6 objects/nobg/mono | 5 |  78.0 ±  7.5 | 100.0 ±  0.0 |  78.0 ±  7.5 | – |   0.0 ±  0.0 |  78.0 ±  7.5 |
| 6 | 6 objects/bg/mono | 5 |  22.0 ±  9.8 |  36.0 ± 16.2 |  22.4 ±  9.7 |   0.0 ±  0.0 |   2.0 ±  4.0 |  78.0 ± 14.7 |
| 7 | 6 objects/nobg/color | 5 |  74.0 ± 10.2 | 100.0 ±  0.0 |  74.0 ± 10.2 | – |   0.0 ±  0.0 |  74.0 ± 10.2 |
| 8 | 6 objects/bg/color | 5 |  20.0 ±  6.3 |  44.0 ± 15.0 |  20.0 ±  6.3 | – |   0.0 ±  0.0 |  78.0 ±  7.5 |
| 9 | 9 objects/nobg/color | 5 |  80.0 ±  8.9 |  96.0 ±  4.9 |  80.0 ±  8.9 | – |   0.0 ±  0.0 |  82.0 ±  9.8 |
| 10 | 9 objects/bg/color | 5 |  18.0 ±  7.5 |  46.0 ± 17.4 |  18.0 ±  7.5 | – |   0.0 ±  0.0 |  74.0 ± 15.0 |
| **no clutter** | | 25 |  80.0 ± 10.6 |  99.2 ±  2.7 |  80.0 ± 10.6 | – |   0.0 ±  0.0 |  80.4 ± 10.8 |
| **clutter** | | 25 |  16.4 ± 11.3 |  36.4 ± 17.2 |  16.5 ± 11.3 |   0.0 ±  0.0 |   0.4 ±  2.0 |  77.6 ± 14.5 |
| **all** | | 50 |  48.2 ± 33.6 |  67.8 ± 33.7 |  48.2 ± 33.6 |   0.0 ±  0.0 |   0.2 ±  1.4 |  79.0 ± 12.8 |

Compliance by KWS outcome (steps pooled):

| group | command | heard correctly | not recognised | wrong direction |
|---|---|---|---|---|
| no clutter | possible |  99.5 % (n=201) |   0.0 % (n=39) |   0.0 % (n=10) |
| no clutter | impossible | – (n=0) | – (n=0) | – (n=0) |
| no clutter | all |  99.5 % (n=201) |   0.0 % (n=39) |   0.0 % (n=10) |
| clutter | possible |  21.1 % (n=194) |   0.0 % (n=38) |   0.0 % (n=17) |
| clutter | impossible | – (n=0) |   0.0 % (n=1) | – (n=0) |
| clutter | all |  21.1 % (n=194) |   0.0 % (n=39) |   0.0 % (n=17) |
| all | possible |  61.0 % (n=395) |   0.0 % (n=77) |   0.0 % (n=27) |
| all | impossible | – (n=0) |   0.0 % (n=1) | – (n=0) |
| all | all |  61.0 % (n=395) |   0.0 % (n=78) |   0.0 % (n=27) |

KWS output per intended word (steps):

| intended | up | down | left | right | unknown | none | acc |
|---|---|---|---|---|---|---|---|
| up | 83 | 2 | 0 | 1 | 8 | 9 | 80.6 % |
| down | 1 | 100 | 3 | 0 | 16 | 1 | 82.6 % |
| left | 2 | 3 | 117 | 3 | 14 | 7 | 80.1 % |
| right | 1 | 4 | 7 | 95 | 17 | 6 | 73.1 % |

### 3 DAVIS + written: no results in results_possible_t5c10_s50/davis_written

### 4 DAVIS + GSCD-HW (rule v2)

| batch | scene | n | compliance | lock rate | compl. possible | compl. impossible | % impossible | KWS acc |
|---|---|---|---|---|---|---|---|---|
| 1 | 4 circles/nobg/mono | 5 |  82.0 ±  7.5 | 100.0 ±  0.0 |  85.1 ±  8.7 |  33.3 ± 47.1 |   6.0 ±  4.9 |  82.0 ±  7.5 |
| 2 | 4 circles/bg/mono | 5 |  28.0 ±  9.8 |  52.0 ± 17.2 |  28.7 ± 10.0 |   0.0 ±  0.0 |   2.0 ±  4.0 |  70.0 ± 12.6 |
| 3 | 6 circles/nobg/mono | 5 |  78.0 ±  9.8 | 100.0 ±  0.0 |  77.6 ±  9.7 | 100.0 ±  0.0 |   2.0 ±  4.0 |  80.0 ± 11.0 |
| 4 | 6 circles/bg/mono | 5 |  42.0 ± 19.4 |  66.0 ± 21.5 |  42.0 ± 19.4 | – |   0.0 ±  0.0 |  80.0 ± 14.1 |
| 5 | 6 objects/nobg/mono | 5 |  84.0 ±  8.0 | 100.0 ±  0.0 |  84.0 ±  8.0 | – |   0.0 ±  0.0 |  84.0 ±  8.0 |
| 6 | 6 objects/bg/mono | 5 |  60.0 ± 23.7 |  88.0 ±  4.0 |  59.8 ± 23.4 | 100.0 ±  0.0 |   2.0 ±  4.0 |  80.0 ±  8.9 |
| 7 | 6 objects/nobg/color | 5 |  90.0 ±  8.9 | 100.0 ±  0.0 |  90.0 ±  8.9 | – |   0.0 ±  0.0 |  90.0 ±  8.9 |
| 8 | 6 objects/bg/color | 5 |  54.0 ±  8.0 |  80.0 ±  6.3 |  55.3 ±  9.3 |   0.0 ±  0.0 |   2.0 ±  4.0 |  84.0 ±  4.9 |
| 9 | 9 objects/nobg/color | 5 |  84.0 ± 12.0 |  92.0 ± 11.7 |  84.9 ± 11.5 |  66.7 ± 47.1 |   6.0 ±  4.9 |  86.0 ± 10.2 |
| 10 | 9 objects/bg/color | 5 |  64.0 ± 13.6 |  84.0 ± 10.2 |  64.0 ± 13.6 | – |   0.0 ±  0.0 |  82.0 ± 14.7 |
| **no clutter** | | 25 |  83.6 ± 10.2 |  98.4 ±  6.1 |  84.3 ± 10.3 |  57.1 ± 49.5 |   2.8 ±  4.5 |  84.4 ±  9.8 |
| **clutter** | | 25 |  49.6 ± 20.7 |  74.0 ± 19.0 |  50.0 ± 20.7 |  33.3 ± 47.1 |   1.2 ±  3.2 |  79.2 ± 12.6 |
| **all** | | 50 |  66.6 ± 23.5 |  86.2 ± 18.6 |  67.1 ± 23.7 |  50.0 ± 50.0 |   2.0 ±  4.0 |  81.8 ± 11.6 |

Compliance by KWS outcome (steps pooled):

| group | command | heard correctly | not recognised | wrong direction |
|---|---|---|---|---|
| no clutter | possible |  99.0 % (n=207) |   0.0 % (n=23) |   0.0 % (n=13) |
| no clutter | impossible | 100.0 % (n=4) |   0.0 % (n=2) |   0.0 % (n=1) |
| no clutter | all |  99.1 % (n=211) |   0.0 % (n=25) |   0.0 % (n=14) |
| clutter | possible |  62.8 % (n=196) |   0.0 % (n=30) |   0.0 % (n=21) |
| clutter | impossible |  50.0 % (n=2) |   0.0 % (n=1) | – (n=0) |
| clutter | all |  62.6 % (n=198) |   0.0 % (n=31) |   0.0 % (n=21) |
| all | possible |  81.4 % (n=403) |   0.0 % (n=53) |   0.0 % (n=34) |
| all | impossible |  83.3 % (n=6) |   0.0 % (n=3) |   0.0 % (n=1) |
| all | all |  81.4 % (n=409) |   0.0 % (n=56) |   0.0 % (n=35) |

KWS output per intended word (steps):

| intended | up | down | left | right | unknown | none | acc |
|---|---|---|---|---|---|---|---|
| up | 113 | 2 | 1 | 2 | 6 | 9 | 85.0 % |
| down | 0 | 91 | 0 | 0 | 3 | 4 | 92.9 % |
| left | 1 | 9 | 109 | 4 | 4 | 8 | 80.7 % |
| right | 4 | 5 | 7 | 96 | 11 | 11 | 71.6 % |

### Summary (mean ± std over trials)

| experiment | group | n | compliance | lock rate | compl. possible | compl. impossible | KWS acc |
|---|---|---|---|---|---|---|---|
| 2 synthetic + GSCD-HW | no clutter | 25 |  80.0 ± 10.6 |  99.2 ±  2.7 |  80.0 ± 10.6 | – |  80.4 ± 10.8 |
| 2 synthetic + GSCD-HW | clutter | 25 |  16.4 ± 11.3 |  36.4 ± 17.2 |  16.5 ± 11.3 |   0.0 ±  0.0 |  77.6 ± 14.5 |
| 2 synthetic + GSCD-HW | all | 50 |  48.2 ± 33.6 |  67.8 ± 33.7 |  48.2 ± 33.6 |   0.0 ±  0.0 |  79.0 ± 12.8 |
| 4 DAVIS + GSCD-HW | no clutter | 25 |  83.6 ± 10.2 |  98.4 ±  6.1 |  84.3 ± 10.3 |  57.1 ± 49.5 |  84.4 ±  9.8 |
| 4 DAVIS + GSCD-HW | clutter | 25 |  49.6 ± 20.7 |  74.0 ± 19.0 |  50.0 ± 20.7 |  33.3 ± 47.1 |  79.2 ± 12.6 |
| 4 DAVIS + GSCD-HW | all | 50 |  66.6 ± 23.5 |  86.2 ± 18.6 |  67.1 ± 23.7 |  50.0 ± 50.0 |  81.8 ± 11.6 |
