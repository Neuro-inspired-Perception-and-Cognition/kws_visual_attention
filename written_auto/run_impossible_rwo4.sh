#!/bin/bash
# Effect of impossible commands: real objects, 4-object scenes (9-12), WRITTEN commands, 10 trials per scene
# (trials 1-5 with the default seeds + trials 1-5 with VA_SEED_SALT=-s2, i.e. the same seeds as
# results_possible_t5c10 and results_possible_t5c10_seed2), 10 commands per trial, p_impossible = 0 / 0.25 / 0.5 / 0.75.
# p = 0 is re-run only to get the locked_end column (results identical to the stored ones).
# Results: written_auto/results_impossible_rwo4/p<P>/{s1,s2}/ ; tables: written_auto/tables_impossible.py
cd "$(dirname "$0")/.." || exit 1
OUT=written_auto/results_impossible_rwo4
mkdir -p $OUT
export VA_RULE=v2 VA_KWS_WRONG=all VA_NCMDS=10
for P in 0 0.25 0.5 0.75; do
    for S in s1 s2; do
        SALT=""; [ $S = s2 ] && SALT="-s2"
        echo "=== p=$P $S start $(date '+%F %T')" | tee -a $OUT/run_all.log
        VA_SEED_SALT=$SALT venv/bin/python written_auto/run_rwo_random25.py --trials 5 --batches 9-12 --p-impossible $P \
            --out $OUT/p$P/$S > $OUT/p${P}_$S.log 2>&1
        echo "=== p=$P $S end   $(date '+%F %T') rc=$?" | tee -a $OUT/run_all.log
    done
done
