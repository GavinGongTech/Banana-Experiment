#!/bin/bash
# Circle experiment. Run with:  caffeinate -i bash sweep_circle.sh
# (caffeinate keeps the Mac awake; all output also goes to sweep_circle.log)

run () {
  echo "=== $(date +%H:%M:%S)  python $* ===" | tee -a sweep_circle.log
  python "$@" 2>&1 | tee -a sweep_circle.log
}

# ---- Main grid: 2 proper losses x 7 reference dimensions x 3 seeds = 42 runs ----
for pq in "2.0 1.0" "1.0 0.5"; do
  set -- $pq; p=$1; q=$2
  for k in 1 2 4 8 16 32 64; do
    for seed in 0 1 2; do
      run train.py --target circle --steps 20000 --p $p --q $q --k $k --seed $seed
    done
  done
done

# ---- Non-proper losses: 4 controls x 2 reference dimensions x 3 seeds = 24 runs ----
for k in 1 8; do
  for seed in 0 1 2; do
    run train.py --target circle --steps 20000 --k $k --seed $seed --c 0.25           # too little repulsion
    run train.py --target circle --steps 20000 --k $k --seed $seed --c 0.6            # too much repulsion
    run train.py --target circle --steps 20000 --k $k --seed $seed --p 2.0 --q 2.0    # only matches the mean
    run train.py --target circle --steps 20000 --k $k --seed $seed --p 1.0 --q 1.5    # q > p
  done
done

# ---- Evaluation: summary tables + curves, then diagnostics for every circle run ----
run evaluate.py
for d in results/circle_*/; do
  run evaluate.py --diagnose "$d"
done
run evaluate.py --compare "results/circle_*"

echo "=== circle sweep finished $(date +%H:%M:%S) ===" | tee -a sweep_circle.log