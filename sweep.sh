#!/bin/bash
# Run with:  caffeinate -i bash sweep.sh
# (caffeinate keeps the Mac awake; all output also goes to sweep.log)

run () {
  echo "=== $(date +%H:%M:%S)  python train.py $* ===" | tee -a sweep.log
  python train.py "$@" 2>&1 | tee -a sweep.log
}

# ---- Main grid: 2 losses x 4 latent dims x 3 seeds = 24 runs ----
for pq in "2.0 1.0" "1.0 0.5"; do
  set -- $pq; p=$1; q=$2
  for k in 1 2 4 8; do
    for seed in 0 1 2; do
      run --p $p --q $q --k $k --seed $seed
    done
  done
done

# ---- Controls: 1 seed, k = 2 (expected to fail or behave differently) ----
run --p 2.0 --q 2.0           # only matches means
run --p 1.0 --q 1.5           # q > p, outside the theory's condition
run --p 2.0 --q 0.25          # valid, small q
run --c 0.25                  # too little repulsion -> too narrow
run --c 0.6                   # too much repulsion -> too wide

echo "=== sweep finished $(date +%H:%M:%S) ===" | tee -a sweep.log