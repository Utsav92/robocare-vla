#!/bin/bash
# success-filtered self-imitation ("expert iteration") for the state-only BC policy. usage: expert_iter.sh FIRST_ROUND LAST_ROUND
cd ~/RoboCare; export PYTHONPATH=.
for r in $(seq $1 $2); do
  prev=checkpoints/vla/bc.pt; [ $r -gt 1 ] && prev=checkpoints/vla/bc_r$((r-1)).pt
  if [ $r -gt 1 ]; then
    for sd in 1 2 3 4 5; do .venv/bin/python scripts/collect_bc.py 40 $((r*100+sd)) results/ei/r${r}_$((r*100+sd)).npz $prev 0.02 > results/ei/r${r}_$sd.log 2>&1 & done; wait
  fi
  .venv/bin/python scripts/merge_demos.py results/ei/all_r$r.npz data_demos.npz $(ls results/ei/r[0-9]_*.npz) > results/ei/merge_r$r.log 2>&1
  .venv/bin/python scripts/train_vla.py results/ei/all_r$r.npz bc checkpoints/vla/bc_r$r.pt 40 > results/ei/train_r$r.log 2>&1
  for sd in 1 2 3 4; do .venv/bin/python scripts/collect_bc.py 25 $((31+sd)) results/ei/eval_r${r}_$sd.npz checkpoints/vla/bc_r$r.pt 0.0 > results/ei/eval_r${r}_$sd.log 2>&1 & done; wait
  echo "round $r eval: $(cat results/ei/eval_r${r}_?.log | grep -c ' OK') / 100" >> results/ei/summary.txt
done
