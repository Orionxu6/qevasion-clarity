#!/usr/bin/env bash
source ./runtime.sh
step 06_splits python -m study.splits
for seed in 42 13 87; do
  for arm in p0 p1 p2; do
    step "pair_""$arm""_s$seed" python -m study.engine single "$seed" --paired "$arm"
  done
done
step fold_lexical python -m study.fold_linear
for fold in 0 1 2 3 4; do
  for arm in p0 p1 p2; do
    step "fold${fold}_$arm" python -m study.engine single 42 --fold "$fold" --paired "$arm"
  done
done
