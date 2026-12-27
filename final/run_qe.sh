#!/usr/bin/env bash
source ./runtime.sh
for mode in single weighted fine dual hier answer first chunk repeat; do
    for seed in 42 13 87; do
        step "qe_""$mode""_s$seed" python -m study.engine "$mode" "$seed"
    done
done
