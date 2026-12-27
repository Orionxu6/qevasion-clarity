#!/usr/bin/env bash
source ./runtime.sh
step 06_splits python -m study.splits
step 07_views python -m study.linear
