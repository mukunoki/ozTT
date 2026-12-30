#!/usr/bin/env bash
# Offline checks. No GPU, Blackhole, compiler, TeX installation or network access.
set -euo pipefail
cd "$(dirname "$0")/.."
unset PYTHONOPTIMIZE
sha256sum --check --quiet results/src.sha256
python3 -B results/replay.py
for program in check phase/results phase/boundary crt/results crt/joint/results \
    workloads/results robustness/results robustness/manuscript series/results \
    host/results practical/verify practical/wide practical/wide/retune/results conference \
    test_collect practical/test_experiments practical/test_rtx rtx/test_run workloads/test_gpu; do
    echo "Checking $program"
    python3 -B "studies/$program.py"
done
echo 'All offline checks passed.'
