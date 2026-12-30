#!/usr/bin/env bash
# Use in a directory containing cpu or gpu, study1/2 and bike.txt.
set -euo pipefail
mode=${1:?cpu, gpu or plan}
mkdir -p log
run() {
    local tag=$1
    shift
    if [[ -e log/$tag.ok ]]; then return; fi
    echo "$(date -Iseconds) $tag"
    printf '%q ' "$@" >"log/$tag.log"; echo >>"log/$tag.log"
    "$@" >>"log/$tag.log" 2>&1 || { tail -n 6 "log/$tag.log"; exit 1; }
    grep -E '^(BASELINE,|HOST,iter=3)' "log/$tag.log"
    echo "$tag.log" >"log/$tag.ok"
}
for case in 0.5 1 2 4 8 bike cancel; do
    if [[ $case == bike || $case == cancel ]]; then
        cond=("PAPER_CASE=$case")
    else
        cond=("OZ_PHI=$case")
    fi
    case "$mode" in
        plan)
            run "plan-I-$case" env "${cond[@]}" PAPER_PLAN_ONLY=1 OZ_NOVERIFY=1 OZ_FP64=1 ./study1 3520 3520 3520 10 9 1 3
            run "plan-II-$case" env "${cond[@]}" PAPER_PLAN_ONLY=1 OZ_NOVERIFY=1 OZ2_FP64=1 ./study2 3520 3520 3520 24 1 3
            ;;
        cpu|gpu) run "$mode-3520-$case" env "${cond[@]}" "./$mode" 3520 ;;
        *) exit 2 ;;
    esac
done
if [[ $mode != plan ]]; then
    for n in 3520 7040 14080; do
        run "$mode-$n-uniform" "./$mode" "$n"
    done
fi
