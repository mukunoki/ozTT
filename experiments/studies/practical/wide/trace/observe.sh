#!/usr/bin/env bash
# Each dump includes C and the two Dot2 reference words. Run the device
# cases serially. Reuse a complete set of dumps only with --scan.
set -euo pipefail
p=studies/practical
t=$p/wide/trace
runs=(extended-19 extended-21 six5-112 six5-120 twosum-120 fine-120 norm-120
      boost-19 boost-21 raised-112 raised-120 zero-112 zero-120)
sha256sum --check --status results/src.sha256 generated/binaries.sha256
if [[ $# == 0 ]]; then
    mkdir -p generated
    d=$(mktemp -d generated/observe.XXXXXXXX)
    echo "Working directory $d" >&2
    cp "$p/host.sh" "$d/"
    for run in "${runs[@]}"; do
        mode=${run%-*}
        b=${run#*-}
        exe=$d/${mode}_bfp8
        if [[ ! -x $exe ]]; then bash "$p/drivers.sh" "$d" "$mode"; fi
        if [[ $mode == extended || $mode == boost ]]; then
            flags=""
            args="$b $((b-1))"
        else
            flags="OZ2_B=$b OZ2_FP64=1 OZ2_PASSES=2"
            args=24
        fi
        echo "$run" >&2
        cmd="env OZ_MIN_BITS=1 OZ_DUMP_C=$d/$run.bin OZ_PHI=8 $flags $exe 14080 14080 14080 $args 1 1"
        bash scripts/run.sh "$cmd" > "$d/$run.log" 2>&1
        grep -E '^CHECKSUM,|^DUMP,' "$d/$run.log"
    done
elif [[ $# == 2 && $1 == --scan ]]; then
    d=$2
else
    echo "Usage: bash $0 [--scan generated/DIR]" >&2
    exit 2
fi
for b in 112 120; do
    cmp "$d/zero-$b.bin" "$d/six5-$b.bin"
done
bash "$d/host.sh" g++-12 -std=gnu++20 -O3 -ffp-contract=off -Isrc \
    "$t/scan.cpp" -o /trial/scan_all -lopenblas -lquadmath
bash "$d/host.sh" env OZ_PHI=8 bash -c 'cd /trial && ./scan_all "$@"' \
    scan "${runs[@]}" > "$d/observed.csv"
sha256sum --check --status results/src.sha256 generated/binaries.sha256
diff -u "$t/observed.csv" "$d/observed.csv"
