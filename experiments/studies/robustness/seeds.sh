#!/usr/bin/env bash
# Accuracy only. Run the full 3520^3 matrices. The host performs a fresh Dot2
# check for each execution. No timings from this sweep enter performance tables.
set -euo pipefail
cd "$1/run"
source scripts/device_lock.sh
device_lock
mkdir -p ../seeds
echo $$ > ../seeds/run.pid
check_build() {
    for m in src binaries sample; do sha256sum --check --status "../$m.sha256"; done
}
check_build
for sample in 7 8 9 10 11; do
    for case in uniform 0.5 1 2 4 8 cancel bike; do
        case "$case" in
            uniform) input= ;;
            bike) if ((sample>8)); then continue; fi; input=PAPER_CASE=bike ;;
            cancel) input=PAPER_CASE=cancel ;;
            *) input=OZ_PHI=$case ;;
        esac
        for scheme in I II; do
            if [[ $scheme == I ]]; then
                auto=OZ_FP64=1
                binary="./sample1 3520 3520 3520 10 9 1 1"
            else
                auto=OZ2_FP64=1
                binary="./sample2 3520 3520 3520 24 1 1"
            fi
            for policy in current reuse; do
                if [[ $case == uniform ]]; then auto=; fi
                reuse=
                if [[ $policy == reuse ]]; then
                    if [[ $case == uniform || $sample == 7 ]]; then continue; fi
                    reuse=PAPER_REUSE=1
                fi
                cmd="env OZ_MIN_BITS=1 PAPER_SEED=$sample ${input:+$input }${auto:+$auto }${reuse:+$reuse }$binary"
                log="../seeds/$sample-$case-$scheme-$policy.log"
                if [[ -f $log ]]; then
                    [[ $(head -1 "$log") == "$cmd" ]] && grep -q '^CHECKSUM,' "$log" && grep -q '^CONFIG,' "$log" && continue
                    echo "Incomplete log: $log" >&2
                    exit 1
                fi
                echo "$(date -Is) $log"
                echo "$cmd" > "$log"
                date -Is >> "$log"
                # Even a result below the driver's reporting threshold is data.
                if ! ./scripts/run.sh "$cmd" >> "$log" 2>&1; then
                    if ! grep -q '^VERIFY,.*,fail$' "$log"; then
                        tail -10 "$log" | cut -c1-160
                        exit 1
                    fi
                fi
                grep '^CHECKSUM,' "$log"
                grep -q '^CONFIG,' "$log"
            done
        done
    done
done
check_build
echo "$(date -Is) done"
