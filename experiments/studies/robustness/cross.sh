#!/usr/bin/env bash
# Hold out each sample from each of the other 4 plans at phi=4,8.
# The original seed-7 direction is already in seeds.sh. Reverse the bike pair too.
set -euo pipefail
root=$(realpath "$1")
here=$(cd "$(dirname "$0")" && pwd)
cd "$root/run"
source scripts/device_lock.sh
device_lock
echo $$ > ../cross.pid
if [[ ! -d ../cross ]]; then
    mkdir ../cross
    cp ../{src.sha256,binaries.sha256,bike.zip} ../cross/
    mkdir ../cross/run
    cp -a scripts tools src generated ../cross/run/
fi
bash "$here/build.sh" "$root/cross" --cross > "$root/cross/build.log" 2>&1
cd "$root/cross/run"
mkdir -p ../seeds
for case in 4 8 bike; do
    for from in 8 9 10 11; do
        for to in 7 8 9 10 11; do
            [[ $from != "$to" ]] || continue
            if [[ $case == bike ]]; then
                [[ $from == 8 && $to == 7 ]] || continue
                input=PAPER_CASE=bike
            else
                input=OZ_PHI=$case
            fi
            for scheme in I II; do
                if [[ $scheme == I ]]; then
                    exe="OZ_FP64=1 ./sample1 3520 3520 3520 10 9 1 1"
                else
                    exe="OZ2_FP64=1 ./sample2 3520 3520 3520 24 1 1"
                fi
                cmd="env OZ_MIN_BITS=1 PAPER_SEED=$to $input PAPER_REUSE=$from $exe"
                log="../seeds/$to-$case-$scheme-reuse$from.log"
                if [[ -f $log ]]; then
                    [[ $(head -1 "$log") == "$cmd" ]] && grep -q '^CHECKSUM,' "$log" && grep -q '^CONFIG,' "$log" && continue
                    exit 1
                fi
                echo "$(date -Is) $log"
                echo "$cmd" > "$log"
                date -Is >> "$log"
                if ! ./scripts/run.sh "$cmd" >>"$log" 2>&1; then
                    grep -q '^VERIFY,.*,fail$' "$log" || { tail -8 "$log" | cut -c1-170; exit 1; }
                fi
                grep '^CHECKSUM,' "$log"
                grep -q '^CONFIG,' "$log"
            done
        done
    done
done
for m in src binaries sample; do sha256sum --check --status "../$m.sha256"; done
echo "$(date -Is) done"
