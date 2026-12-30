#!/usr/bin/env bash
# BFP8_b 入力の指数範囲と精度．時間の測定には使わない．
set -euo pipefail
cd "${1:?Usage: sweep.sh SNAPSHOT}/run"
. scripts/device_lock.sh
device_lock
mkdir -p ../log
echo $$ > ../accuracy.pid
sha256sum --check --status ../src.sha256
sha256sum --check --status ../binaries.sha256
for phi in 0.5 1 2 4 8; do
  for scheme in I II; do
    for mode in fixed auto; do
      opt=""
      if [ "$scheme" = I ]; then
        exe="ozaki1_bfp8 3520 3520 3520 10 9 1 1"
        if [ "$mode" = auto ]; then opt="OZ_FP64=1"; fi
      else
        exe="ozaki2_bfp8 3520 3520 3520 24 1 1"
        if [ "$mode" = auto ]; then opt="OZ2_FP64=1"; fi
      fi
      f="../log/phi-$phi-$scheme-$mode.log"
      cmd="env OZ_MIN_BITS=1 OZ_PHI=$phi $opt ./src/build/$exe"
      if [[ -e $f ]]; then
          if [[ $(head -1 "$f") != "$cmd" ]] || ! grep -q '^VERIFY,.*,pass$' "$f"; then
              echo "Invalid or stale measurement: $f" >&2
              exit 1
          fi
          continue
      fi
      echo "$cmd" > "$f"
      date -Iseconds >> "$f"
      echo "$f"
      if ! ./scripts/run.sh "$cmd" >> "$f" 2>&1; then
          tail -3 "$f"|cut -c1-175
          exit 1
      fi
      grep -E '^(RESULT|VERIFY),' "$f"
      grep -q '^VERIFY,.*,pass$' "$f"
    done
  done
done
sha256sum --check --status ../src.sha256
sha256sum --check --status ../binaries.sha256
echo "DONE $(date -Iseconds)"
