#!/usr/bin/env bash
# Accuracy on the same 37 input pairs. Use the v3 CPU image and kernel.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$1/run"
mkdir -p ../cpu
echo $$ > ../cpu/run.pid
image=localhost/ttgemm-dgemmref:latest
sha256sum -c --status ../src.sha256
sha256sum -c --status ../sample.sha256
podman image inspect "$image" -f '{{.Id}}' > ../cpu/image.txt
podman run --rm -v "$PWD:/home/user/tt" -v "$here:/code:ro" -v "$PWD/../cpu:/logs" \
   -e OMP_NUM_THREADS=8 -e OPENBLAS_CORETYPE=SkylakeX -e OPENBLAS_NUM_THREADS=8 \
   -w /home/user/tt "$image" bash -ec '
    g++-12 -O3 -std=gnu++20 -ffp-contract=off -march=native -fopenmp -I. -Isrc \
        /code/cpu.cpp -lopenblas -lquadmath -o samplecpu
    sha256sum samplecpu samples.hpp /code/cpu.cpp >/logs/build.sha256
    for sample in 7 8 9 10 11; do
      for case in uniform 0.5 1 2 4 8 cancel bike; do
        case "$case" in
            uniform) input= ;;
            bike) if (( sample>8 )); then continue; fi; input=PAPER_CASE=bike ;;
            cancel) input=PAPER_CASE=cancel ;;
            *) input=OZ_PHI=$case ;;
        esac
        log=/logs/$sample-$case.log
        if [[ -e $log ]]; then grep -q "^CPU," "$log" && continue || exit 1; fi
        echo "$(date -Is) $log"
        env PAPER_SEED=$sample $input taskset -c 0-7 ./samplecpu > "$log"
        grep "^CPU," "$log"
      done
    done'
sha256sum -c --status ../src.sha256
sha256sum -c --status ../sample.sha256
