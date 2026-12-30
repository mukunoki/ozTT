# Repeating the experiments

Start at the research directory (`ozTT/experiments/`) after [building the drivers](installation.md).
Use Bash with `set -euo pipefail` so a failed command stops the run. The
[offline checks](reproducibility.md) are much faster if the goal is to inspect
published values. The commands below generate new local measurements and can
take hours. Keep a dedicated card idle between jobs and allow space for large
FP64 matrices and references.

## Format sweep and exponent range

```bash
d=$(bash scripts/snapshot.sh)
echo "$d"
bash studies/measure.sh "$d"
bash studies/replicates.sh "$d"
bash studies/sweep.sh "$d"
python3 -B studies/collect.py "$d"
```

The snapshot freezes the input source, launch scripts and local executables.
Keep its printed path to resume a run. The 48 uniform cases use the
[route table](../scripts/routes.tsv) at orders 3,520, 7,040 and 14,080.
For each case the runner records up to three attempts. A `.ok` file identifies
the accepted log. A timed run must pass the whole-operation checks and the
clock stability test (absolute drift at most 2%). The largest order also
requires stable GEMM timing. The runner waits for the Blackhole temperature
to fall to at most 60 °C before a timed run.

The repeat script measures scheme II BFP8_b at order 14,080 three more times.
The first two omit the host reference. The third checks the output. The
exponent sweep compares fixed and adaptive settings at five exponent spreads.
The collector saves `measurements.csv` and `exponent.csv` in `$d/rebuilt/`.
The repository's reference tables stay unchanged.

## Hardware limits, phase times and reconstruction

Use the same snapshot for the following independent measurements.

```bash
python3 -B studies/phase/boundary.py --run
for path in II I FP8; do bash studies/phase/repeat.sh "$d" "$path"; done
bash studies/crt/run.sh "$d" all
```

[Boundary results](../studies/phase/boundary.txt) record the integer
dot-product tests. The [phase](../studies/phase/) and
[CRT](../studies/crt/) directories contain their own recorded timing
tables. To reproduce the implementation ablations with held-out samples,
use a separate snapshot and the [CPU image](installation.md).

```bash
d=$(bash scripts/snapshot.sh)
w=studies/robustness
bash "$w/ablate.sh" "$d" 1
bash "$w/build.sh" "$d"
bash "$w/seeds.sh" "$d"
bash "$w/cross.sh" "$d"
bash "$w/ablate.sh" "$d" 2
bash "$w/ablate.sh" "$d" 3
bash "$w/cpu.sh" "$d"
```

The ablation logs are in `$d/ablation/`. The `--write` modes of the
table generators update reference files. Use them only in a disposable
copy if you intend to regenerate the paper inputs.

## Structured inputs and CPU comparisons

These steps require the CPU image. The preparation scripts download the
[UCI Bike Sharing dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)
and verify the archive digest. Different driver variants use separate directories.

```bash
d=$(bash scripts/snapshot.sh)
w=studies/workloads
for group in extended matched; do
    mkdir "$d/$group"
    cp -a "$d/run" "$d/$group/run"
    cp "$d/src.sha256" "$d/binaries.sha256" "$d/$group/"
done
bash "$w/build.sh" "$d/extended/run" --structured-only
bash "$w/build.sh" "$d/matched/run"
bash "$w/sweep.sh" "$d"
bash "$w/structured.sh" "$d/extended"
bash "$w/positive.sh" "$d/matched"
bash "$w/host.sh" "$d/extended/run"
python3 -B "$w/results.py" --raw "$d" --write --output "$d/summary"
```

The host series also uses the [UCI household power consumption dataset](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption).
Run the following in order. The held-out host test reuses the series drivers.

```bash
d=$(bash scripts/snapshot.sh)
w=studies/series
bash studies/workloads/build.sh "$d/run"
bash "$w/build.sh" "$d"
bash "$w/large.sh" "$d"
bash "$w/large_host.sh" "$d"
bash "$w/run.sh" "$d"
python3 -B "$w/results.py" --raw "$d" --export "$d/tables"
h=studies/host
bash "$h/build.sh" "$d"
bash "$h/run.sh" "$d"
bash "$h/holdout.sh" "$d"
bash "$h/paired.sh" "$d"
bash "$h/fixed.sh" "$d"
python3 -B "$h/results.py" --raw "$d" --export "$d/host-tables"
```

Host-to-host measurements start with row-major FP64 inputs in host memory
and end with the returned FP64 product. The paired experiment changes
whether the scheme II plan is recomputed or reused.

## Entrywise accuracy

Use relative paths under `generated/` for these instrumented drivers. They
rebuild copies of the necessary source files and require the CPU image.

```bash
p=studies/practical
d=$(mktemp -d generated/practical.XXXXXXXX)
bash "$p/build.sh" "$d"
bash "$p/drivers.sh" "$d" extended
python3 -B "$p/measure.py" "$d" tune
python3 -B "$p/collect.py" "$d" --plan
python3 -B "$p/measure.py" "$d" test
python3 -B "$p/measure.py" "$d" wide
bash "$p/extended.sh" "$d" 7-8-13 7-8-17 7-8-19 7-8-20 7-8-21 7-0-9 7-4-14 \
    23-8-19 24-8-19 23-8-21 24-8-21 23-4-14 24-4-14
python3 -B "$p/measure.py" "$d" time
python3 -B "$p/collect.py" "$d"
python3 -B "$p/verify.py" "$d"
```

For the wider exponent cases, use a fresh directory.

```bash
p=studies/practical
d=$(mktemp -d generated/wide.XXXXXXXX)
bash "$p/build.sh" "$d" wide
bash "$p/wide/replay.sh" "$d"
python3 -B "$p/wide.py" --run "$d"
python3 -B "$p/wide.py" --verify "$d/records"
```

The supplementary [retuning experiment](../studies/practical/wide/retune/)
also supplies standalone drivers. To build and exercise two of them, run

```bash
p=studies/practical/wide/retune
d=$(mktemp -d generated/standalone.XXXXXXXX)
bash "$p/build.sh" "$d"
bash scripts/run.sh "env OZ_PHI=8 $d/wide1_bfp8 14080 14080 14080 21 20 1 1"
bash scripts/run.sh "env OZ_PHI=8 OZ2_B=120 OZ2_FP64=1 OZ2_PASSES=2 $d/raised_bfp8 14080 14080 14080 24 1 1"
```

## NVIDIA comparisons

Run on a CUDA host with a Git checkout of this repository. The reference
machine used an RTX PRO 6000 Blackwell Workstation Edition. The native
cuBLAS and GEMMul8 builds used CUDA 13.2. Select the toolkit location and
card for the machine under test. The scripts pin the GEMMul8 revision.

```bash
cuda=/usr/local/cuda
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8
mkdir -p generated
d=$(mktemp -d "$PWD/generated/gpu.XXXXXXXX")
h=studies/rtx
git clone https://github.com/RIKEN-RCCS/GEMMul8.git "$d/GEMMul8"
git -C "$d/GEMMul8" checkout --detach a94ac1c3d3b0d0e03d9613be2689a93a4c8c9239
bash "$h/build.sh" "$cuda" "$d/native" native
bash "$h/build.sh" "$cuda" "$d/gemmul8" gemmul8 "$d/GEMMul8"
python3 -B "$h/run.py" measure "$d/native"
python3 -B "$h/run.py" measure "$d/gemmul8"
python3 -B "$h/run.py" collect "$d/summary.csv" "$d/native/results" "$d/gemmul8/results"
```

For Oz-FP4, keep the variables above. The reference environment used
PyTorch 2.11.0+cu130 and Triton 3.6.0. The driver checks the inputs against
the same operands used for the other GPU measurements.

```bash
git clone https://github.com/FP4-is-All-you-Need/Oz-FP4.git "$d/Oz-FP4"
git -C "$d/Oz-FP4" checkout --detach dacafe6a7d34c2af0da45e7c9f4d8b9aa616af0f
g++ -std=gnu++20 -O3 -march=native -fopenmp -ffp-contract=off -Isrc \
    -fPIC -shared "$h/ozfp4_reference.cpp" -lquadmath -o "$d/ref.so"
mkdir "$d/ozfp4"
for n in 14080 3520 7040; do
    python3 -B "$h/ozfp4.py" "$d/ref.so" "$n" --repo "$d/Oz-FP4" \
        --output "$d/ozfp4/$n.json"
done
```
