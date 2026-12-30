# Reproducing the results

## Offline path

Use Linux, Bash, GNU coreutils and Python 3.12 with its standard library.
Run this command from the `experiments/` directory of a clean checkout.

```bash
bash results/verify.sh
```

The command exits with a nonzero status on a failed check. On success it
prints `All offline checks passed.` The optional `bash scripts/test_host.sh`
builds a separate test of the entrywise error calculation with GNU C++20,
OpenMP and libquadmath.

[Replay](../results/replay.py) verifies each log against the SHA-256 stored
in the CSV, reconstructs the accepted attempts in a temporary directory and
calls the [collector](../studies/collect.py). It checks all 48 combinations
of two schemes, eight formats and three orders, plus three repeats and 20
exponent-range cases. Both resulting CSV files must match byte for byte.

The remaining validators check saved records, recompute rounded values and
compare generated numerical inputs to the tracked files. Some experiments
preserve extracted records and checksums in place of the full device traces.
These checks do not remeasure execution times.

## Find the evidence

The table maps each part of the study to its saved data and validation code.

| Paper location | Evidence | Main check |
|---|---|---|
| Figures 1 and 5, Table I | [Format sweep](../studies/measurements.csv), [phase repetitions](../studies/phase/timings.csv) | [Sweep](../studies/check.py), [phases](../studies/phase/results.py) |
| Section V | [Integer boundary records](../studies/phase/boundary.txt) | [Boundary check](../studies/phase/boundary.py) |
| Table II | [Three rounds of ablations](../studies/robustness/ablation.csv) | [Schedules](../studies/robustness/manuscript.py) |
| Table III | [CRT paths](../studies/crt/pairs.csv), [joint reconstruction](../studies/crt/joint/logs.json.gz) | [CRT](../studies/crt/results.py) |
| Table IV | [Exponent range](../studies/exponent.csv), [workloads](../studies/workloads/results.csv), [held-out inputs](../studies/robustness/accuracy.csv) | [Workloads](../studies/workloads/results.py), [robustness](../studies/robustness/results.py) |
| Figure 6 | [Fixed parameters](../studies/host/fixed.csv), [paired runs](../studies/host/paired.csv), [single products](../studies/host/timings.csv) | [Host timings](../studies/host/results.py) |
| Table V | [Full outputs](../studies/practical/results.csv), [wide inputs](../studies/practical/wide/results.csv) | [Entrywise checks](../studies/practical/verify.py), [wide cases](../studies/practical/wide.py) |
| Figure 7 | [Blackhole](../studies/measurements.csv), [RTX records](../studies/rtx/results/20261223-024446/) | [Device comparison](../studies/conference.py) |

Figures 2–4 are explanatory diagrams. The numerical `.tex` files under
`studies/` are generated table rows and macros. Additional [retuning data](../studies/practical/wide/retune/results.csv)
and [time-series measurements](../studies/series/) can be checked independently.

## Check a build or repeat a measurement

```bash
sha256sum -c results/src.sha256
# Optional after building on the original toolchain and CPU architecture
sha256sum -c results/binaries.sha256
```

The second manifest records the 16 measured driver executables. The
[build script](../scripts/build.sh) also saves local hashes under
`generated/`. Reruns use the local hashes so changes to the executable
during a run are detectable even on a host with different compiler output.
Historical paths in build records describe the original measurements.

The [experiment guide](experiments.md) explains how to repeat the measurements.
Each fresh run produces its own timing values. Some validators enforce
conditions specific to the archived records and are intended for those records
only. Optional gnuplot scripts in [results/figures](../results/figures/) plot
the sweep and phase times. Run gnuplot from that directory.
