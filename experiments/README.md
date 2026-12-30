# DGEMM experiments on Blackhole

Research code for **DGEMM Emulation on Tenstorrent Blackhole: Hardware Factors in Accuracy and Performance**.

Blackhole has no native FP64 arithmetic. This project implements the two Ozaki
schemes on a Tenstorrent p150a and studies how the matrix engine, local memory
and reconstruction costs determine the accuracy and speed of a matrix product.

[Implementation](docs/implementation.md) · [Reproducing the results](docs/reproducibility.md) · [Installation](docs/installation.md)

## Check the measurements on a CPU

From this directory (`ozTT/experiments/`) on Linux with Python 3.12, Bash and GNU coreutils, run

```bash
bash results/verify.sh
```

The check runs offline. It replays 71 Blackhole logs, compares both regenerated
CSV files byte for byte, checks the data behind the figures and tables, and
runs regression tests. The optional C++ tests use `bash scripts/test_host.sh`.

## What the measurements show

For uniform inputs in [−1, 1) at order 14,080, scheme II with BFP8_b delivered
**8.364 effective TFLOPS**. INT8 needed only 16 partial products, yet was slower.
The BFP8_b path sustained a higher rate in the GEMM phase. The table reports
the complete device-resident operation, including decomposition and reconstruction.

| Scheme II format | Partial products | GEMM phase (TOPS) | Effective TFLOPS |
|---|---:|---:|---:|
| INT8 | 16 | 110.3 | 5.736 |
| BFP8_b | 30 | 303.4 | 8.364 |
| BFP4_b | 58 | 346.0 | 4.900 |

These are [measurements](studies/measurements.csv) for one input distribution
and size. The [accuracy experiments](studies/practical/) examine wider
exponent ranges and entrywise errors. [Host-to-host timings](studies/host/)
include transfers and use a different timing interval.

## Run on Blackhole

After [setting up TT-Metalium](docs/installation.md), run

```bash
bash scripts/build.sh
bash scripts/smoke.sh
```

The smoke test uses both BFP8_b schemes at order 3,520 and checks the results
against a compensated Dot2 reference. See the [experiment guide](docs/experiments.md)
for the full sweep, host measurements and NVIDIA GPU comparisons.

## Repository guide

| Directory | Contents |
|---|---|
| [src](src/) | Device kernels, host drivers, baseline GEMMs, hardware probes and checks |
| [tools](tools/) | CPU reference and arithmetic diagnostics |
| [scripts](scripts/) | Container launcher, build, snapshot and test scripts |
| [studies](studies/) | Measurement drivers, input generators, data and table generators grouped by experiment |
| [results](results/) | Primary logs, source and binary fingerprints, replay and plot inputs |

The repository also
includes supplementary measurements such as the [wide-range BFP8_b runs](studies/practical/wide/retune/).
The [ozTTgemm library](../README.md) has a separate C++ API and evaluator.
Use the drivers in this directory to reproduce the paper measurements.

## Citation and license

See [CITATION.cff](../CITATION.cff) for the software citation. Please include the
commit or release you used. The software is distributed under the
[Apache License 2.0](../LICENSE). See [NOTICE](../NOTICE) for attribution.
