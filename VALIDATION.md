# Library validation record

These checks cover the public C++ API in ozTTgemm 0.2.1 unless indicated
otherwise. The standalone research drivers have a [separate measurement record](experiments/docs/reproducibility.md).

## Environment

The library was tested on a Tenstorrent Blackhole p150a with 110 compute
cores and an AMD Ryzen 7 9700X host. Firmware was 19.15.0 and KMD was 2.11.0.
The build used GCC 12.3.0 and TT-Metalium v0.73.1
(`ec685d2af0a5374016b76f67b5677a12b360988a`).
Host compilation covered both schemes and all eight formats. The host tests
and a staged installation also ran without opening the device.

## Changes checked against v0.2.0

* All 56 planner outputs for both schemes and all eight formats matched byte for
  byte. All 56 device source files and headers had identical preprocessing tokens.
* `make test-tools` checked a relocated kernel tree, a missing header and
  a same-length edit. It also checked the size limit, duplicate arguments,
  precision of the phi labels and preservation of unrelated build files.
  A separate check rejected an explicit path to the v0.2.0 kernel tree.
* On this Metalium version the host build was warning-free. Device JIT
  compilation still reports deprecated destination-register, tile-transfer
  and copy APIs, and an unused accessor in some kernel variants.

```sh
tools/check_kernels.sh v0.2.0
tools/plan_dump/compare.sh v0.2.0
```

## Numerical checks

* `make test` passed all 52 cases. The 50 comparisons with a long-double
  reference covered odd dimensions, scaling, cancellation, two-pass
  reconstruction, K blocking
  and a case requiring the panel planner to try a smaller divisor. The BFP8_b
  cases with a 33 × 49 output exercise long inner products with K of 14,080
  and 14,079. Additional checks cover overlapping input and output and a
  modulus limit too small for the requested precision.
* An application linked through the installed pkg-config file used an explicit
  kernel directory and ran eight rectangular products. These covered both
  schemes with BFP8 and scheme II with BFP4 and BFP2. All relative Frobenius
  errors against long-double products were below 5 × 10⁻¹⁷.
* `./evaluate.sh quick --no-cpu` ran 25 cases with a compensated Dot2 reference.
  Parameters, effective bits and output hashes matched the
  [quick regression data](tools/validated/quick.csv).
* The v0.2.0 table sweep covered 3,520, 7,040 and 14,080 square matrices across
  eight formats and two schemes. The library checks that replaying the
  complete sequence produces the same output as running the phases separately.
  The independent comparison below checks the parameter choices and a hash
  of every output element against the [research measurements](experiments/studies/measurements.csv).
  All 48 cases matched. The sweep used one timed repetition per case and
  skipped recomputing the CPU reference. Its timings are for testing only.

```sh
make -j4 all evaluation test-host test-tools
make test
./evaluate.sh quick --no-cpu
python3 tools/compare_results.py tools/validated/quick.csv evaluation_results/QUICK_RUN/results.csv
./evaluate.sh table --no-reference --repeats 1 --warmup 0 --cooldown 0
python3 tools/compare_results.py --research evaluation_results/TABLE_RUN/results.csv
```

Replace `QUICK_RUN` and `TABLE_RUN` with the directories printed by
`evaluate.sh`. The comparator accepts subsets. For a complete table sweep
check that all 48 cases matched and that the missing count is zero.

## BFP8_b timing

The [recorded run](tools/validated/bfp8-14080.csv) used uniform inputs in
[−1, 1), seed 7, with all three dimensions equal to 14,080. Both output
hashes and numerical parameters matched the research measurements.

| Scheme | Parameters | Partial products | Whole pass (ms) | Effective TFLOPS |
|---|---|---:|---:|---:|
| I | 10 slices | 55 | 1,134.65 | 4.920 |
| II | 54 integer bits, 14 moduli, one pass | 30 | 657.88 | 8.486 |

```sh
./evaluate.sh table --sizes 14080 --formats BFP8 --no-reference
python3 tools/compare_results.py --research tools/validated/bfp8-14080.csv
```

A run of v0.2.0 on the same board with the same settings gave 4.967 and
8.352 effective TFLOPS for schemes I and II, respectively. Both output
hashes matched across versions. One run per version gives a regression
check, with insufficient data to infer a change in performance.

The evaluator cooled the device to 60 °C or below before each case,
warmed up until the clock settled, and used three timed repetitions.
The whole pass includes device-side scaling, splitting, partial products
and reconstruction. It excludes host transfers, host planning and compilation.
It is timed separately from the individual phases. The `--no-reference`
option skips Dot2 and CPU DGEMM, so the CSV leaves their accuracy fields
unavailable. This timing run alone cannot establish accuracy on other inputs.

## Earlier regression data

The v0.2.0 host planner was compared with the original release. All 24 scheme I
dumps matched. Across 1,712 scheme II cases the precision, selected moduli,
panel shapes and scaling decisions were unchanged. Composition and memory
planning changed as expected. For 76 tested combinations of a problem and
a device memory budget, the v0.2.0 plan needed fewer row bands or fit a budget
that the old plan exceeded. No case needed more bands.

The files `tools/validated/{all,quick,subset}.csv` and
`evaluation/library_reference.csv` retain the original regression targets.
Their timings predate 0.2.0. The original 63-case evaluation included
Dot2 and CPU DGEMM comparisons.

Allow evaluation processes to finish before reusing the device. In an earlier
validation, interrupting an active run was followed by a stall and the board
required a reset.
