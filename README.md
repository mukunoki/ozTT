# ozTT

**FP64 matrix multiplication on Tenstorrent Blackhole using Ozaki schemes I and II.**

[Reproduce the results](experiments/docs/reproducibility.md) · [C++ example](#use-from-c) · [Citation](CITATION.cff)

| Goal | Start here |
|---|---|
| Check the reported measurements on a CPU | `bash experiments/results/verify.sh` from this directory |
| Repeat the Blackhole, CPU or NVIDIA benchmarks | [Experiment guide](experiments/docs/experiments.md) |
| Understand the optimized implementation | [Implementation notes](experiments/docs/implementation.md) and [research code](experiments/src/) |
| Multiply matrices from a C++ program | [Build ozTTgemm](#build) and use the [public header](include/ozTTgemm/ozTTgemm.hpp) |

## Research measurements

This study examines how the matrix engine, local memory and reconstruction costs affect
accuracy and performance. On a p150a, scheme II with BFP8_b completed a
14,080 × 14,080 product in 667.45 ms (**8.364 effective TFLOPS**) for uniform
inputs in [−1, 1). Timing covers decomposition, partial products and
reconstruction with data resident on the device.

The [research drivers](experiments/README.md) produced these measurements.
The [measurement tables](experiments/docs/reproducibility.md) record their
configuration and output hashes. The C++ library has its own build and
evaluator. Its [validation record](VALIDATION.md) reports the checks against
these measurements.

## C++ library

The C++20 library `ozTTgemm` supports both schemes and all eight internal
formats. It moves input splitting and
FP64 assembly to the Tensix vector unit where the precision permits.
Scheme II can combine digit products in the GEMM kernel and transfer
the final residues in 16 bits. These decisions depend on the moduli,
accumulation bounds and available local memory. See the
[implementation notes](experiments/docs/implementation.md) for the
14,080 × 14,080 BFP8_b example.

In a [separate run of ozTTgemm 0.2.1](VALIDATION.md#bfp8_b-timing)
at that size, the whole device pass took 1,134.65 ms for scheme I and
657.88 ms for scheme II. Both output hashes matched the research results.

## Build

Requirements: Linux, a Blackhole device with its driver/hugepages configured,
GCC with C++20, GNU Make, OpenMP, libquadmath, and a built TT-Metalium tree.
The implementation is tied to Metalium's low-level API; the version used for
validation (release `v0.73.1`) is recorded in [VALIDATION.md](VALIDATION.md).
Use paths without spaces for the checkout, Metalium tree and build directory.

The host code assumes what was validated: an x86-64 Linux host whose `long double`
is the 80-bit extended format with a 64-bit significand (the conversion of the
scales relies on it, and the build checks it), a round-to-nearest floating-point
environment on the host (the automatic precision selection uses `std::nearbyint`),
and GCC (the device kernels, which Metalium compiles with its RISC-V GCC, read bit
patterns through unions, a GCC-supported extension).

In an environment where Metalium's runtime can use the device:

```sh
export TT_METAL_HOME=/path/to/tt-metal
export TT_METAL_RUNTIME_ROOT="$TT_METAL_HOME"
export ARCH_NAME=blackhole
make -j2
./build/ozTTgemm_example
```

Use a dedicated directory for build outputs. The default is `build/`.
`make clean` removes known outputs only in a directory marked by this build.
When upgrading an older build, rebuild once or choose a new `BUILD_DIR`.

The example prints `58 64` and `139 154`. Make produces `build/libozTTgemm.a`.
All eight internal formats are built by default: BF16, FP16, TF32, BFP8, FP8,
INT8, BFP4, and BFP2. BFP8/BFP4/BFP2 mean Metalium's block-floating formats.
To build a subset, use e.g. `make -j2 FORMATS="BF16 BFP8 INT8"`.
`ozTTgemm::is_available()` reports which formats were included.

The build disables implicit FMA contraction and fast-math because the
error-free transformations depend on the original evaluation order.

## Use from C++

```cpp
#include <ozTTgemm/ozTTgemm.hpp>
#include <vector>

int main() {
    ozTTgemm::Context context;  // default device 0; opens on the first valid call
    ozTTgemm::Options options;
    options.scheme = ozTTgemm::Scheme::II;
    options.format = ozTTgemm::Format::BFP8;
    std::vector<double> a{1, 2, 3, 4, 5, 6};  // 2 x 3, row-major
    std::vector<double> b{7, 8, 9, 10, 11, 12}; // 3 x 2, row-major
    auto c = context.multiply(a, b, 2, 2, 3, options);
}
```

For an existing output buffer, use
`context.gemm(a, b, c, m, n, k, options)`. Inputs and output are contiguous
row-major `double` spans with exactly `m*k`, `k*n`, and `m*n` elements.
The operation overwrites C with A*B. The returned `Info` reports the selected
precision and padded dimensions. Input/output spans may overlap because input
is copied before output is written. The method throws `std::invalid_argument` for
invalid input (before the device is opened and before C is written),
`std::runtime_error`, with the reason in the message, for configurations that
cannot be executed and for failures of the TT-Metalium runtime, and
`std::bad_alloc` when host memory runs out. The library itself never terminates
the process and writes nothing to stdout or stderr (TT-Metalium logs as
configured by its own settings). The constructor of `Context` resolves the kernel
directory and checks its contents. The first valid call opens the device.
Keep one `Context` alive for repeated calls to reuse the device.
Calls through this library are serialized within a process; coordinate device
ownership with other applications separately.

M and N are zero-padded to multiples of 64, K to a multiple of 32. The result is
cropped back to the requested shape. Device buffers and programs are rebuilt
for each call; this first API does not provide persistent device matrices or a
cached GEMM plan. It supports contiguous A*B only, without transpose, alpha/beta,
or batched operations.

### Precision and input range

* Scheme I: `slices=0` selects the number of slices from the input using the
  implementation's error model. Set a positive `slices` value (up to 256) to
  use a fixed number; all diagonals through `slices-1` are retained.
  The internal reconstruction range can impose a smaller limit for a given
  format and inner dimension; a count beyond it, fixed or selected
  automatically, is rejected with `std::runtime_error`.
* Scheme II: precision is selected from the input. `max_moduli=0` leaves the
  number of CRT moduli to the library; a positive value up to 24 limits it, and
  a limit too small for FP64-equivalent precision is rejected.
  The CRT window uses the conservative bound for the padded inner dimension.
  `reconstruction` selects automatic, one-pass, or two-pass reconstruction. The
  automatic choice uses an error estimate from the input statistics; when the
  estimated product norm is zero (strong cancellation or underflow in the
  estimate) it has no estimate and takes one pass. Use `TwoPass` when that
  matters.
* Automatic precision targets approximately FP64 precision using a model. It
  does not guarantee correctly rounded FP64 GEMM, nor uniform relative error
  for arbitrary cancellation patterns. Validate accuracy on your application's
  inputs. Fixed slices or forced one-pass reconstruction may reduce accuracy.
* Inputs must be finite. Every nonzero row maximum of A and column maximum of B
  must be between 2^-126 and the largest finite BF16 value, inclusive, because
  device normalization uses BF16 maxima. Zero rows and columns are supported.
  A row or column whose largest magnitude is subnormal is therefore rejected;
  subnormal elements of an admissible row or column are treated as zero.
* Each row of A and column of B is aligned to its maximum: an element many
  binades below that maximum keeps fewer bits, and one further below it than the
  retained width (about 54 to 64 bits with the default settings) is dropped
  entirely, even when the matching element of the other operand is large. No
  check detects this; it is a property of the scaling per row and column.
* A result that would be an FP64 subnormal is returned as zero (with its sign).
* The exact-accumulation bounds, available memory, and 32-bit device indexing
  limit supported sizes. A configuration that does not fit is rejected.

The library reads no environment variables of its own. Metalium's runtime
environment settings still apply.

## Link and install

For a library kept in its source tree, obtain the public compile/link flags
from the Makefile. For example, build `my_application.cpp` from another directory:

```sh
c++ $(make -s -C /path/to/ozTTgemm print-cflags) my_application.cpp \
  $(make -s -C /path/to/ozTTgemm print-libs) -o my_application
```

`make library` builds only the static library; `make example` builds the usage
example. `CXX`, `CPPFLAGS`, `CXXFLAGS`, `LDFLAGS`, `LDLIBS`, and `BUILD_DIR` can
be overridden. `TT_BUILD` can point directly to the built Metalium distribution
if it is not under `$TT_METAL_HOME/build_Release`.

To install the library, public header, runtime kernels, and documentation:

```sh
make -j2 PREFIX=/desired/prefix
make PREFIX=/desired/prefix install
```

Use the same `PREFIX` for build and install, and the same `TT_METAL_HOME` (or
`TT_BUILD`): the build configuration is recorded and a different value at install
time triggers a rebuild, so with `sudo` pass them explicitly (`sudo make
TT_METAL_HOME=... PREFIX=... install`) or use `sudo -E`. `DESTDIR=/staging/root` is supported
for staged installation. Build flags and enabled formats are tracked, so a
subsequent `make` with changed settings updates the affected outputs. The
documents go to `share/ozTTgemm/` in the layout of this repository; the evaluator,
`tools/` and their READMEs are part of the source tree only, so the links to them
in an installed copy of this file lead back to the repository.

The installation provides `lib/pkgconfig/ozTTgemm.pc`. With pkg-config available,
a separate application can link with:

```sh
export PKG_CONFIG_PATH=/desired/prefix/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}
c++ $(pkg-config --cflags ozTTgemm) my_application.cpp \
  $(pkg-config --libs ozTTgemm) -o my_application
pkg-config --variable=kernelsdir ozTTgemm
```

The pkg-config file derives its prefix from its own location, so it follows a
moved installation. Metalium's library path is external and remains the one
selected at build time.

Kernels are compiled by Metalium at runtime, so the installed sources must
remain available. The default lookup checks this library's source directory and
configured install prefix. When moving the installation, pass the installed
kernel directory explicitly (the value of `pkg-config --variable=kernelsdir ozTTgemm`):

```cpp
ozTTgemm::DeviceOptions device;
device.device_id = 0;
device.kernel_directory = "/desired/prefix/share/ozTTgemm/kernels";
ozTTgemm::Context context(device);
```

In 0.2.1, the build records a fingerprint of each kernel and shared header.
A new `Context` checks the files once. The default lookup tries the source tree
first, then the installation if the source tree is missing or has changed.
An explicit `kernel_directory` must match, even if another copy is available.
A relative path is resolved at construction. Keep these files unchanged while
a context is alive. If you edit them, rebuild the library and relink the program.

## Library benchmarks

Use the optional [API evaluator](evaluation/README.md) to time the packaged
library, inspect its parameter choices and measure accuracy against a
compensated Dot2 reference.

```sh
./evaluate.sh quick
./evaluate.sh all --list
./evaluate.sh table
./evaluate.sh phi
```

The full 63-case library suite can take hours. OpenBLAS is needed for
the optional CPU comparison. To check the library against the recorded
uniform-input research results, use
`python3 tools/compare_results.py --research PATH/TO/results.csv` on a table run. This also works when the
evaluator skips the CPU reference with `--no-reference`.

## Correctness checks

```sh
make test-host
make test-tools
make test
```

Use the same `FORMATS` setting as the library build. The first two targets
link against Metalium and run without a device. They check API errors,
kernel lookup, evaluation plans and safe cleanup. `make test` runs device
GEMMs against a long-double CPU reference, including long inner products
and odd dimensions.

### Maintainer checks

`tools/` holds checks for changes to this library that need no device: a
warning-free host compile of every unit, a comparison of every host planning
decision between a git revision and the working tree, a check that kernel files
changed only in comments, and comparisons of evaluator CSVs. They are not part
of the build; [tools/README.md](tools/README.md) describes them and the workflow.

## Source layout

```
include/ozTTgemm/ozTTgemm.hpp     public API (the only installed header)
src/context.cpp               validation, padding, kernel lookup, device lifetime
src/dimensions.hpp            device offset limit shared with the evaluator
src/kernel_files.hpp          kernel file fingerprints shared with the build tool
src/dispatch.cpp              (format, scheme) -> backend
src/backend_interface.hpp     interface between the two above and the backends
src/ozaki1.cpp, ozaki2.cpp    one GEMM call of scheme I / II; compiled once per format
src/evaluation_hooks.hpp      timing hooks used only by the optional evaluator
src/backend/common/           shared host code: formats, GEMM program builder, scaling
src/backend/ozaki1/           scheme I host code: planning, slicing, GEMMs, reconstruction
src/backend/ozaki2/           scheme II host code: moduli, planning, stages
src/backend/*/kernels/        device kernels (compiled by Metalium at run time)
evaluation/, evaluate.sh      library evaluator
tests/, examples/             correctness checks, usage example
docs/sfpu_lemmas.md           proofs for the error-free steps of the triple-float kernels
tools/                        kernel inventory generator, checks and reference CSVs
experiments/                  optimized research drivers, scripts and measurements
```

For scheme II, start at [ozaki2.cpp](src/ozaki2.cpp).
[moduli.hpp](src/backend/ozaki2/moduli.hpp) selects the moduli,
[plan.hpp](src/backend/ozaki2/plan.hpp) schedules panels and row bands, and
[stages.hpp](src/backend/ozaki2/stages.hpp) collects the four program builders.
The headers for slicing, matrix products, composition and reconstruction
follow that execution order.

In `src/backend/`, the directory names the scope, so file names carry no scheme
prefix (`ozaki1/plan.hpp`, `ozaki2/plan.hpp`). Host headers are `.hpp`; kernel
sources are `.cpp` with `.h` headers. Kernel comments explain the arithmetic
and hardware constraints. Host sources are formatted with the `.clang-format` in the repository root;
the kernels are not reformatted.

## Origin and license

Copyright © 2026 Daichi Mukunoki · <daichi.mukunoki@gmail.com>

The calculation code derives from a research implementation; see
[ORIGIN.md](ORIGIN.md) for what was taken and changed, [SOURCE_MAP.tsv](SOURCE_MAP.tsv)
for the original files, and [VALIDATION.md](VALIDATION.md) for what was tested.
See [CITATION.cff](CITATION.cff) for citation information. The software is
distributed under [Apache-2.0](LICENSE). See
[NOTICE](NOTICE) for attribution.
