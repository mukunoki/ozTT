# Source provenance

## Research implementation

[experiments/](experiments/README.md) contains the standalone drivers and
measurements for the DGEMM study. The measured
Makefile, C++ and kernel sources are preserved byte for byte. Their SHA-256
values are in [the source manifest](experiments/results/src.sha256).
The experiment scripts, offline replay and documentation are adapted for
this repository. The research drivers use their own Makefile and data.
They do not link to the library.

## Library implementation

The first C++ library release was based on the authors' research snapshot
`63e84a6c179bcf3e2865fb04e82b756aab55d3d6`. Version 0.2.0 incorporates the
optimized device kernels and the corresponding host changes from
[experiments/src](experiments/src/). The library builds independently.

[SOURCE_MAP.tsv](SOURCE_MAP.tsv) pairs library files with the corresponding
research sources in `experiments/`. Each hash identifies that research
file. Version 0.2.1 divides the scheme II host code by responsibility.
Several headers therefore refer to the same research file. The build uses
the kernel paths in the first column as the inventory for installation
and runtime checks. The C++ API retains its own input checks, memory planner, configuration
defaults and evaluation hooks.

## What was taken

* Device kernels in `src/backend/*/kernels/` use the code in the source map.
  The adaptations are English comments and diagnostics, file and include
  names, and omission of an unused scheme I accumulation program and its
  argument table. Diagnostic selectors are disabled in the library.
* The host-side calculation code (`src/backend/*/*.hpp`): planning, exactness
  conditions, program construction, per-format constants, and the fitted coefficients
  of the Ozaki II stage-time model (`ozaki2/awe_coef.inc`, kept as algorithm data).
  Changes: private namespaces so that all schemes and formats coexist in one binary;
  research settings that were read from environment variables are fixed to their
  defaults and the branches that can then no longer be taken are removed; errors are
  reported as exceptions instead of messages on stderr; English comments; one code
  formatter for all host files.
* For the optional evaluator: the input generator, the Dot2 reference and the accuracy
  metric (`evaluation/numerics.hpp`).

## What was written for the library

* `include/ozTTgemm/ozTTgemm.hpp`, `src/context.cpp`, `src/dispatch.cpp`,
  `src/backend_interface.hpp` and `src/dimensions.hpp` implement the public interface,
  validation, padding, kernel lookup and device lifetime.
* `src/kernel_files.hpp` and `tools/kernel_manifest.cpp` pair a build of the
  library with its runtime kernel files.
* `src/ozaki1.cpp`, `src/ozaki2.cpp`: the execution sequence of one GEMM call. They
  replace the research benchmark drivers and preserve the order of the partial
  products and of the reconstruction. Two deliberate differences from the research
  drivers: the scheme II panel planner also tries smaller divisors if the largest
  candidate cannot be mapped to the core grid (padded general shapes), and
  `Options::max_moduli` limits the number of moduli also when the precision is selected
  automatically.
* `src/evaluation_hooks.hpp`, `evaluation/evaluate.cpp`, `evaluate.sh`: the evaluator
  for the two library benchmark suites. The hooks are active only inside an explicit
  evaluator scope; ordinary library calls execute every device step once. Inside that
  scope the drivers repeat and time each stage and keep the buffers they would
  otherwise release, so that the complete sequence can be issued again without
  synchronization between stages (the whole-pass total): the scheme II driver
  records every device step and replays the records, the scheme I driver issues its
  stage loops a second time. The evaluator can fix scheme II to b = 54
  without changing the public API's input-dependent default.

## What was left out of the library

Research argument parsing and environment-variable readers, benchmark drivers,
telemetry, output dumps, forced configurations for experiments, host-side emulations
and check programs, and everything related to the manuscript (the drivers, probes and
check programs are in `experiments/`, outside the library build). No TT-Metalium source
or binary is bundled, apart from the files derived from its matmul kernels and examples
named in `NOTICE`.
