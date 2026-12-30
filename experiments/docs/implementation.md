# Reading the implementation

The same two host entry points build into 16 executables. The [route table](../scripts/routes.tsv)
records the executable, format and default parameters for every measured route.
The name `fp32` in that table denotes the TF32 route. The names `bfp8`,
`bfp4` and `bfp2` denote the block floating-point formats with the `_b` exponent.

## Follow one product

1. [Scheme I](../src/ozaki1/ozaki1_main.cpp) splits each operand into signed
   digits. Its [plan](../src/ozaki1/ozaki1_plan.hpp) selects the digit pairs to
   multiply. For the BFP8_b uniform case, ten digits give 55 products in the
   retained triangle. The [reconstruction code](../src/ozaki1/ozaki1_recon.hpp)
   restores the scale of each contribution.
2. [Scheme II](../src/ozaki2/ozaki2_main.cpp) represents the scaled integers by
   residues. The [planner](../src/ozaki2/ozaki2_plan.hpp) chooses a set of
   coprime moduli. [Moduli and splitting rules](../src/ozaki2/ozaki2_moduli.h)
   determine the number and form of the small products. The
   [device kernels](../src/ozaki2/kernels/) combine the partial products and
   recover the output using the Chinese remainder theorem.
3. Both schemes use [shared host code](../src/common/) for data layout, input
   generation, reference computation and timing. The [matrix product](../src/common/mcast_gemm.hpp)
   assigns output blocks to Tensix cores. The [scheme I](../src/ozaki1/ozaki1_whole.hpp)
   and [scheme II](../src/ozaki2/ozaki2_whole.hpp) pipelines time complete calls.

For scheme II at order 14,080, BFP8_b uses eight square moduli and six
single-product moduli. The eight squares need three products each, giving
30 products in total. Fusing the combination step and using Horner evaluation
for seven odd squares reduces the number of intermediate matrices written to
15. The [ablation data](../studies/robustness/ablation.csv) isolate those
choices while keeping the input fixed.

## What the numbers mean

Effective TFLOPS equal `2 × n³ / (whole_ms × 10⁹)` for a square product. GEMM
phase TOPS count all partial products over the time spent in that phase.
Phase times are measured separately. Adding them need not reproduce the time
of the whole pipeline. The device interval starts and ends in device DRAM.

The normwise bits column is the negative base-two logarithm of the relative
Frobenius error against Dot2. It describes a specific result. Small entries
or cancellation can still cause large componentwise errors. The
[entrywise checker](../studies/practical/bounds.cpp) tests the residual
against a bound scaled by the product of absolute input matrices. See the [tested settings and errors](../studies/practical/results.csv).

## Source integrity

The measured C++ files, kernel headers and Makefile retain their original
bytes, including Japanese comments. Text-based driver generators under
[experiments](../studies/) rely on exact source snippets and write
instrumented variants to a separate working directory. The source manifest
covers the 134 measured files in `src/`. Runtime inspector and watcher files
are excluded.
