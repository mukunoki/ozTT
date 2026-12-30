// SPDX-License-Identifier: Apache-2.0
#pragma once
// Ozaki scheme II: construction of the device programs of the stages (circular buffers,
// kernels, runtime arguments). Nothing here enqueues, synchronizes or times a program; the
// driver (src/ozaki2.cpp) does that.
//   build_slice           slicing: FP64 operand -> residue planes (INT8) or digit planes
//   gemm_build_partial    one output panel, possibly fusing several digit products
//   build_compose, compose_set_args
//                         composition: digit partial products of one modulus -> residue
//   recon_build_pass      one pass of the CRT reconstruction -> FP64
// The order in which circular buffers are created fixes the L1 layout, and the order in
// which buffers, kernels and semaphores are created fixes addresses and ids, so these
// orders must not change.

#include "ozaki2/slice.hpp"
#include "ozaki2/gemm.hpp"
#include "ozaki2/compose.hpp"
#include "ozaki2/recon.hpp"
