// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/constants.hpp>
#include <tt-metalium/tt_metal.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/distributed.hpp>
#include "ozaki2/plan.hpp"
#include "backend_interface.hpp"
#include "common/slice_f64_host.hpp"
#include "common/kernels/slice_f64_args.h"
#include "ozaki2/kernels/args.h"

namespace ozTTgemm::detail::OZTTGEMM_BACKEND_NS {

// ===== Stage 1: modular slicing =====
// An operand of R x C elements is decomposed into planes of Rt*Ct tiles: one residue
// plane per modulus (INT8) or the digit planes of every modulus (digit formats). The
// kernels normalize, convert to an integer A', split A' into 3 to 5 radix-2^20 digits
// (kernels/digits.h) and combine the residues of the digits (modslice_int8.cpp /
// modslice_digit.cpp). The input is the unnormalized FP64 operand: the reader
// (common/kernels/slice_f64_reader.cpp) adds the per-row (A) or per-column (B) exponent
// delta to the FP64 exponent in integers and hands over a triple-float, so |A'| <= 2^b
// holds whatever the magnitude of the input.
// The runtime arguments are fixed at construction; the same workload can be enqueued
// again. The planes stay on the device (out) and the GEMM stage reads panels by offset.
struct Oz2Slice {
    tt::tt_metal::distributed::MeshWorkload workload;
    std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> out;
    // Record of the layout, checked by the GEMM stage (run_digit_gemms): number of output
    // planes, concatenation bound maxg, and the layout of the slice writer (Layout in
    // kernels/args.h: LAYOUT_PLANES plane by plane, LAYOUT_A_CAT A concatenated along K,
    // LAYOUT_B_PERM B in reverse order within a modulus).
    uint32_t planes = 0, layout = oz2_args::LAYOUT_PLANES;
    int maxg = 0;
};

// The slicer takes the per-modulus constants it needs (modulus, reciprocal, digit
// weights, radix and method of the digit splitting), the plane layout (poff, nplane) and
// the concatenation bound maxg from the moduli set. Check the layout before the stages
// are built: the per-modulus arrays have one entry per modulus; poff starts at plane 0,
// grows by the digit planes of each modulus and ends at nplane (for INT8 one residue
// plane per modulus, so nplane = s).
static void check_moduli_layout(const Ozaki2Moduli& mo) {
    TT_FATAL(mo.s > 0, "check_moduli_layout: the moduli set is empty");
    auto len = [&](const auto& v) {
        TT_FATAL(v.size() == (size_t)mo.s, "check_moduli_layout: a per-modulus array has length {}, not {}", v.size(),
                 mo.s);
    };
    len(mo.m);
    len(mo.q);
    len(mo.mode);
    len(mo.poff);
    len(mo.maxg_m);
    len(mo.mid_fold);
    len(mo.rinv);
    len(mo.c0);
    len(mo.c1);
    len(mo.c2);
    len(mo.c3);
    TT_FATAL(mo.poff[0] == 0, "check_moduli_layout: the first digit plane is not plane 0");
    for (uint32_t i = 0; i < (uint32_t)mo.s; i++) {
        const int npl = OZ2_DIGIT ? oz2_digit_planes(mo.m[i], OZ2_PARAM.digit_bound, OZ2_PARAM.nd()) : 1;
        const int next = (i + 1 < (uint32_t)mo.s) ? mo.poff[i + 1] : mo.nplane;
        TT_FATAL(next - mo.poff[i] == npl, "check_moduli_layout: modulus {} has {} digit planes (expected {})", mo.m[i],
                 next - mo.poff[i], npl);
    }
}

// Circular buffers of the slicing stage. CB_HI, CB_BRAW, CB_CRAW hold the triple-float of
// the operand (high, middle, low; the lower two as raw bits), CB_SCALE the scale of the
// low limb, CB_RES01/CB_RES2 the remainders while digits are made, CB_DIGIT_HI/CB_DIGIT_LO
// the digits, CB_PLANE_OUT the output. The indices come from
// common/kernels/slice_f64_args.h (shared FP64 reader) and kernels/args.h.
static void slice_make_cbs(tt::tt_metal::Program& program, const tt::tt_metal::CoreRange& all_cores, uint32_t ND,
                           uint32_t slice_tile, bool raw) {
    namespace sa = slice_f64_args;
    namespace oa = oz2_args;
    const uint32_t f32 = tt::tile_size(tt::DataFormat::Float32);
    auto cbi = [](uint32_t n) { return (tt::CBIndex)n; };
    auto cb_f32 = [&](uint32_t idx, uint32_t depth) {
        make_cb(program, all_cores, cbi(idx), tt::DataFormat::Float32, depth, f32);
    };
    cb_f32(sa::CB_HI, 4);
    cb_f32(sa::CB_CRAW, 4);
    cb_f32(sa::CB_SCALE, 4);
    cb_f32(sa::CB_BRAW, 4);
    cb_f32(sa::CB_RES01, 8);
    cb_f32(sa::CB_RES2, 4);
    // The upper digits are pushed one tile at a time, but the ND-1 tiles of one input tile
    // are waited for, indexed and popped as a group, so the depth must be a multiple of
    // ND-1 (a group that wraps around the ring boundary is corrupted).
    cb_f32(oa::CB_DIGIT_HI, 2 * (ND - 1));
    cb_f32(oa::CB_DIGIT_LO, 2);
    // Work area of the FP64 reader: one FP64 tile and the exponent deltas (Int32).
    make_cb(program, all_cores, cbi(sa::CB_F64), tt::DataFormat::Float32, raw ? 2 : 1, OZ_F64_TILE_BYTES);
    make_cb(program, all_cores, cbi(sa::CB_DLT), tt::DataFormat::Int32, 1, f32);
    make_cb(program, all_cores, cbi(oa::CB_PLANE_OUT), OZ_FMT.slice_out, 16, slice_tile);
}

// The three kernels of the slicing stage (reader, writer, slicer) and the writer layout.
struct Oz2SliceKernels {
    tt::tt_metal::KernelHandle rk = 0, wk = 0, ck = 0;
    uint32_t layout = oz2_args::LAYOUT_PLANES;
    std::vector<uint32_t> perm;  // LAYOUT_B_PERM: digit plane i is written to plane perm[i]
};
// mode: 0 = A (scales per row), 1 = B (scales per column). Sout: number of output planes.
static Oz2SliceKernels slice_make_kernels(tt::tt_metal::Program& program, const tt::tt_metal::CoreRange& all_cores,
                                          const Ozaki2Moduli& mo, uint32_t ND, uint32_t Sout,
                                          const tt::tt_metal::distributed::MeshBuffer& f64B,
                                          const tt::tt_metal::distributed::MeshBuffer& dltB,
                                          const tt::tt_metal::distributed::MeshBuffer& outB, uint32_t mode) {
    namespace tm = tt::tt_metal;
    namespace sa = slice_f64_args;
    namespace oa = oz2_args;
    const uint32_t S = mo.s;
    Oz2SliceKernels k;
    // The slicer kernel depends on whether residues are split into digits.
    const std::string SLICE_KERNEL = OZ2_DIGIT ? ::ozTTgemm::detail::kernel_path("ozaki2/kernels/modslice_digit.cpp")
                                               : ::ozTTgemm::detail::kernel_path("ozaki2/kernels/modslice_int8.cpp");
    // Pass raw FP64 tiles to the register slicer where possible. The fallback
    // reader supplies normalized triple-float limbs.
    const std::vector<uint32_t> ra = f64_reader_ct(f64B, dltB, oz2_lreg(mo));
    // Layout (Layout in kernels/args.h). To concatenate digit products of equal weight
    // along K into one GEMM (oz2_product_groups in products.hpp), the digit planes of A are
    // placed side by side along K (LAYOUT_A_CAT) and those of B are stacked in reverse
    // order within each modulus (LAYOUT_B_PERM). INT8, and digit formats with nothing to
    // concatenate (maxg = 1), keep one plane after the other (LAYOUT_PLANES).
    k.layout = (OZ2_DIGIT && mo.maxg > 1) ? ((mode == 0) ? oa::LAYOUT_A_CAT : oa::LAYOUT_B_PERM) : oa::LAYOUT_PLANES;
    std::vector<uint32_t> wa;
    tm::TensorAccessorArgs(outB).append_to(wa);
    {
        const size_t o = wa.size();
        wa.resize(o + oa::SW_CT_COUNT);
        wa[o + oa::SW_CT_LAYOUT] = k.layout;
    }
    // Permutation of B: digit plane j of modulus s (plane poff[s]+j) goes to poff[s]+(np-1-j).
    k.perm.resize(Sout);
    for (uint32_t i = 0; i < Sout; i++) k.perm[i] = i;
    if constexpr (OZ2_DIGIT)
        for (uint32_t i = 0; i < S; i++) {
            const uint32_t p0 = (uint32_t)mo.poff[i], p1 = (i + 1 < S) ? (uint32_t)mo.poff[i + 1] : Sout;
            for (uint32_t j = p0; j < p1; j++) k.perm[j] = p1 - 1 - (j - p0);
        }
    k.rk = tm::CreateKernel(
        program, ::ozTTgemm::detail::kernel_path("common/kernels/slice_f64_reader.cpp"), all_cores,
        tm::DataMovementConfig{
            .processor = tm::DataMovementProcessor::RISCV_1, .noc = tm::NOC::RISCV_1_default, .compile_args = ra});
    k.wk = tm::CreateKernel(
        program, ::ozTTgemm::detail::kernel_path("ozaki2/kernels/modslice_writer.cpp"), all_cores,
        tm::DataMovementConfig{
            .processor = tm::DataMovementProcessor::RISCV_0, .noc = tm::NOC::RISCV_0_default, .compile_args = wa});
    std::vector<tm::UnpackToDestMode> u2d(64, tm::UnpackToDestMode::Default);
    for (uint32_t idx : {sa::CB_HI, sa::CB_CRAW, sa::CB_SCALE, sa::CB_BRAW, sa::CB_RES01, sa::CB_RES2, oa::CB_DIGIT_HI,
                         oa::CB_DIGIT_LO})
        u2d[idx] = tm::UnpackToDestMode::UnpackToDestFp32;
    // dst_full_sync_en is required: the radix multiplication that makes the digits uses all
    // 8 DST registers. Compile-time arguments: number of moduli S, radix, number of digits
    // ND of A', digits of a residue, whether the output is written as binary16.
    std::vector<uint32_t> cct(oa::SC_COUNT);
    cct[oa::SC_S] = S;
    cct[oa::SC_RDX] = f32_bits(std::ldexp(1.0f, OZ2_DIGIT_BITS));
    cct[oa::SC_NDIGIT] = ND;
    cct[oa::SC_NRDIG] = (uint32_t)OZ2_PARAM.nrdig;
    cct[oa::SC_OUT_HALF] = (uint32_t)OZ_FMT.out_half;
    static_assert(oa::SC_COUNT == 5, "a field was added to SlicerCT: fill it here");
    k.ck = tm::CreateKernel(program, SLICE_KERNEL, all_cores,
                            tm::ComputeConfig{.fp32_dest_acc_en = true,
                                              .dst_full_sync_en = true,
                                              .unpack_to_dest_mode = u2d,
                                              .compile_args = cct,
                                              .defines = {{"OZ_LREG", oz2_lreg(mo) ? "1" : "0"}}});
    return k;
}

// Runtime arguments of the slicing stage, per core. The per-modulus constants (modulus,
// reciprocal, digit weights, radix and method of the digit splitting) are runtime
// arguments (layout: sl_* in kernels/args.h), so another moduli set with the same counts
// does not recompile the kernels. ntot: tiles of one output plane; Ct: tiles per row of
// the operand.
// in_off: first FP64 tile of the input (the band's first row of A); the reader and the
// exponent deltas use beg+in_off, the writer uses the in-band tile number beg.
static void slice_set_args(tt::tt_metal::Program& program, const GridSpan& gs, const Oz2SliceKernels& k,
                           const Ozaki2Moduli& mo, uint32_t ND, uint32_t Sout, uint32_t ntot, uint32_t Ct,
                           const tt::tt_metal::distributed::MeshBuffer& f64B,
                           const tt::tt_metal::distributed::MeshBuffer& dltB,
                           const tt::tt_metal::distributed::MeshBuffer& outB, uint32_t mode, uint32_t in_off) {
    namespace tm = tt::tt_metal;
    namespace oa = oz2_args;
    const uint32_t S = mo.s;
    for (size_t c = 0; c < gs.cores.size(); c++) {
        uint32_t nt = gs.count(c), beg = gs.begin(c);
        std::vector<uint32_t> ca(oa::sl_count(S, ND, OZ2_DIGIT), 0u);
        ca[oa::sl_ntiles()] = nt;
        for (uint32_t i = 0; i < S; i++) {
            ca[oa::sl_mod(S, i)] = f32_bits((float)mo.m[i]);
            ca[oa::sl_rinv(S, i)] = f32_bits(mo.rinv[i]);
            // Weight 2^(20(j+1)) mod m of digit d_{j+1} of A' (j = 0..ND-2).
            const float wt[OZ2_MAXDIGIT - 1] = {mo.c0[i], mo.c1[i], mo.c2[i], mo.c3[i]};
            for (uint32_t j = 0; j + 1 < ND; j++) ca[oa::sl_weight(S, j, i)] = f32_bits(wt[j]);
            if constexpr (OZ2_DIGIT) {
                // Radix of the digit splitting and the digit-making mode (Oz2XMode in
                // kernels/digit_limits.h, passed as a float value), followed by the number
                // of balanced digits (0 unless the modulus uses balanced n digits).
                ca[oa::sl_q(S, ND, i)] = f32_bits((float)mo.q[i]);
                ca[oa::sl_qinv(S, ND, i)] = f32_bits(1.0f / (float)mo.q[i]);
                const Oz2XMode xm = oz2_xmode(mo.mode[i]);
                TT_FATAL(xm < OZ2_XMODE_COUNT,
                         "build_slice: modulus {} has splitting method {}, which the slicer does not know", mo.m[i],
                         mo.mode[i]);
                ca[oa::sl_xmode(S, ND, i)] = f32_bits((float)xm);
                ca[oa::sl_ndig(S, ND, i)] = (uint32_t)oz2_bal_digits(mo.m[i], OZ2_PARAM.digit_bound, OZ2_PARAM.nd());
            }
        }
        // Exponent deltas: per row for A (mode 0: tile number divided by Ct), per column
        // for B (mode 1: tile number modulo Ct).
        tm::SetRuntimeArgs(
            program, k.rk, gs.cores[c],
            f64_reader_rt((uint32_t)f64B.address(), (uint32_t)dltB.address(), nt, beg + in_off, Ct, mode));
        tm::SetRuntimeArgs(program, k.ck, gs.cores[c], ca);
        std::vector<uint32_t> wr(oa::sw_count(k.layout, Sout));
        wr[oa::SW_DST_ADDR] = (uint32_t)outB.address();
        wr[oa::SW_NUM] = nt;
        wr[oa::SW_START] = beg;
        wr[oa::SW_PLANES] = Sout;
        wr[oa::SW_NTOT] = ntot;
        if (k.layout == oa::LAYOUT_A_CAT) wr[oa::SW_A_KTILES] = Ct;
        if (k.layout == oa::LAYOUT_B_PERM)
            for (uint32_t i = 0; i < Sout; i++) wr[oa::sw_perm(i)] = k.perm[i];
        tm::SetRuntimeArgs(program, k.wk, gs.cores[c], wr);
    }
}

// Build the slicing stage for an operand of R x C elements. ND: number of radix-2^20
// digits of A' (3 to 5, from b). mode: 0 = A, 1 = B. f64B: the FP64 operand; dltB: its
// exponent deltas. Allocates the output planes (out) unless `shared` is given, in which
// case the planes are written there (the A slicers of all bands reuse one buffer); it must
// have the slice tile size and room for the planes. in_off: first FP64 tile of the input.
// The workload is not enqueued.
static Oz2Slice build_slice(std::shared_ptr<tt::tt_metal::distributed::MeshDevice>& md, const Ozaki2Moduli& mo,
                            uint32_t ND, uint32_t R, uint32_t C,
                            std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> f64B,
                            std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> dltB, uint32_t mode,
                            std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> shared = nullptr,
                            uint32_t in_off = 0) {
    namespace tm = tt::tt_metal;
    namespace dist = tt::tt_metal::distributed;
    const uint32_t S = mo.s;
    const uint32_t Rt = R / 32, Ct = C / 32, ntot = Rt * Ct;
    // Tile size of the format that carries the slices (it differs per format, so the DRAM
    // buffer and the circular buffer are sized from the format).
    const uint32_t slice_tile = tt::tile_size(OZ_FMT.slice_out);
    // The written format (slice_out) and the format the GEMM reads (in) differ for INT8
    // (UInt8 / Int8) and FP16 (UInt16 / Float16). The same bytes are reinterpreted, so the
    // tile sizes must agree.
    if (slice_tile != tt::tile_size(OZ_FMT.in))
        throw std::runtime_error("internal error: the slice format and the GEMM input format differ in tile size");
    // Number of output planes: the digit planes counted by the moduli selection (nplane,
    // poff; for INT8 one residue plane per modulus, check_moduli_layout).
    const uint32_t Sout = (uint32_t)mo.nplane;
    // The FP16 slicer converts digits to binary16 bit patterns, except in the branch for
    // balanced n digits. The formats with digit bound 32 never use balanced n digits
    // (oz2_split_mode); if that rule changed, FP32 values would be written into the UInt16
    // buffer unnoticed, so it is checked here.
    if (OZ2_DIGIT && OZ_FMT.out_half)
        for (uint32_t i = 0; i < S; i++)
            TT_FATAL(mo.mode[i] != OZ2_SPLIT_BAL,
                     "build_slice: modulus {} uses balanced n digits in a format written as binary16", mo.m[i]);
    // The formats that select their moduli with the stage-time model allocate the planes
    // from the top of DRAM (see upload_operands in src/ozaki2.cpp).
    auto outB = shared ? shared : mesh_dram_buffer(md, (size_t)Sout * ntot, slice_tile, OZ2_PARAM.awe != 0);
    TT_FATAL(outB->page_size() == slice_tile && outB->num_pages() >= (uint64_t)Sout * ntot,
             "build_slice: the given buffer (page {} B, {} pages) cannot hold {} planes (tile {} B, {} tiles)",
             outB->page_size(), outB->num_pages(), Sout, slice_tile, (uint64_t)Sout * ntot);
    // Slicing is element-wise work per tile: the shape of the core grid hardly matters,
    // but the time is nearly proportional to the number of cores, so the whole compute
    // grid is used and the tiles are spread evenly.
    auto gs = full_grid_span(md, ntot);
    tm::CoreRange all_cores = gs.range();
    dist::MeshWorkload workload;
    auto range = dist::MeshCoordinateRange(md->shape());
    tm::Program program{};
    slice_make_cbs(program, all_cores, ND, slice_tile, oz2_lreg(mo));
    const Oz2SliceKernels k = slice_make_kernels(program, all_cores, mo, ND, Sout, *f64B, *dltB, *outB, mode);
    slice_set_args(program, gs, k, mo, ND, Sout, ntot, Ct, *f64B, *dltB, *outB, mode, in_off);
    workload.add_program(range, std::move(program));
    Oz2Slice s;
    s.workload = std::move(workload);
    s.out = outB;
    s.planes = Sout;
    s.layout = k.layout;
    s.maxg = mo.maxg;
    return s;
}

}  // namespace ozTTgemm::detail::OZTTGEMM_BACKEND_NS
