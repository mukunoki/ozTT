// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <map>
#include <memory>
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
#include "common/f64_asm_host.hpp"
#include "common/kernels/f64_tf.h"
#include "ozaki2/kernels/recon_args.h"

namespace ozTTgemm::detail::OZTTGEMM_BACKEND_NS {

// ===== Stage 3: CRT reconstruction (one pass) =====
// Buffers a reconstruction pass reads and writes.
struct ReconBufs {
    std::shared_ptr<tt::tt_metal::distributed::MeshBuffer>
        in;  // S input planes: residues in FP32, or the sign-magnitude int32 C_i (INT8)
    std::shared_ptr<tt::tt_metal::distributed::MeshBuffer>
        limb[3];  // limb planes; never written by the library's passes (one-tile placeholders)
    std::shared_ptr<tt::tt_metal::distributed::MeshBuffer>
        a128;  // 128-bit fixed point: written by the first of two passes, read by the second
    std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> o64;  // the FP64 output C (tile order)
    std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> dltA,
        dltB;  // exponent deltas of the rows and columns (tau_A*tau_B is added back to the exponent)
    // First output tile of the current band (o64 and the exponent deltas are indexed by
    // tile + out_off; in, limb and a128 hold one band and use in-band numbers).
    uint32_t out_off = 0;
};

// Fallback assembly divides a tile equally between the reader and writer.
// The single-pass SFPU path handles the whole tile in the compute kernel.
constexpr uint32_t OZ2_JSPLIT = 512;

// Append the compile-time arguments that follow the TensorAccessorArgs of the reader and
// the writer (ReaderWriterCT in recon_args.h). final_or_share means "this pass assembles
// FP64" for the writer and "the reader shares the assembly" for the reader;
// role is the role of the pass (ReconRole).
static void append_rw_ct(std::vector<uint32_t>& v, uint32_t final_or_share, recon_args::ReconRole role, bool asm_sfpu) {
    namespace rg = recon_args;
    const size_t o = v.size();
    v.resize(o + rg::CT_COUNT);
    v[o + rg::CT_FINAL_OR_SHARE] = final_or_share;
    v[o + rg::CT_ROLE] = role;
    v[o + rg::CT_PROBE] = 0u;  // diagnostic selector of the kernels; always 0 in the library
    v[o + rg::CT_ASM] = asm_sfpu ? 1u : 0u;
    static_assert(rg::CT_COUNT == 4, "a field was added to ReaderWriterCT: fill it here");
}

// Shape of one reconstruction pass: the values that follow from the pass, the buffers and
// the moduli set, shared by recon_make_cbs, recon_make_kernels and recon_set_args.
struct ReconPassShape {
    bool lreg = false, asm_sfpu = false, res16 = false;
    uint32_t S = 0, Mt = 0, Nt = 0, ntot = 0;  // moduli; tile rows, tile columns and tiles of the processed band
    uint32_t FINAL = 0;                        // this pass assembles FP64 (every role but ROLE_TWO_FIRST)
    recon_args::ReconRole role = recon_args::ROLE_SINGLE;
    const float* rp = nullptr;
    uint32_t NRP = 0;  // reciprocal fragments, [i*nrp + t]
    Oz2ReconCT ct{};   // compile-time arguments of the compute kernel that follow from the moduli set and the pass
    // Destinations of the three limbs (high, middle, low). In the first of two passes
    // number 0 is the 128-bit fixed point.
    std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> out0, out1, out2;
};
// M, N: elements of the processed band (rows) and of the output width.
static ReconPassShape recon_pass_shape(const ReconPass& pass, const ReconBufs& bf, uint32_t M, uint32_t N,
                                       const Ozaki2Moduli& mo) {
    ReconPassShape p;
    p.S = mo.s;
    p.Mt = M / 32;
    p.Nt = N / 32;
    p.ntot = p.Mt * p.Nt;
    p.rp = pass.rp.data();
    p.NRP = pass.nrp;
    p.role = pass.role;
    p.lreg = oz2_lreg(mo);
    p.asm_sfpu = p.lreg && p.role == recon_args::ROLE_SINGLE && pass.limb3;
    p.res16 = bf.in->page_size() == tt::tile_size(tt::DataFormat::UInt16);
    p.FINAL = p.role != recon_args::ROLE_TWO_FIRST ? 1u : 0u;
    // The first of two passes writes the 128-bit fixed point in place of limb 0.
    p.out0 = p.role == recon_args::ROLE_TWO_FIRST ? bf.a128 : bf.limb[0];
    p.out1 = bf.limb[1];
    p.out2 = bf.limb[2];
    // Number of limbs (three for FP64-equivalent and for every pass of the two-pass
    // reconstruction, see oz2_recon_limb3), number of fragments added with tfAddSmall, and
    // the one-digit moduli to be reduced first (oz2_recon_ct in crt.hpp).
    p.ct = oz2_recon_ct(mo, p.rp, p.NRP, OZ2_DIGIT, pass.limb3);
    return p;
}

// Circular buffers of the reconstruction stage (indices in kernels/recon_args.h).
static void recon_make_cbs(tt::tt_metal::Program& program, const tt::tt_metal::CoreRange& all_cores,
                           const ReconPassShape& p) {
    namespace rg = recon_args;
    const uint32_t i32 = tt::tile_size(tt::DataFormat::Int32), f32 = tt::tile_size(tt::DataFormat::Float32);
    auto cbi = [](uint32_t n) { return (tt::CBIndex)n; };
    // The residues of the digit formats arrive as FP32, so the buffer has that format (no
    // conversion); INT8 reads the sign-magnitude int32 of the GEMM stage.
    const tt::DataFormat in_fmt = OZ2_DIGIT ? tt::DataFormat::Float32 : tt::DataFormat::Int32;
    // The reader reserves the S planes of one output tile together and reads them behind
    // one barrier, so the depth must be a multiple of S (a group that wraps around the
    // ring boundary is corrupted); 2S doubles the buffering.
    const auto plane_fmt = p.res16 ? tt::DataFormat::Float16_b : in_fmt;
    make_cb(program, all_cores, cbi(rg::CB_IN), plane_fmt, 2 * p.S, tt::tile_size(plane_fmt));
    if (!OZ2_DIGIT) {  // two mask tiles (the depth is a multiple of 2)
        make_cb(program, all_cores, cbi(rg::CB_MASK), tt::DataFormat::Int32, 4, i32);
    }
    make_cb(program, all_cores, cbi(rg::CB_LIMB), tt::DataFormat::Float32, (p.ct.NLIMB * 4),
            f32);  // a multiple of NLIMB
    if (p.asm_sfpu) {
        make_f64_asm_cbs(program, all_cores, rg::CB_F64, in_fmt);
    } else if (p.FINAL) {  // work area in which the writer assembles FP64
        make_cb(program, all_cores, cbi(rg::CB_F64), tt::DataFormat::Float32, 1, OZ_F64_TILE_BYTES);
        make_cb(program, all_cores, cbi(rg::CB_DLT_A), tt::DataFormat::Int32, 1, f32);
        make_cb(program, all_cores, cbi(rg::CB_DLT_B), tt::DataFormat::Int32, 1, f32);
    }
    if (p.role !=
        rg::ROLE_SINGLE) {  // one tile of 128-bit fixed point: written by the first pass, read by the final pass
        make_cb(program, all_cores, cbi(rg::CB_A128), tt::DataFormat::Float32, 1, OZ2_A128_PAGE);
    }
    // The work areas and the delta tiles are in the L1 of the same core, so the reader
    // sees those of the writer. One word of the handoff of the shared assembly, the
    // address of the limbs. It is a circular buffer only so that both data-movement
    // kernels obtain the same L1 address; nothing is pushed or popped. The two tags are
    // semaphores (they return to 0 at every launch).
    if (!p.asm_sfpu) make_cb(program, all_cores, cbi(rg::CB_SYNC), tt::DataFormat::Int32, 1, rg::SYNC_PAGE);
}

// The three kernels of a reconstruction pass (reader, writer, compute) and the semaphores
// of the handoff. Creation order: reader, writer, semaphores, compute.
struct ReconPassKernels {
    tt::tt_metal::KernelHandle rk = 0, wk = 0, ck = 0;
    uint32_t sem_pub = 0, sem_done = 0;
};
static ReconPassKernels recon_make_kernels(tt::tt_metal::Program& program, const tt::tt_metal::CoreRange& all_cores,
                                           const ReconPassShape& p, const ReconBufs& bf) {
    namespace tm = tt::tt_metal;
    namespace rg = recon_args;
    ReconPassKernels k;

    std::vector<uint32_t> ra, wa;
    tm::TensorAccessorArgs(*bf.in).append_to(ra);
    // Only the fallback reader shares the assembly.
    append_rw_ct(ra, p.asm_sfpu ? 0u : 1u, p.role, p.asm_sfpu);
    tm::TensorAccessorArgs(*p.out0).append_to(wa);
    tm::TensorAccessorArgs(*p.out1).append_to(wa);
    tm::TensorAccessorArgs(*p.out2).append_to(wa);
    append_rw_ct(wa, p.FINAL, p.role, p.asm_sfpu);
    tm::TensorAccessorArgs(*bf.o64).append_to(wa);
    tm::TensorAccessorArgs(*bf.dltA).append_to(wa);
    tm::TensorAccessorArgs(*bf.dltB).append_to(wa);
    tm::TensorAccessorArgs(*bf.a128).append_to(wa);  // read by the final pass of two
    // The reader fetches the S planes of each output tile, recon_crt solves the CRT in
    // fraction form, and the writer stores FP64 (final pass) or the 128-bit fixed point
    // (first of two passes).
    k.rk = tm::CreateKernel(
        program, ::ozTTgemm::detail::kernel_path("ozaki2/kernels/recon_reader.cpp"), all_cores,
        tm::DataMovementConfig{
            .processor = tm::DataMovementProcessor::RISCV_1, .noc = tm::NOC::RISCV_1_default, .compile_args = ra});
    k.wk = tm::CreateKernel(
        program, ::ozTTgemm::detail::kernel_path("ozaki2/kernels/recon_writer.cpp"), all_cores,
        tm::DataMovementConfig{
            .processor = tm::DataMovementProcessor::RISCV_0, .noc = tm::NOC::RISCV_0_default, .compile_args = wa});
    std::vector<tm::UnpackToDestMode> u2d(64, tm::UnpackToDestMode::Default);
    u2d[rg::CB_IN] = tm::UnpackToDestMode::UnpackToDestFp32;
    u2d[f64_asm_args::CB_ASM_DLT] = tm::UnpackToDestMode::UnpackToDestFp32;
    const bool fast_crt = p.lreg && p.ct.NLIMB == 3 && p.ct.NSMALL_FRAG < p.NRP;
    uint32_t single = p.S;
    if (fast_crt) {
        for (uint32_t i = 0; i < p.S; ++i) {
            uint32_t t = 1;
            while (t < p.NRP && p.rp[i * p.NRP + t] == 0.f) ++t;
            if (t == p.NRP) {
                single = i;
                break;
            }
        }
    }

    std::map<std::string, std::string> defs{{"OZ_LREG", p.lreg ? "1" : "0"}};
    TT_FATAL(!p.res16 || (OZ2_DIGIT && p.lreg && p.ct.NLIMB == 3),
             "16-bit residue decoding requires three limbs and LReg");
    if (p.res16) defs["OZ2_RES16"] = "1";
    // Tags of the handoff. Semaphores return to their initial value at every program
    // launch, so enqueuing the same workload again does not see old tags.
    k.sem_pub = p.asm_sfpu ? 0u : tm::CreateSemaphore(program, all_cores, 0);
    k.sem_done = p.asm_sfpu ? 0u : tm::CreateSemaphore(program, all_cores, 0);

    // dst_full_sync_en is required: the triple-float and the work values use all 8 DST
    // registers. With the default half synchronization the packer could still be reading
    // a tile while the next one overwrites registers 4..7.
    k.ck = tm::CreateKernel(
        program, ::ozTTgemm::detail::kernel_path("ozaki2/kernels/recon_crt.cpp"), all_cores,
        tm::ComputeConfig{.fp32_dest_acc_en = true,
                          .dst_full_sync_en = true,
                          .unpack_to_dest_mode = u2d,
                          .compile_args =
                              [&] {
                                  std::vector<uint32_t> v(rg::C_COUNT, 0u);
                                  v[rg::C_S] = p.ct.S;
                                  v[rg::C_NLIMB] = p.ct.NLIMB;
                                  v[rg::C_IN_RESIDUE] = p.ct.IN_RESIDUE;
                                  v[rg::C_NRP] = p.ct.NRP;
                                  v[rg::C_NSMALL_FRAG] = p.ct.NSMALL_FRAG;
                                  v[rg::C_PROBE] = 0u;  // diagnostic selector of the kernel; always 0 in the library
                                  v[rg::C_ASM] = p.asm_sfpu ? 1u : 0u;
                                  v[rg::C_FAST_CRT] = fast_crt;
                                  v[rg::C_SINGLE_FRAG] = single;
                                  v[rg::C_RAWMASK] = p.res16 ? 0u : p.ct.RAWMASK;
                                  return v;
                              }(),
                          .defines = defs});
    return k;
}

// Runtime arguments of a reconstruction pass, per core. The per-modulus constants
// (modulus, reciprocal, CRT coefficient, reciprocal fragments) are runtime arguments (crt_*
// in kernels/recon_args.h); the counts are compile-time arguments.
static void recon_set_args(tt::tt_metal::Program& program, const GridSpan& gs, const ReconPassShape& p,
                           const ReconPassKernels& k, const ReconBufs& bf, const Ozaki2Moduli& mo,
                           const ReconScale& sc) {
    namespace tm = tt::tt_metal;
    const uint32_t S = p.S, NRP = p.NRP, NLIMB = p.ct.NLIMB, ntot = p.ntot, Nt = p.Nt;
    const float* rp = p.rp;
    for (size_t c = 0; c < gs.cores.size(); c++) {
        uint32_t nt = gs.count(c), beg = gs.begin(c);
        // The indices come from the helpers the kernel uses, so the layouts cannot diverge.
        std::vector<uint32_t> ca(recon_args::crt_count(S, NRP, OZ2_DIGIT), 0u);
        ca[recon_args::crt_ntiles()] = nt;
        const uint32_t o = recon_args::crt_asm(S, NRP, OZ2_DIGIT);
        ca[o + recon_args::CRT_EBASE] = (uint32_t)(f64_asm::exp_base(sc.qw, true, false) + sc.sh2);
        ca[o + recon_args::CRT_WHI] = sc.Whi;
        ca[o + recon_args::CRT_WLO] = sc.Wlo;
        for (uint32_t i = 0; i < S; i++) {
            ca[recon_args::crt_mod(S, i)] = f32_bits((float)mo.m[i]);
            ca[recon_args::crt_rinv(S, i)] = f32_bits(mo.rinv[i]);
            ca[recon_args::crt_yi(S, i)] = f32_bits((float)mo.yi[i]);
            // reciprocal fragments: NRP per modulus
            for (uint32_t t = 0; t < NRP; t++) ca[recon_args::crt_frag(S, t, i)] = f32_bits(rp[(size_t)i * NRP + t]);
            if (!OZ2_DIGIT)  // 2^16 mod m is needed only to decode the sign-magnitude int32 (INT8)
                ca[recon_args::crt_m16(S, NRP, i)] = f32_bits(mo.m16[i]);
        }
        // Filled by name (layout in kernels/recon_args.h), not by position.
        using namespace recon_args;
        std::vector<uint32_t> ra_rt(R_COUNT, 0u), wa_rt(W_COUNT, 0u);
        ra_rt[R_IN_ADDR] = (uint32_t)bf.in->address();
        ra_rt[R_NUM] = nt;
        ra_rt[R_START] = beg;
        ra_rt[R_NTOT] = ntot;
        ra_rt[R_S] = S;
        ra_rt[R_MASK] = OZ2_DIGIT ? 0u : 1u;
        ra_rt[R_NLIMB] = NLIMB;
        ra_rt[R_WHI] = sc.Whi;
        ra_rt[R_WLO] = sc.Wlo;
        ra_rt[R_QW] = (uint32_t)sc.qw;
        ra_rt[R_SH2] = (uint32_t)sc.sh2;
        ra_rt[R_JSPLIT] = OZ2_JSPLIT;
        ra_rt[R_SEM_PUB] = k.sem_pub;
        ra_rt[R_SEM_DONE] = k.sem_done;

        wa_rt[W_OUT0] = (uint32_t)p.out0->address();
        wa_rt[W_NUM] = nt;
        wa_rt[W_START] = beg;
        wa_rt[W_OUT1] = (uint32_t)p.out1->address();
        wa_rt[W_OUT2] = (uint32_t)p.out2->address();
        wa_rt[W_NLIMB] = NLIMB;
        wa_rt[W_O64] = (uint32_t)bf.o64->address();
        wa_rt[W_DLT_A] = (uint32_t)bf.dltA->address();
        wa_rt[W_DLT_B] = (uint32_t)bf.dltB->address();
        wa_rt[W_NT] = Nt;
        wa_rt[W_WHI] = sc.Whi;
        wa_rt[W_WLO] = sc.Wlo;
        wa_rt[W_QW] = (uint32_t)sc.qw;
        wa_rt[W_SH2] = (uint32_t)sc.sh2;
        wa_rt[W_A128] = (uint32_t)bf.a128->address();
        wa_rt[W_JLO] = p.asm_sfpu ? 0u : OZ2_JSPLIT;
        wa_rt[W_SEM_PUB] = k.sem_pub;
        wa_rt[W_SEM_DONE] = k.sem_done;
        wa_rt[W_OUT_OFF] = bf.out_off;

        tm::SetRuntimeArgs(program, k.rk, gs.cores[c], ra_rt);
        tm::SetRuntimeArgs(program, k.ck, gs.cores[c], ca);
        tm::SetRuntimeArgs(program, k.wk, gs.cores[c], wa_rt);
    }
}

// Build one reconstruction pass. bf.in holds the S input planes of the processed band:
// the residues in FP32 for the digit formats, the sign-magnitude int32 written by the GEMM
// stage for INT8 (the kernel decodes it). M: rows (elements) of the processed band; N:
// output columns. A pass that assembles FP64 writes o64; the first of two passes adds its
// three limbs to the 128-bit fixed point a128. The workload is not enqueued.
static tt::tt_metal::distributed::MeshWorkload recon_build_pass(
    std::shared_ptr<tt::tt_metal::distributed::MeshDevice>& md, const ReconPass& pass, const ReconBufs& bf, uint32_t M,
    uint32_t N, const Ozaki2Moduli& mo, const ReconScale& sc) {
    namespace tm = tt::tt_metal;
    namespace dist = tt::tt_metal::distributed;
    const ReconPassShape p = recon_pass_shape(pass, bf, M, N, mo);
    // Tiles are spread over the whole compute grid, as in the slicing stage.
    auto gs = full_grid_span(md, p.ntot);
    tm::CoreRange all_cores = gs.range();
    dist::MeshWorkload workload;
    auto range = dist::MeshCoordinateRange(md->shape());
    tm::Program program{};
    recon_make_cbs(program, all_cores, p);
    const ReconPassKernels k = recon_make_kernels(program, all_cores, p, bf);
    recon_set_args(program, gs, p, k, bf, mo, sc);
    workload.add_program(range, std::move(program));
    return workload;
}

}  // namespace ozTTgemm::detail::OZTTGEMM_BACKEND_NS
