// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <memory>
#include <utility>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/constants.hpp>
#include <tt-metalium/tt_metal.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/distributed.hpp>
#include "ozaki2/plan.hpp"
#include "backend_interface.hpp"
#include "common/mcast_gemm.hpp"

namespace ozTTgemm::detail::OZTTGEMM_BACKEND_NS {

// A nonzero Horner shape fuses digit groups. A low product (ll) is
// consumed only by the separate square cross-product kernel.
struct Oz2Fold {
    uint32_t m = 0, q = 0;
    bool mid = false;
    std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> ll{};
    uint32_t dLL = 0, ll_batch = 0;
    gemm_args::Horner horner{};
};

// ===== Stage 2: one output panel, possibly fusing several digit products =====
// Computes one output panel of M x N elements (M = panel rows; N is implied by the
// configuration g) over the whole inner dimension K in one launch, and writes it directly
// into the persistent buffer Cbuf. All eight formats use this function; what is carried
// (residue planes or digit planes) differs, the launch does not.
//   dA, dB  tile offsets of the panel in the A and B slice buffers
//   Ntg     tiles per row of Cbuf (the whole output width); dW: tile offset of the panel
//           origin in Cbuf (plane and panel position)
//   KsA     row stride of A in tiles (0: K/32). With concatenation the A buffer is the
//           digit planes side by side along K, and K is the length g*Kt of the g
//           concatenated digit products.
// The panels bound the output block per core, and therefore the L1 use. The output stays
// on the device, so the composition and reconstruction stages read it directly. The
// workload is not enqueued.
static tt::tt_metal::distributed::MeshWorkload gemm_build_partial(
    std::shared_ptr<tt::tt_metal::distributed::MeshDevice>& md, const OptConfig& g,
    std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> Abuf,
    std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> Bbuf, uint32_t dA, uint32_t dB, uint32_t M, uint32_t K,
    std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> Cbuf, uint32_t Ntg, uint32_t dW, uint32_t KsA,
    const Oz2Fold& fold) {
    namespace tm = tt::tt_metal;
    namespace dist = tt::tt_metal::distributed;
    dist::MeshWorkload workload;
    auto device_range = dist::MeshCoordinateRange(md->shape());
    tm::Program program{};
    const uint32_t Mt = M / tt::constants::TILE_HEIGHT, Kt = K / tt::constants::TILE_WIDTH;
    const uint32_t KtS = KsA ? KsA : Kt;  // row stride of A; the program is built for this width
    TT_FATAL(KtS >= Kt, "gemm_build_partial: the row stride {} of A is shorter than K {}", KtS, Kt);
    const bool horner = fold.horner.digits != 0;
    const bool sq_horner = horner && OZ_FMT_ID == OzFmt::BFP8;
    TT_FATAL(
        !sq_horner || (fold.horner.digits == 2 && fold.horner.keys == 2 && fold.q * fold.q == fold.m && (fold.m & 1)),
        "gemm_build_partial: invalid square Horner layout");
    TT_FATAL(!horner || ((!fold.mid || sq_horner) && !fold.ll && fold.q > 0 &&
                         (fold.horner.keys == fold.horner.digits || fold.horner.keys == 2 * fold.horner.digits - 1)),
             "gemm_build_partial: invalid Horner digit count or group count");
    const uint32_t num_blocks = Kt / g.bw * (horner ? fold.horner.terms() : 1u);
    const uint32_t span = Kt * (horner ? fold.horner.digits : 1u);
    TT_FATAL(span <= KtS, "gemm_build_partial: digit span exceeds the row stride of A");

    // The program is assembled by the code shared with scheme I (spill_gemm_spec and
    // build_mcast_gemm in common/mcast_gemm.hpp). The digit formats accumulate in FP32
    // and their output is read as Float32 holding exact integers; INT8 accumulates in
    // sign-magnitude int32 (OZ_FMT.out). The reader reads A as Mt x Kt tiles and B as
    // Kt x Ntg; the writer uses the row stride Ntg and starts at dW. The partial sums
    // along K are accumulated in L1 and read back once after the last K block.
    SpillOpts so;
    so.in_fmt = OZ_FMT.in;
    so.acc_fmt = OZ_FMT.out;
    so.fidelity = oz2_fidelity();
    McastGemmSpec spec = spill_gemm_spec(g, Kt, so);
    spill_check_run(num_blocks, false, 0u);
    spec.compute_rt = spill_compute_rt(num_blocks);  // the compute kernel receives the number of K blocks at run time
    const bool res16 = Cbuf->page_size() == tt::tile_size(tt::DataFormat::UInt16);
    const bool fold_one = res16 && !horner && !fold.ll;
    if (res16) {
        spec.c16_fmt = tt::DataFormat::UInt16;
        spec.ccfg.defines["OZ2_RES16"] = "1";
    }
    if (fold_one || horner || fold.mid || fold.ll) {
        const uint32_t mid_mod = fold.m;
        namespace ga = gemm_args;
        TT_FATAL(OZ2_DIGIT && so.acc_fmt == tt::DataFormat::Float32 && mid_mod >= 5 &&
                     (fold_one || horner || num_blocks % 2 == 0),
                 "gemm_build_partial: invalid modular reduction (modulus {}, {} blocks)", mid_mod, num_blocks);
        if (fold_one) spec.ccfg.defines["OZ2_FOLD_ONE"] = "1";
        if (fold.mid) spec.ccfg.defines["OZ2_MID_FOLD"] = "1";
        spec.compute_rt.resize(ga::CR_MID_COUNT);
        spec.compute_rt[ga::CR_MID_MOD] = f32_bits((float)mid_mod);
        spec.compute_rt[ga::CR_MID_INV] = f32_bits(1.0f / (float)mid_mod);
        if (horner || fold.ll) {
            spec.compute_rt.resize(ga::CR_SQ_COUNT);
            spec.compute_rt[ga::CR_SQ_BASE] = f32_bits((float)fold.q);
        }
        if (horner) {
            if (sq_horner) spec.ccfg.defines["OZ2_HORNER_SQ"] = "1";
            spec.ccfg.defines["OZ2_HORNER"] = std::to_string(fold.horner.digits);
            spec.ccfg.defines["OZ2_KEYS"] = std::to_string(fold.horner.keys);
        }
        if (fold.ll) {
            const uint32_t nt = g.sh * g.sw;
            TT_FATAL(fold.q * fold.q == fold.m && nt * 2 <= mcast_dst_tiles(spec.ccfg),
                     "gemm_build_partial: invalid square radix or DST capacity");
            const uint64_t end = fold.dLL + (uint64_t)(Mt - 1) * Ntg + g.cc * g.pn;
            TT_FATAL(fold.ll != Cbuf && end <= fold.ll->size() / spec.out_tile,
                     "gemm_build_partial: invalid low-product range or output alias");
            spec.ll = fold.ll;
            spec.dLL = fold.dLL;
            spec.ll_batch = fold.ll_batch;
            spec.ccfg.defines["OZ2_COMPOSE_SQ"] = "1";
            spec.extra_cbs.push_back(
                {(tt::CBIndex)ga::CB_S, tt::DataFormat::Float32, 2u * spec.ll_batch * nt, spec.out_tile});
            spec.ccfg.unpack_to_dest_mode[ga::CB_S] = tm::UnpackToDestMode::UnpackToDestFp32;
            mcast_check_l1(g, spec, "ozaki2 compose");
        }
    }
    spec.dA = dA;
    spec.dB = dB;
    spec.dW = dW;
    McastGemm mg = build_mcast_gemm(program, md, g, Mt, Ntg, KtS, Abuf, Bbuf, Cbuf, spec);
    // The number of K blocks of the readers (RA_NUM_BLOCKS) and of the compute kernel
    // (CR_NUM_BLOCKS) must agree, or the side with more blocks waits forever. The ranges
    // read must lie inside the A and B buffers (A: Mt rows of stride KtS, Kt tiles along
    // K; B: Kt rows of stride Ntg).
    {
        namespace ma = mcast_args;
        namespace ga = gemm_args;
        TT_FATAL(Kt % g.bw == 0 && spec.compute_rt.size() > ga::CR_NUM_BLOCKS &&
                     spec.compute_rt[ga::CR_NUM_BLOCKS] == num_blocks,
                 "gemm_build_partial: {} K blocks (bw={}, Kt={}) do not match the {} of the compute kernel", num_blocks,
                 g.bw, Kt, spec.compute_rt.size() > ga::CR_NUM_BLOCKS ? spec.compute_rt[ga::CR_NUM_BLOCKS] : 0u);
        const uint64_t ta = Abuf->size() / tt::tile_size(OZ_FMT.in), tb = Bbuf->size() / tt::tile_size(OZ_FMT.in);
        TT_FATAL((uint64_t)dA + (uint64_t)(Mt - 1) * KtS + span <= ta,
                 "gemm_build_partial: the range read from A is outside its buffer ({} tiles)", ta);
        TT_FATAL(((uint64_t)dB / Ntg + span) * Ntg <= tb,
                 "gemm_build_partial: rows {}..{} read from B are outside its buffer ({} rows)", dB / Ntg,
                 dB / Ntg + span, tb / Ntg);
        for (const auto& e : mg.cores)
            TT_FATAL(e.ra[ma::RA_NUM_BLOCKS] == KtS / g.bw,
                     "gemm_build_partial: the reader was built with {} blocks (expected {})", e.ra[ma::RA_NUM_BLOCKS],
                     KtS / g.bw);
    }
    if (KtS / g.bw != num_blocks) {
        // The program was built for the row stride KtS; along K only the first Kt tiles
        // (num_blocks K blocks) are read (McastGemm::retarget_k). The writer arguments are
        // those of the construction. The replaced reader arguments go to the A side and
        // the B side, so B is supplied for num_blocks blocks as well.
        for (const auto& e : mg.cores) {
            auto wa = mcast_writer_args((uint32_t)Cbuf->address(), Ntg, g.pm, g.pn, g.sh, g.sw, (uint32_t)e.core.x,
                                        (uint32_t)e.core.y, dW, 0u);
            mg.retarget_k(program, e, 0u, 0u, num_blocks, wa);
        }
    }
    workload.add_program(device_range, std::move(program));
    return workload;
}

}  // namespace ozTTgemm::detail::OZTTGEMM_BACKEND_NS
