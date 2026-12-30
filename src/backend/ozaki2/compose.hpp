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
#include "ozaki2/kernels/args.h"

namespace ozTTgemm::detail::OZTTGEMM_BACKEND_NS {

#ifdef OZ2_DIGITK
// ===== Stage 2.5: composition of the digit partial products (digit formats) =====
// From the GEMM outputs of one modulus (after concatenation) the residue r = D (mod m) is
// formed and written to the plane of the modulus; one-digit moduli do not pass here. The
// composition is linear modulo m, so reducing the digit products first keeps everything
// in FP32 even where |D| would exceed 2^24 (kernels/compose.cpp).
// It is a stage of its own, not fused into the reconstruction, so that the product planes
// are reused for every modulus: one workload is built and enqueued again per modulus with
// other runtime arguments.
struct Oz2Compose {
    tt::tt_metal::distributed::MeshWorkload workload;
    tt::tt_metal::distributed::MeshCoordinateRange range{tt::tt_metal::distributed::MeshCoordinate(0, 0),
                                                         tt::tt_metal::distributed::MeshCoordinate(0, 0)};
    tt::tt_metal::KernelHandle rk = 0, wk = 0, ck = 0;
    // The input and output buffers are fixed at construction: the accessors (compile-time
    // arguments) are made from them. With chunking the driver passes the address of the
    // product buffer as the output (to store partial sums); that is valid only when both
    // buffers give identical accessor arguments, page size and buffer type, which is
    // checked at construction and kept in out_accepts_in. Only addresses are kept, so that
    // this object does not keep the buffers alive.
    uint32_t in_addr = 0, out_addr = 0;
    bool out_accepts_in = false;  // the writer may be given the address of the input buffer
    GridSpan grid;
};
// ntot: tiles of one plane. Dbuf: product planes (input). outB: residue planes (output).
// np_lcm: depth of the input circular buffer (compose_cb_depth in plan.hpp).
static Oz2Compose build_compose(std::shared_ptr<tt::tt_metal::distributed::MeshDevice>& md, uint32_t ntot,
                                std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> Dbuf,
                                std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> outB, uint32_t np_lcm,
                                bool lreg) {
    namespace tm = tt::tt_metal;
    namespace dist = tt::tt_metal::distributed;
    namespace oa = oz2_args;
    const uint32_t f32 = tt::tile_size(tt::DataFormat::Float32);
    auto gs = full_grid_span(md, ntot);
    tm::CoreRange all_cores = gs.range();
    dist::MeshWorkload workload;
    auto range = dist::MeshCoordinateRange(md->shape());
    tm::Program program{};
    // CB_PLANE_IN receives the GEMM outputs of one modulus per output tile. Its depth must
    // be a common multiple of the group sizes, or a group that wraps around the ring
    // boundary is corrupted.
    make_cb(program, all_cores, (tt::CBIndex)oa::CB_PLANE_IN, tt::DataFormat::Float32, np_lcm, f32);
    const bool res16 = outB->page_size() == tt::tile_size(tt::DataFormat::UInt16);
    const auto fmt = res16 ? tt::DataFormat::UInt16 : tt::DataFormat::Float32;
    make_cb(program, all_cores, (tt::CBIndex)oa::CB_PLANE_OUT, fmt, 4, tt::tile_size(fmt));
    std::map<std::string, std::string> defs{{"OZ_LREG", lreg ? "1" : "0"}};
    TT_FATAL(!res16 || lreg, "16-bit residue composition requires LReg");
    if (res16) defs["OZ2_RES16"] = "1";
    std::vector<uint32_t> ra, wa;
    // Plane j is at tile j*ntot+g; the plane reader reads the planes of one output tile.
    tm::TensorAccessorArgs(*Dbuf).append_to(ra);
    tm::TensorAccessorArgs(*outB).append_to(wa);
    // The writer stores residue planes one after the other (LAYOUT_PLANES).
    {
        const size_t o = wa.size();
        wa.resize(o + oa::SW_CT_COUNT);
        wa[o + oa::SW_CT_LAYOUT] = oa::LAYOUT_PLANES;
    }
    auto rk = tm::CreateKernel(
        program, ::ozTTgemm::detail::kernel_path("ozaki2/kernels/plane_reader.cpp"), all_cores,
        tm::DataMovementConfig{
            .processor = tm::DataMovementProcessor::RISCV_1, .noc = tm::NOC::RISCV_1_default, .compile_args = ra});
    auto wk = tm::CreateKernel(
        program, ::ozTTgemm::detail::kernel_path("ozaki2/kernels/modslice_writer.cpp"), all_cores,
        tm::DataMovementConfig{
            .processor = tm::DataMovementProcessor::RISCV_0, .noc = tm::NOC::RISCV_0_default, .compile_args = wa});
    std::vector<tm::UnpackToDestMode> u2d(64, tm::UnpackToDestMode::Default);
    u2d[oa::CB_PLANE_IN] = tm::UnpackToDestMode::UnpackToDestFp32;
    // dst_full_sync_en is required: the composition uses DST registers 0..6.
    auto ck = tm::CreateKernel(program, ::ozTTgemm::detail::kernel_path("ozaki2/kernels/compose.cpp"), all_cores,
                               tm::ComputeConfig{.fp32_dest_acc_en = true,
                                                 .dst_full_sync_en = true,
                                                 .unpack_to_dest_mode = u2d,
                                                 .compile_args = {},
                                                 .defines = defs});
    Oz2Compose c;
    c.rk = rk;
    c.wk = wk;
    c.ck = ck;
    c.range = range;
    c.in_addr = (uint32_t)Dbuf->address();
    c.out_addr = (uint32_t)outB->address();
    {
        std::vector<uint32_t> ai, ao;
        tm::TensorAccessorArgs(*Dbuf).append_to(ai);
        tm::TensorAccessorArgs(*outB).append_to(ao);
        c.out_accepts_in = ai == ao && Dbuf->page_size() == outB->page_size() &&
                           Dbuf->device_local_config().buffer_type == outB->device_local_config().buffer_type;
    }
    c.grid = gs;
    // compose_set_args fills the runtime arguments per modulus; here only their shape is set.
    for (auto& core : c.grid.cores) {
        tm::SetRuntimeArgs(program, rk, core, std::vector<uint32_t>(oa::PR_COUNT, 0u));
        tm::SetRuntimeArgs(program, ck, core, std::vector<uint32_t>(oa::CP_COUNT, 0u));
        tm::SetRuntimeArgs(program, wk, core, std::vector<uint32_t>(oa::sw_count(oa::LAYOUT_PLANES, 1u), 0u));
    }
    workload.add_program(range, std::move(program));
    c.workload = std::move(workload);
    return c;
}

// Set the runtime arguments of the composition stage for modulus s (nothing is enqueued):
// compose the input planes [in0, in0+jn) and write plane out_plane of the buffer at
// out_addr. With `unit` every coefficient is 1 (adding partial sums); otherwise the
// coefficients of the GEMM outputs j0..j0+jn-1 are used (one per output, oz2_product_groups
// in products.hpp). The high coefficient of `unit` is 2^12 mod m (OZ2_COMPOSE_SPLIT), which is
// coefficient 1 for the 2^12-split method.
static void compose_set_args(Oz2Compose& c, const Ozaki2Moduli& mo, uint32_t s, uint32_t j0, uint32_t jn, bool unit,
                             uint32_t in0, uint32_t out_addr, uint32_t out_plane) {
    namespace tm = tt::tt_metal;
    namespace oa = oz2_args;
    tm::Program& prog = c.workload.get_programs().at(c.range);
    Oz2ProductGroup gr[OZ2_MAXPROD];
    oz2_product_groups(mo.m[s], gr, OZ2_PARAM.digit_bound, OZ2_PARAM.nd(), mo.maxg_m[s]);
    float cb[OZ2_MAXPROD], ch[OZ2_MAXPROD];
    for (uint32_t j = 0; j < jn; j++) {
        cb[j] = unit ? 1.f : gr[j0 + j].coeff_lo;
        ch[j] = unit ? (float)(OZ2_COMPOSE_SPLIT % mo.m[s]) : gr[j0 + j].coeff_hi;
    }
    for (size_t i = 0; i < c.grid.cores.size(); i++) {
        auto& core = c.grid.cores[i];
        uint32_t nt = c.grid.count(i), beg = c.grid.begin(i);
        // Plane reader: the input planes [in0, in0+jn) per output tile (PlaneReaderRT in kernels/args.h).
        std::vector<uint32_t> ra(oa::PR_COUNT, 0u);
        ra[oa::PR_IN_ADDR] = c.in_addr;
        ra[oa::PR_NUM] = nt;
        ra[oa::PR_START] = in0 * c.grid.ntiles + beg;
        ra[oa::PR_NTOT] = c.grid.ntiles;
        ra[oa::PR_NPLANES] = jn;
        tm::SetRuntimeArgs(prog, c.rk, core, ra);
        // The number of runtime arguments of a kernel is fixed, so the coefficients always
        // occupy OZ2_MAXPROD slots and the rest is zero (ComposeRT in kernels/args.h).
        // Whether the products are reduced first is fold_first of the moduli selection.
        std::vector<uint32_t> ca(oa::CP_COUNT, 0u);
        ca[oa::CP_NTILES] = nt;
        ca[oa::CP_NP] = jn;
        ca[oa::CP_MOD] = f32_bits((float)mo.m[s]);
        ca[oa::CP_RINV] = f32_bits(mo.rinv[s]);
        ca[oa::CP_FOLD_FIRST] = mo.fold_first ? 1u : 0u;
        for (uint32_t j = 0; j < jn; j++) {
            ca[oa::cp_coeff_lo(j)] = f32_bits(cb[j]);
            ca[oa::cp_coeff_hi(j)] = f32_bits(ch[j]);
        }
        tm::SetRuntimeArgs(prog, c.ck, core, ca);
        // Output: one plane (LAYOUT_PLANES); the start position carries the plane.
        std::vector<uint32_t> wr(oa::sw_count(oa::LAYOUT_PLANES, 1u));
        wr[oa::SW_DST_ADDR] = out_addr;
        wr[oa::SW_NUM] = nt;
        wr[oa::SW_START] = out_plane * c.grid.ntiles + beg;
        wr[oa::SW_PLANES] = 1u;
        wr[oa::SW_NTOT] = c.grid.ntiles;
        tm::SetRuntimeArgs(prog, c.wk, core, wr);
    }
}
#endif

}  // namespace ozTTgemm::detail::OZTTGEMM_BACKEND_NS
