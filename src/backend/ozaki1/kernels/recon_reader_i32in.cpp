// SPDX-License-Identifier: Apache-2.0
// recon_reader_i32in.cpp
#include "api/dataflow/dataflow_api.h"
#include "../../common/kernels/l1_order.h"
#include "recon_read.h"
#include "recon_elem.h"
#include "args.h"
using namespace oz1_args;

constexpr uint32_t SIGNMAG = get_compile_time_arg_val(RI_CT_SIGNMAG);
constexpr uint32_t MHI = SIGNMAG ? 0x7FFFFF00u : 0xFFFFFF00u;
constexpr uint32_t MLO = 0x000000FFu;

void kernel_main() {
    uint32_t src_addr = get_arg_val<uint32_t>(RR_SRC_ADDR);
    uint32_t num_tiles = get_arg_val<uint32_t>(RR_NUM);
    uint32_t start_id = get_arg_val<uint32_t>(RR_START);
    uint32_t ndiag = get_arg_val<uint32_t>(RR_NDIAG);
    uint32_t slot_stride = get_arg_val<uint32_t>(RR_SLOT_STRIDE);
    // No accumulation input (RR_ACC_* of the FP32-input path) is received: this path is the final stage of
    // the deferred reconstruction and runs only once, after the accumulation in the K direction has been
    // done in Int32 inside the GEMM.

    constexpr uint32_t cb_mask = CB_MASK;
    constexpr auto s_args = TensorAccessorArgs<RI_CT_COUNT>();
    const auto s = TensorAccessor(s_args, src_addr);
    const uint32_t tb = get_tile_size(CB_RECON_IN);

    // The two mask tiles for the split are built once in the L1 of this core. They are constants, so they
    // need not be placed in DRAM or sent from the host (by specification there is no communication between
    // the transfer of A and B and the return of C). Building them once also avoids reading two tiles
    // from DRAM for every output tile.
    {
        cb_reserve_back(cb_mask, 2);
        volatile tt_l1_ptr uint32_t* mp = (volatile tt_l1_ptr uint32_t*)get_write_ptr(cb_mask);
        for (uint32_t z = 0; z < 1024; ++z) { mp[z] = MHI; mp[1024 + z] = MLO; }
        // Hand the masks to the compute side only after they have landed in L1 (l1_order.h)
        l1_writes_landed((uint32_t)&mp[2047]);
        cb_push_back(cb_mask, 2);
    }
    constexpr uint32_t CT0 = s_args.next_compile_time_args_offset();
    recon1_elem::reader_loop<get_compile_time_arg_val(CT0 + RS_CT_SHARE) != 0, get_compile_time_arg_val(CT0 + RS_CT_POW2W) != 0>(
        start_id, num_tiles, RR_I32_COUNT,
        [&](uint32_t i) { recon_read_diags(s, i, ndiag, slot_stride, tb); });
}
