// SPDX-License-Identifier: Apache-2.0
// recon_reader_f32in.cpp
#include "api/dataflow/dataflow_api.h"
#include "recon_read.h"
#include "recon_elem.h"
#include "args.h"
using namespace oz1_args;

void kernel_main() {
    uint32_t src_addr = get_arg_val<uint32_t>(RR_SRC_ADDR);
    uint32_t num_tiles = get_arg_val<uint32_t>(RR_NUM);
    uint32_t start_id = get_arg_val<uint32_t>(RR_START);
    uint32_t ndiag = get_arg_val<uint32_t>(RR_NDIAG);
    uint32_t slot_stride = get_arg_val<uint32_t>(RR_SLOT_STRIDE);
    uint32_t acc_hi = get_arg_val<uint32_t>(RR_ACC_HI);   // 0 means no accumulation
    uint32_t acc_mid = get_arg_val<uint32_t>(RR_ACC_MID);
    uint32_t acc_lo = get_arg_val<uint32_t>(RR_ACC_LO);

    constexpr uint32_t cb_acc = CB_ACC;
    constexpr auto s_args = TensorAccessorArgs<0>();
    const auto s = TensorAccessor(s_args, src_addr);
    constexpr auto h_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    const auto ah = TensorAccessor(h_args, acc_hi);
    constexpr auto m_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    const auto am = TensorAccessor(m_args, acc_mid);
    constexpr auto l_args = TensorAccessorArgs<m_args.next_compile_time_args_offset()>();
    const auto al = TensorAccessor(l_args, acc_lo);
    const uint32_t tb = get_tile_size(CB_RECON_IN);

    constexpr uint32_t CT0 = l_args.next_compile_time_args_offset();
    auto fetch = [&](uint32_t i) {
        recon_read_diags(s, i, ndiag, slot_stride, tb);   // ndiag tiles in diagonal order (d = 0..L)
        if (acc_hi) {   // accumulation up to the previous block (order hi, mid, lo)
            cb_reserve_back(cb_acc, 3);
            uint32_t la = get_write_ptr(cb_acc);
            noc_async_read_tile(i, ah, la);
            noc_async_read_tile(i, am, la + tb);
            noc_async_read_tile(i, al, la + 2 * tb);
            noc_async_read_barrier();
            cb_push_back(cb_acc, 3);
        }
    };
    recon1_elem::reader_loop<get_compile_time_arg_val(CT0 + RS_CT_SHARE) != 0, get_compile_time_arg_val(CT0 + RS_CT_POW2W) != 0>(
        start_id, num_tiles, RR_COUNT, fetch);
    }
