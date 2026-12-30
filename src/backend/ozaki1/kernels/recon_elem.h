// SPDX-License-Identifier: Apache-2.0
// Assemble one reconstructed element in the data movement path.
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "../../common/kernels/f64_tf.h"
#include "../../common/kernels/l1_order.h"
#include "args.h"

namespace recon1_elem {

template <bool POW2W>
inline void assemble_range(uint32_t hi, uint32_t mid, uint32_t lo, uint32_t ap, uint32_t bp, uint32_t op,
                           uint32_t j0, uint32_t j1, uint32_t Whi, uint32_t Wlo, int32_t qw) {
    volatile tt_l1_ptr uint32_t* ph = (volatile tt_l1_ptr uint32_t*)hi;
    volatile tt_l1_ptr uint32_t* pm = (volatile tt_l1_ptr uint32_t*)mid;
    volatile tt_l1_ptr uint32_t* pl = (volatile tt_l1_ptr uint32_t*)lo;
    volatile tt_l1_ptr int32_t*  da = (volatile tt_l1_ptr int32_t*)ap;
    volatile tt_l1_ptr int32_t*  db = (volatile tt_l1_ptr int32_t*)bp;
    volatile tt_l1_ptr uint32_t* po = (volatile tt_l1_ptr uint32_t*)op;
    for (uint32_t j = j0; j < j1; ++j) {
        const int32_t g = -(da[j] + db[j]);
        const uint64_t u = assemble_tf_f64_fast<POW2W>(ph[j], pm[j], pl[j], g, Whi, Wlo, qw);
        po[2 * j]     = (uint32_t)u;
        po[2 * j + 1] = (uint32_t)(u >> 32);
    }
}

template <bool SHARE, bool POW2W, class Fetch>
inline void reader_loop(uint32_t start_id, uint32_t num_tiles, uint32_t rt0, Fetch fetch) {
    using namespace oz1_args;
    const uint32_t end_id = start_id + num_tiles;
    if constexpr (!SHARE) {
        for (uint32_t i = start_id; i < end_id; ++i) fetch(i);
        return;
    }
    const uint32_t jsplit = get_arg_val<uint32_t>(rt0 + RS_JSPLIT);
    const uint32_t Whi = get_arg_val<uint32_t>(rt0 + RS_WHI);
    const uint32_t Wlo = get_arg_val<uint32_t>(rt0 + RS_WLO);
    const int32_t  qw  = (int32_t)get_arg_val<uint32_t>(rt0 + RS_QW);
    volatile tt_l1_ptr uint32_t* pub  = (volatile tt_l1_ptr uint32_t*)get_semaphore(get_arg_val<uint32_t>(rt0 + RS_SEM_PUB));
    volatile tt_l1_ptr uint32_t* done = (volatile tt_l1_ptr uint32_t*)get_semaphore(get_arg_val<uint32_t>(rt0 + RS_SEM_DONE));
    volatile tt_l1_ptr uint32_t* sy = (volatile tt_l1_ptr uint32_t*)get_write_ptr(CB_RSYNC);
    const uint32_t op = get_write_ptr(CB_F64), ap = get_write_ptr(CB_DLT_A), bp = get_write_ptr(CB_DLT_B);
    if (num_tiles) fetch(start_id);
    for (uint32_t i = start_id; i < end_id; ++i) {
        if (i + 1 < end_id) fetch(i + 1);
        const uint32_t tag = i - start_id + 1;
        do { invalidate_l1_cache(); } while (*pub != tag);
        invalidate_l1_cache();
        assemble_range<POW2W>(sy[RSYNC_HI], sy[RSYNC_MID], sy[RSYNC_LO], ap, bp, op, 0, jsplit, Whi, Wlo, qw);
        l1_writes_landed(op + 8u * jsplit - 4u);
        *done = tag;
    }
}

}
