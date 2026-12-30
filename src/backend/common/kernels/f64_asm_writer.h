// SPDX-License-Identifier: Apache-2.0
// Stream the exponent deltas to the SFPU and interleave the assembled words for DRAM.
#pragma once

#include "api/dataflow/dataflow_api.h"
#include "f64_tf.h"
#include "f64_asm_proc.h"
#include "f64_asm_args.h"
#include "l1_order.h"

namespace f64_asm_writer {

template <class Redo>
inline void interleave(uint32_t lo, uint32_t hi, uint32_t dst, Redo redo) {
    const tt_l1_ptr uint32_t* l = (const tt_l1_ptr uint32_t*)lo;
    const tt_l1_ptr uint32_t* h = (const tt_l1_ptr uint32_t*)hi;
    tt_l1_ptr uint32_t* d = (tt_l1_ptr uint32_t*)dst;
    for (uint32_t j = 0; j < 1024; j += 4, l += 4, h += 4, d += 8) {
        const uint32_t h0 = h[0], h1 = h[1], h2 = h[2], h3 = h[3], l0 = l[0], l1 = l[1], l2 = l[2], l3 = l[3];
        d[0] = l0; d[1] = h0; d[2] = l1; d[3] = h1; d[4] = l2; d[5] = h2; d[6] = l3; d[7] = h3;
        if (__builtin_expect(h0 == F64_ASM_REDO || h1 == F64_ASM_REDO || h2 == F64_ASM_REDO || h3 == F64_ASM_REDO, 0)) {
            for (uint32_t k = 0; k < 4; k++)
                if (h[k] == F64_ASM_REDO) {
                    const uint64_t u = redo(j + k);
                    d[2 * k] = (uint32_t)u; d[2 * k + 1] = (uint32_t)(u >> 32);
                }
        }
    }
}

template <class ReadDelta, class WaitLimbs, class PopLimbs, class Redo, class Write>
inline void run(uint32_t num, uint32_t f64_base, ReadDelta read_delta, WaitLimbs wait_limbs, PopLimbs pop_limbs, Redo redo, Write write) {
    using namespace f64_asm_args;
    if (!num) return;
    const uint32_t ts = get_tile_size(CB_ASM_DLT), dlt = get_write_ptr(CB_ASM_DLT);
    auto page = [&](uint32_t i) { return dlt + (i & 1u) * 2u * ts; };
    auto fetch = [&](uint32_t i) { cb_reserve_back(CB_ASM_DLT, 2); read_delta(i, page(i), page(i) + ts); };
    static_assert(ASM_DEPTH == 2, "Alternating pages require two output tiles");
    fetch(0);
    noc_async_read_barrier();
    cb_push_back(CB_ASM_DLT, 2);
    for (uint32_t i = 0; i < num; ++i) {
        if (i + 1 < num) {
            fetch(i + 1);
            noc_async_read_barrier();
            cb_push_back(CB_ASM_DLT, 2);
        }
        wait_limbs();
        cb_wait_front(CB_ASM_OUT, 2);
        invalidate_l1_cache();
        const uint32_t lo = get_read_ptr(CB_ASM_OUT), dst = f64_base + (i & 1u) * OZ_F64_TILE_BYTES;
        interleave(lo, lo + ts, dst, [&](uint32_t j) { return redo(page(i), page(i) + ts, j); });
        l1_writes_landed(dst + OZ_F64_TILE_BYTES - 4u);
        cb_pop_front(CB_ASM_OUT, 2);
        pop_limbs();
        noc_async_write_barrier();
        write(i, dst);
    }
    noc_async_write_barrier();
}

}
