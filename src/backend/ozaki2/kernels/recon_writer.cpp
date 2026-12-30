// SPDX-License-Identifier: Apache-2.0
// recon_writer.cpp
#include "api/dataflow/dataflow_api.h"
#include "../../common/kernels/f64_tf.h"
#include "recon_args.h"
#include "recon_elem.h"
#include "../../common/kernels/f64_asm_writer.h"
#include "../../common/kernels/l1_order.h"
using namespace recon_args;

constexpr uint32_t cb_out = CB_LIMB;
constexpr uint32_t cb_f64 = CB_F64;    // scratch: FP64 tile (OZ_F64_TILE_BYTES)
constexpr uint32_t cb_sync = CB_SYNC;  // handoff with the reader (one word, limb address; SYNC_PAGE B)
constexpr uint32_t cb_da  = CB_DLT_A;  // scratch: row exponent deltas
constexpr uint32_t cb_db  = CB_DLT_B;  // scratch: column exponent deltas
// Scratch: one tile of 128-bit fixed point (OZ_A128_TILE_BYTES). The first pass writes it; in the
// final pass it holds what was read
constexpr uint32_t cb_q   = CB_A128;

void kernel_main() {
    const uint32_t a0    = get_arg_val<uint32_t>(W_OUT0);
    const uint32_t num   = get_arg_val<uint32_t>(W_NUM);
    const uint32_t start = get_arg_val<uint32_t>(W_START);
    const uint32_t a1    = get_arg_val<uint32_t>(W_OUT1);
    const uint32_t a2    = get_arg_val<uint32_t>(W_OUT2);
    const uint32_t nlimb = get_arg_val<uint32_t>(W_NLIMB);
    const uint32_t o64   = get_arg_val<uint32_t>(W_O64);
    const uint32_t dAa   = get_arg_val<uint32_t>(W_DLT_A);
    const uint32_t dBa   = get_arg_val<uint32_t>(W_DLT_B);
    const uint32_t Nt    = get_arg_val<uint32_t>(W_NT);
    const uint32_t Whi   = get_arg_val<uint32_t>(W_WHI);
    const uint32_t Wlo   = get_arg_val<uint32_t>(W_WLO);
    const int32_t  qw    = (int32_t)get_arg_val<uint32_t>(W_QW);
    const int32_t  sh2   = (int32_t)get_arg_val<uint32_t>(W_SH2);   // 2*(b-(ND-1)*G)
    const uint32_t q0a   = get_arg_val<uint32_t>(W_A128);
    // Sharing of the assembly: the elements below jlo have been done by the reader (recon_reader.cpp).
    // Without sharing, jlo=0 and all 1024 elements are assembled here.
    const uint32_t jlo   = get_arg_val<uint32_t>(W_JLO);
    // First tile of the band: o64 and the row and column exponent deltas are addressed with the index
    // g + off over the whole C (the limbs and a128 are containers for a single band and keep g).
    // off is a multiple of Nt (the bands are cut along rows), so the column exponent delta index
    // (g + off) % Nt is the same as g % Nt
    const uint32_t off   = get_arg_val<uint32_t>(W_OUT_OFF);
    // The tags are kept in semaphores: only the semaphores return to their initial value at every
    // program launch, while the contents of a CB persist across launches (see the note in
    // recon_reader.cpp).
    volatile tt_l1_ptr uint32_t* pub =
        (volatile tt_l1_ptr uint32_t*)get_semaphore(get_arg_val<uint32_t>(W_SEM_PUB));
    volatile tt_l1_ptr uint32_t* done =
        (volatile tt_l1_ptr uint32_t*)get_semaphore(get_arg_val<uint32_t>(W_SEM_DONE));

    constexpr auto t0a = TensorAccessorArgs<0>();
    const auto o0 = TensorAccessor(t0a, a0);
    constexpr auto t1a = TensorAccessorArgs<t0a.next_compile_time_args_offset()>();
    const auto o1 = TensorAccessor(t1a, a1);
    constexpr auto t2a = TensorAccessorArgs<t1a.next_compile_time_args_offset()>();
    const auto o2 = TensorAccessor(t2a, a2);
    // FINAL / ROLE are fixed at compile time (the program is a separate one per pass). ROLE is
    // ReconRole of recon_args.h (ROLE_SINGLE = one-pass configuration, ROLE_TWO_FINAL = final pass of
    // the two-pass configuration (reads the fixed point of the first pass and adds to it),
    // ROLE_TWO_FIRST = first pass of the two-pass configuration (adds its own 3 limbs into fixed point
    // and writes it; FINAL=0))
    constexpr uint32_t FINAL = get_compile_time_arg_val(t2a.next_compile_time_args_offset() + CT_FINAL_OR_SHARE);
    constexpr uint32_t ROLE  = get_compile_time_arg_val(t2a.next_compile_time_args_offset() + CT_ROLE);
    static_assert((ROLE == ROLE_SINGLE || ROLE == ROLE_TWO_FINAL || ROLE == ROLE_TWO_FIRST) && !(FINAL && ROLE == ROLE_TWO_FIRST),
                  "the pass role must be a ReconRole, and the first pass (ROLE_TWO_FIRST) is not FINAL");
    // PROBE: diagnostic selector (the library always passes 0). 1 replaces the FP64 assembly by a
    // constant output (the reads and the amount written stay the same; the answer breaks).
    constexpr uint32_t PROBE = get_compile_time_arg_val(t2a.next_compile_time_args_offset() + CT_PROBE);
    constexpr bool ASM = get_compile_time_arg_val(t2a.next_compile_time_args_offset() + CT_ASM) != 0;
    static_assert(!ASM || (FINAL && ROLE == ROLE_SINGLE && PROBE == 0), "SFPU assembly requires a single pass");
    // The following TensorAccessor starts at CT_COUNT, after the 3 words above
    constexpr auto foa = TensorAccessorArgs<t2a.next_compile_time_args_offset() + CT_COUNT>();
    const auto of = TensorAccessor(foa, o64);
    constexpr auto daa = TensorAccessorArgs<foa.next_compile_time_args_offset()>();
    const auto ada = TensorAccessor(daa, dAa);
    constexpr auto dba = TensorAccessorArgs<daa.next_compile_time_args_offset()>();
    const auto adb = TensorAccessor(dba, dBa);
    constexpr auto qa = TensorAccessorArgs<dba.next_compile_time_args_offset()>();
    const auto aq0 = TensorAccessor(qa, q0a);

    if constexpr (ASM) {
        const uint32_t ts = get_tile_size(cb_out);
        f64_asm_writer::run(num, get_write_ptr(cb_f64),
            [&](uint32_t i, uint32_t a, uint32_t b) {
                const uint32_t gi = start + i + off;
                noc_async_read_tile(gi / Nt, ada, a);
                noc_async_read_tile(gi % Nt, adb, b);
            },
            [&] { cb_wait_front(cb_out, nlimb); },
            [&] { cb_pop_front(cb_out, nlimb); },
            [&](uint32_t a, uint32_t b, uint32_t j) {
                const uint32_t p = get_read_ptr(cb_out);
                auto word = [&](uint32_t t) { return ((volatile tt_l1_ptr uint32_t*)(p + t * ts))[j]; };
                const uint32_t lb[3] = {word(0), word(1), word(2)};
                const int32_t g = sh2 - (((volatile tt_l1_ptr int32_t*)a)[j] + ((volatile tt_l1_ptr int32_t*)b)[j]);
                return assemble_frac_f64(lb, 3u, g, Whi, Wlo, qw);
            },
            [&](uint32_t i, uint32_t src) { noc_async_write_tile(start + i + off, of, src); });
        return;
    }

    const uint32_t fp = get_write_ptr(cb_f64);
    // Handoff when the work is shared with the reader (see the note in recon_reader.cpp)
    volatile tt_l1_ptr uint32_t* sy = (volatile tt_l1_ptr uint32_t*)get_write_ptr(cb_sync);
    const uint32_t ap = get_write_ptr(cb_da);
    const uint32_t bp = get_write_ptr(cb_db);
    const uint32_t qp = get_write_ptr(cb_q);

    for (uint32_t g = start; g < start + num; ++g) {
        cb_wait_front(cb_out, nlimb);
        const uint32_t p = get_read_ptr(cb_out), ts = get_tile_size(cb_out);
        const uint32_t tag = g - start + 1;
        // The limbs are not returned to DRAM in the library: the final pass writes FP64 and the first
        // pass of the two-pass configuration writes 128-bit fixed point, both reading the CB in L1
        // directly (l0/l1/l2 below), and nothing reads limb planes. Only the diagnostic combination
        // FINAL=0 with a role other than ROLE_TWO_FIRST (see the top) writes the 3 limb planes.
        if constexpr (!FINAL && ROLE != ROLE_TWO_FIRST) {
            noc_async_write_tile(g, o0, p);
            noc_async_write_tile(g, o1, p + ts);
            if (nlimb >= 3) noc_async_write_tile(g, o2, p + 2 * ts);
        }
        // First pass: its own 3 limbs go into fixed point (the first part is done by the reader)
        if constexpr (ROLE == ROLE_TWO_FIRST) {
            if (jlo) { sy[0] = p; *pub = tag; }
            volatile tt_l1_ptr uint32_t* l0 = (volatile tt_l1_ptr uint32_t*)p;
            volatile tt_l1_ptr uint32_t* l1 = (volatile tt_l1_ptr uint32_t*)(p + ts);
            volatile tt_l1_ptr uint32_t* l2 = (volatile tt_l1_ptr uint32_t*)(p + 2 * ts);
            volatile tt_l1_ptr uint32_t* pa = (volatile tt_l1_ptr uint32_t*)qp;
            for (uint32_t j = jlo; j < 1024; ++j) recon_elem::pack_a128<PROBE>(l0, l1, l2, pa, j);
            if (jlo) { while (*done != tag) { invalidate_l1_cache(); } }
            l1_writes_landed(qp + OZ_A128_TILE_BYTES - 4u);
            noc_async_write_tile(g, o0, qp);
        }
        if constexpr (FINAL) {
            noc_async_read_tile((g + off) / Nt, ada, ap);
            noc_async_read_tile((g + off) % Nt, adb, bp);
            if constexpr (ROLE == ROLE_TWO_FINAL) {   // read the fixed point of the first pass (16 KB)
                noc_async_read_tile(g, aq0, qp);
            }
            noc_async_read_barrier();
            // The delta tiles have been read at this point, so the reader can simply look at
            // c_20/c_21 (L1 of the same core). They are not read twice.
            if (jlo) { sy[0] = p; *pub = tag; }      // pass the limb address to the reader
            volatile tt_l1_ptr uint32_t* l0 = (volatile tt_l1_ptr uint32_t*)p;
            volatile tt_l1_ptr uint32_t* l1 = (volatile tt_l1_ptr uint32_t*)(p + ts);
            volatile tt_l1_ptr uint32_t* l2 = (volatile tt_l1_ptr uint32_t*)(p + 2 * ts);
            volatile tt_l1_ptr uint32_t* qa4 = (volatile tt_l1_ptr uint32_t*)qp;
            volatile tt_l1_ptr int32_t*  da = (volatile tt_l1_ptr int32_t*)ap;
            volatile tt_l1_ptr int32_t*  db = (volatile tt_l1_ptr int32_t*)bp;
            volatile tt_l1_ptr uint32_t* po = (volatile tt_l1_ptr uint32_t*)fp;
            for (uint32_t j = jlo; j < 1024; ++j)
                recon_elem::assemble_f64<ROLE, PROBE>(l0, l1, l2, nlimb, da, db, qa4, po, j, sh2, Whi, Wlo, qw);
            // Wait for the first part done by the reader (discarding L0 meanwhile; the reader writes
            // the first part and then the semaphore in the same L1, so they pass through the single
            // L1 access port in order, and once done is visible the first part is in L1 as well)
            if (jlo) { while (*done != tag) { invalidate_l1_cache(); } }
            // The NoC reads only after the own second part has landed in L1 (common/kernels/l1_order.h)
            l1_writes_landed(fp + OZ_F64_TILE_BYTES - 4u);
            noc_async_write_tile(g + off, of, fp);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, nlimb);
    }
}
