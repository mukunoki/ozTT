// SPDX-License-Identifier: Apache-2.0
// Replay the exact signed residues of one quantized dot product.
// Print binary values as hex floats for rational accounting in analyze.py.
#include "oz_sim.h"
#include "common/oz_bits.h"
#include <cassert>
#include <cstdlib>

int main(int argc, char** argv) {
    using namespace sfpu_emu::dst;
    static_assert(OZ2_NRP1 == 5 && OZ2_NRP2 == 5);
    assert(argc >= 7 && argc % 2 == 1);
    int b = atoi(argv[1]), e = atoi(argv[2]), shift = atoi(argv[3]);
    Ozaki2Moduli mo{};
    mo.b = b;
    for (int i = 5; i < argc; i += 2) mo.m.push_back(atoi(argv[i]));
    mo.s = mo.m.size();
    mo.mode.assign(mo.s,OZ2_SPLIT_SQ);  // Residues are already reduced.
    oz2_crt_constants(mo);
    const auto ks = oz_sim::make_recon_kernels(mo,true);
    A128 acc{{0,0,0,0}};
    for (int pass = 1; pass <= 2; pass++) {
        const auto& c = pass == 1 ? ks.first : ks.second;
        assert(c.NLIMB == 3);
        oz_sim::Dst w{};
        if (pass == 2 && atoi(argv[4])) w.ftz = false;
        for (int i = 0; i < mo.s; i++) {
            w.r[tmp0] = atoi(argv[6+2*i]);
            oz_sim::crt_term_k(w,c,i);
            const int k = int(w.r[keep]);
            oz_sim::Dst check = w;
            oz_sim::crt_accumulate(check,c,i);
            for (unsigned t = 0; t < c.NRP; t++) {
                float f = c.frag(t,i);
                w.Cpy(keep,term);
                w.MulS(term,f);
                const float product = w.r[term];
                if (t >= c.NRP-c.NSMALL_FRAG) sfpu_proc::tfAddSmall<3>(w);
                else sfpu_proc::tfAddS<3>(w);
                printf("F %d %d %u %d %a %a %a %a %a\n",
                       pass,mo.m[i],t+1,k,f,product,w.r[0],w.r[1],w.r[2]);
            }
            crt_proc::drop_integer(w);
            for (int a = 0; a < 3; a++) assert(w.r[a] == check.r[a]);
            printf("S %d %d %a %a %a\n",pass,mo.m[i],w.r[0],w.r[1],w.r[2]);
        }
        for (int t = 0; t < 3; t++) {
            int32_t exp,sig;
            dec32(f32_bits(w.r[t]),exp,sig);
            a128_term(acc,sig,exp-26-(pass == 1 ? 0 : shift));
        }
    }
    const auto u = oz_split_scale_ld(mo.KMl);
    printf("C %08x%08x%08x%08x %a\n",acc.w[3],acc.w[2],acc.w[1],acc.w[0],
           bits_f64(a128_frac_to_f64(acc,e,u.hi,u.lo,u.q)));
}
