// SPDX-License-Identifier: Apache-2.0
// Recreate the normalized inputs and digit streams at selected output positions.
#include "oz_sim.h"
#include "common/host_eval.hpp"
#include "common/kernels/scale_bits.h"
#include <algorithm>
#include <cassert>

static int exponent(double m, bool up) {
    uint64_t u = f64_bits(m);
    uint16_t a = up ? oz_absf64_to_bf16<1>(u>>32,u) : oz_absf64_to_bf16<0>(u>>32,u);
    uint32_t bad = 0;
    int e = oz_bf16_scale_exp(a,bad);
    assert(!bad && a);
    return e;
}

static void value(double x, int e, int width) {
    oz_sim::Dst w{};
    sfpu_emu::load_f64(w,x, width > 0 ? width-100-e : -e);
    if (width == -22) {
        // Same high word. Recompute the other words using the raised scale.
        float hi = w.r[0];
        sfpu_emu::load_f64(w,x,22-e);
        w.r[0] = hi;
        w.MulS(1,0x1p-22f);
        w.MulS(2,0x1p-22f);
    }
    printf("%a %a %a %a",x,w.r[0],w.r[1],w.r[2]);
    if (width <= 0) {
        for (int t = 0; t < 21; t++) printf(" %d",sfpu_emu::slice_step(w,64,32));
    } else {
        for (int t = 0; t < 6; t++) {
            if (t) sfpu_emu::tfMulP2(w,0x1p20f);
            w.Cpy(0,7);
            w.Rnd(7);
            w.Sub(0,7,0);
            printf(" %d",int(w.r[7]));
        }
    }
    puts("");
}

int main(int argc, char** argv) {
    constexpr int n = 14080;
    const unsigned seed = argc == 2 ? std::stoul(argv[1]) : 7;
    if (seed != 7 && seed != 34) return 2;
    std::vector<double> a,b;
    oz_eval::gen_operands(a,b,n,n,n,seed);
    assert(oz_eval::fnv64(a) == (seed == 7 ? 0x06a054c9ebbe99f2ULL : 0xafe1cce9d6c08e59ULL));
    assert(oz_eval::fnv64(b) == (seed == 7 ? 0x4db5bcc9a3ab3784ULL : 0x50338a3174c78502ULL));
    int i,j,width;
    while (scanf("%d%d%d",&i,&j,&width) == 3) {
        assert(i >= 0 && i < n && j >= 0 && j < n);
        assert(width == 0 || width == -22 || width == 112 || width == 120);
        double x = 0, y = 0;
        for (int k = 0; k < n; k++) {
            x = std::max(x,std::abs(a[i*n+k]));
            y = std::max(y,std::abs(b[k*n+j]));
        }
        int ea = exponent(x,width > 0) + (width <= 0);
        int eb = exponent(y,width > 0) + (width <= 0);
        printf("%d %d %d %d %d\n",i,j,width,ea,eb);
        for (int k = 0; k < n; k++) {
            value(a[i*n+k],ea,width);
            value(b[k*n+j],eb,width);
        }
    }
}
