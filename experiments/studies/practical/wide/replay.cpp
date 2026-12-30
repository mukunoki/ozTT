// SPDX-License-Identifier: Apache-2.0
// First CRT pass at the largest observed error for grid, n=14080, phi=8, seed 7.
// Build against the private grid and fine headers, respectively, with -ffp-contract=off.
#include "oz_sim.h"
#include "common/host_eval.hpp"
#include <cassert>
#include <quadmath.h>

// Match oz2_make_digits: round the leading word only, then rescale the residual triple.
static __int128 quantize(double x, int e) {
    oz_sim::Dst w{};
    sfpu_emu::load_f64(w, x, 20 - e);
    __int128 z = 0;
    for (int r = 0; r < 6; ++r) {
        if (r) sfpu_emu::tfMulP2(w, 0x1p20f);
        w.Cpy(0, 7);
        w.Rnd(7);
        w.Sub(0, 7, 0);
        z = z * (1 << 20) + int(w.r[7]);
    }
    return z;
}

int main(int argc, char** argv) {
    using namespace sfpu_emu::dst;
    constexpr int n = 14080, b = 120, g = OZ2_RGRAN, i = 7690, j = 9394;
    static_assert(g == 68 && OZ2_NRP1 == 5);
    if (argc != 2 || (std::string(argv[1]) != "grid" && std::string(argv[1]) != "fine")) return 2;
    const bool renorm = std::string(argv[1]) == "fine";
    Ozaki2Moduli mo{};
    mo.m = {4096,4093,4091,4079,4073,4069,4057,3931,3721,3709,3481,3249,
            3025,2809,2209,1849,1681,1369,961,841,49,23,17};
    mo.s = mo.m.size();
    mo.b = b;
    // Supply already reduced residues, even for single-product moduli.
    mo.mode.assign(mo.s, OZ2_SPLIT_SQ);
    oz2_crt_constants(mo);
    auto kernel = oz_sim::make_crt_kernel(mo, mo.rp1, true, oz2_recon_limb3(mo, true));
    std::vector<double> A, B;
    oz_eval::gen_operands(A, B, n, n, n, 7);
    assert(oz_eval::fnv64(A) == 0x06a054c9ebbe99f2ULL && oz_eval::fnv64(B) == 0x4db5bcc9a3ab3784ULL);
    double x = 0, y = 0;
    __float128 scale = 0;
    for (int t = 0; t < n; ++t) {
        x = std::max(x, std::abs(A[i*n+t]));
        y = std::max(y, std::abs(B[t*n+j]));
        scale += fabsq((__float128)A[i*n+t] * B[t*n+j]);
    }
    const int ea = oz_sim::exp_ceil(x), eb = oz_sim::exp_ceil(y);
    assert(ea == 45 && eb == 64);
    std::vector<__int128> qa(n), qb(n);
    for (int t = 0; t < n; ++t) {
        qa[t] = quantize(A[i*n+t], ea);
        qb[t] = quantize(B[t*n+j], eb);
    }

    oz_sim::Dst w{};
    __float128 exact = 0;
    for (int l = 0; l < mo.s; ++l) {
        const int m = mo.m[l];
        int64_t r = 0;
        for (int t = 0; t < n; ++t) r += int64_t(qa[t] % m) * int64_t(qb[t] % m);
        r %= m;
        if (r > m/2) r -= m;
        if (r < -m/2) r += m;
        w.r[tmp0] = r;
        oz_sim::crt_term_k(w, kernel, l);
        // The sum of these grid multiples fits exactly in binary128.
        for (float f : mo.rp1[l]) exact += (__float128)f * w.r[keep];
        oz_sim::crt_accumulate(w, kernel, l);
        __float128 delta = (__float128)w.r[0] + w.r[1] + w.r[2] - exact;
        delta = ldexpq(delta - roundq(delta), g);
        assert(delta == (!renorm && l >= 21 ? -1 : 0));
        if (l >= 20) std::printf("%s step=%d m=%d error_in_grid_units=%.0f\n", argv[1], l+1, m, double(delta));
    }
    __float128 unit = ldexpq(1, ea + eb - 2*b - g);
    for (int m : mo.m) unit *= m;
    const double gamma = n * 0x1p-53 / (1. - n * 0x1p-53);
    const double ratio = double(unit / (scale * gamma));
    assert(std::abs(ratio - 294933457.0885582) < 0.0001);
    std::printf("One grid unit / entrywise bound = %.16g\n", ratio);
}
