// SPDX-License-Identifier: Apache-2.0
// Run the repository's first-pass test on the moduli actually chosen for wide inputs.
// Compile with the private driver's headers first on the include path.
#define main aligned_accum_main
#include "aligned_accum.cpp"
#undef main

int main(int argc, char** argv) {
    if (argc < 3 || argc - 2 > OZ2_MAXS) return 2;
    Ozaki2Moduli mo{};
    mo.s = argc - 2;
    mo.b = std::atoi(argv[1]);
    for (int i = 2; i < argc; i++) {
        const int m = std::atoi(argv[i]);
        if (m < 5 || m > 4096) return 2;
        mo.m.push_back(m);
        // run() provides k directly. The GEMM layout does not enter the check.
        mo.mode.push_back(OZ2_SPLIT_SQ);
    }
    oz2_crt_constants(mo);
    for (int i = 0; i < mo.s; i++)
        if (!same_bits(rp1_of(mo.m[i], OZ2_RGRAN), mo.rp1[i])) return 1;
    const auto r = run(mo, OZ2_ROUTE_BFP8A, OZ2_RGRAN, 200000, 11);
    std::printf("grid=%d width=%d moduli=%d trials=%ld failures=%ld\n",
                OZ2_RGRAN, mo.b, mo.s, r.n, r.bad);
    return r.bad || !r.frag_ok;
}
