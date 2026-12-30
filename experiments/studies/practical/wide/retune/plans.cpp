// SPDX-License-Identifier: Apache-2.0
// Recompute the selected sets on the host, including the actual input window.
#include "oz_sim.h"
#include "ozaki2/ozaki2_autop.hpp"
#include "common/host_eval.hpp"

int main(int argc, char** argv) {
    if (argc < 4) return 2;
    const unsigned n = std::stoul(argv[1]), seed = std::stoul(argv[2]);
    std::vector<double> a, b;
    oz_eval::gen_operands(a, b, n, n, n, seed);
    const auto st = measure_operand_stats(a, b, n, n, n, 1./oz_pow2_scale(a), 1./oz_pow2_scale(b));
    const auto route = OZ2_ROUTE_BFP8A;
    for (int i = 3; i < argc; ++i) {
        const int width = std::stoi(argv[i]);
        const double wl = oz2_window_log2(st.wA, st.wB, n, width);
        const auto x = ozaki2_choose_moduli_w(n, route.def_s, route.mod_cap, 24, route.digit_bound,
                                               width, true, wl, route.nd(), route.sparse_max,
                                               route.awe, nullptr, n, n);
        if (!x.ok || x.b != width) return 1;
        std::printf("%d", x.b);
        for (int m : x.m) std::printf(" %d", m);
        std::printf("\n");
    }
}
