// SPDX-License-Identifier: Apache-2.0
// Accuracy only, with the same FP64 inputs and Dot2 comparison as Blackhole.
#include "samples.hpp"
#include <cblas.h>
#include <cmath>
#include <cstdio>

int main() {
    constexpr int n = 3520;
    std::printf("DEVICE,version=%s,threads=%d\n", openblas_get_config(), openblas_get_num_threads());
    std::vector<double> A, B, C(size_t(n) * n), high, low;
    paper_operands(A, B, n, n, n, paper_seed());
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1., A.data(), n,
                B.data(), n, 0., C.data(), n);
    oz_eval::reference_gemm(A, B, n, n, n, high, low);
    const auto acc = oz_eval::accuracy(C, high, low);
    if (!std::isfinite(acc.rel_fro)) return 1;
    std::printf("CPU,bits=%.6f,rel_fro=%.17g,maxrel=%.17g,chash=%016llx\n",
                acc.ebits, acc.rel_fro, acc.maxrel, (unsigned long long)acc.chash);
}
