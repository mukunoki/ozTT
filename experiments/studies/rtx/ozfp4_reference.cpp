// SPDX-License-Identifier: Apache-2.0
// Python/C++ bridge for one process per matrix size. The storage remains in
// these vectors until the next initialization or process exit.
#ifdef PAPER_BOUNDS
#include "../practical/gpu_inputs.hpp"
#else
#include "../workloads/inputs.hpp"
#endif
#include <exception>
#include <memory>

namespace {
std::vector<double> a, b, hi, lo;
uint32_t n;
#ifdef PAPER_BOUNDS
std::unique_ptr<practical::Bounds> bounds;
#endif
}

extern "C" int prepare(uint32_t dim, const double** ap, const double** bp,
                       uint64_t* ahash, uint64_t* bhash) try {
    if (dim == 0 || dim > 14080 || dim % 2) return 1;
    n = dim;
#ifdef PAPER_BOUNDS
    bounds.reset();
    practical_operands(a,b,n);
#else
    paper_operands(a, b, n, n, n);
#endif
    *ahash = oz_eval::fnv64(a);
    *bhash = oz_eval::fnv64(b);
    *ap = a.data();
    *bp = b.data();
    hi.clear();
    lo.clear();
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "input: %s\n", e.what());
    return 1;
}

extern "C" int compare_result(const double* p, size_t count, double* rel, uint64_t* hash) try {
    if (!n || count != a.size() || !p) return 1;
    if (hi.empty()) oz_eval::reference_gemm(a, b, n, n, n, hi, lo);
    const std::vector<double> out(p,p+count);
#ifdef PAPER_BOUNDS
    if (!bounds) bounds=std::make_unique<practical::Bounds>(n,a,b);
    bounds->report("Oz-FP4",out,hi,lo);
#endif
    const auto acc = oz_eval::accuracy(out, hi, lo);
    if (!std::isfinite(acc.rel_fro)) return 1;
    *rel = acc.rel_fro;
    *hash = acc.chash;
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "Dot2: %s\n", e.what());
    return 1;
}
