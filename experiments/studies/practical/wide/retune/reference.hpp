// SPDX-License-Identifier: Apache-2.0
#pragma once
// References are generated outside the device process. Verify both operands
// and both reference words before using a file in a different run.
#include "common/host_eval.hpp"
#include <array>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace retune {
using Matrix = std::vector<double>;
using Header = std::array<uint64_t, 5>;
inline void load(const char* path, const Matrix& a, const Matrix& b, uint32_t m, uint32_t k,
                 uint32_t n, Matrix& hi, Matrix& lo) {
    if (!path || m != n || k != n) throw std::runtime_error("expected square input and RETUNE_REF");
    std::ifstream file(path, std::ios::binary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    Header h{};
    file.read(reinterpret_cast<char*>(h.data()), sizeof h);
    if (h[0] != n || h[1] != oz_eval::fnv64(a) || h[2] != oz_eval::fnv64(b))
        throw std::runtime_error("reference input mismatch");
    for (auto* v : {&hi, &lo}) {
        v->resize(size_t(n)*n);
        file.read(reinterpret_cast<char*>(v->data()), 8*v->size());
    }
    if (h[3] != oz_eval::fnv64(hi) || h[4] != oz_eval::fnv64(lo) || file.peek() != EOF)
        throw std::runtime_error("reference data mismatch");
    printf("DOT2,hi=%016llx,lo=%016llx\n", (unsigned long long)h[3], (unsigned long long)h[4]);
}
}
