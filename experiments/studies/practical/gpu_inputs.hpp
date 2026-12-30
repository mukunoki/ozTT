// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "bounds.hpp"
#include <stdexcept>
#include "common/host_eval.hpp"

// Only linked into the practical benchmark. Keep the published 53-bit
// experiments and their input contract independent of this driver.
inline void practical_operands(practical::Matrix& a, practical::Matrix& b, unsigned n) {
    const unsigned seed=oz_env::u32("PRACTICAL_SEED",7,1,1000000);
    if (const char* phi=std::getenv("PRACTICAL_PHI")) {
        if (setenv("OZ_PHI",phi,1)) throw std::runtime_error("OZ_PHI");
    }
    oz_eval::gen_operands(a,b,n,n,n,seed);
    std::printf("OPERANDS,case=random,n=%u,ahash=%016llx,bhash=%016llx\n", n,
                (unsigned long long)oz_eval::fnv64(a),(unsigned long long)oz_eval::fnv64(b));
}
