// SPDX-License-Identifier: Apache-2.0
// Generate the host's JIT file inventory from the same paths used by make install.
#include "kernel_files.hpp"
#include <iostream>

int main(int argc, char** argv) {
    if (argc < 2) return 1;
    for (int i = 1; i < argc; ++i) {
        const auto hash = ozTTgemm::detail::kernel_fingerprint(argv[i]);
        if (!hash) {
            std::cerr << "Cannot read kernel file " << argv[i] << '\n';
            return 1;
        }
        std::cout << "{\"" << argv[i] << "\", " << *hash << "ULL},\n";
    }
    return std::cout.flush() ? 0 : 1;
}
