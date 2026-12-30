// SPDX-License-Identifier: Apache-2.0
#pragma once
// A build fingerprint for matching JIT sources to their host library.
// This detects stale or incomplete installations. It does not authenticate files.
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>

namespace ozTTgemm::detail {
inline std::optional<std::uint64_t> kernel_fingerprint(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return std::nullopt;
    std::array<char, 8192> data;
    std::uint64_t hash = 14695981039346656037ULL;  // FNV-1a, 64 bits
    while (in.read(data.data(), data.size()) || in.gcount()) {
        for (std::streamsize i = 0; i < in.gcount(); ++i) {
            hash ^= static_cast<unsigned char>(data[i]);
            hash *= 1099511628211ULL;
        }
    }
    if (in.bad() || !in.eof()) return std::nullopt;
    return hash;
}
}  // namespace ozTTgemm::detail
