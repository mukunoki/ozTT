// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <limits>

namespace ozTTgemm::detail {
// Padded matrix dimensions. A 32x32 tile needs up to 4096 offsets
// across the product groups indexed by the device ABI.
constexpr bool fits_tile_offsets(std::uint32_t rows, std::uint32_t cols) {
    return std::uint64_t(rows / 32) * (cols / 32) <= std::numeric_limits<std::uint32_t>::max() / 4096u;
}
}  // namespace ozTTgemm::detail
