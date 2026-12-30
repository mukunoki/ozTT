// SPDX-License-Identifier: Apache-2.0
// Circular buffers and handoff depth for assembling FP64 tiles on the SFPU.
#pragma once

#include <cstdint>

namespace f64_asm_args {
constexpr uint32_t CB_ASM_DLT = 23;
constexpr uint32_t CB_ASM_OUT = 24;
constexpr uint32_t ASM_DEPTH  = 2;
}
