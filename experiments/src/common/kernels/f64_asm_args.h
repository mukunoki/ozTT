// SPDX-License-Identifier: Apache-2.0
#pragma once
//
// FP64 の組み立てを SFPU で行う構成の CB 番号（ホスト・計算カーネル・ライタが共有する．尾崎スキーム I・II 共通．f64_asm_sfpu.h）
#include <cstdint>

namespace f64_asm_args {
constexpr uint32_t CB_ASM_DLT = 23;   // ライタ -> 計算カーネル：行・列の指数差分（Int32．1 出力タイルにつき 2 枚）
constexpr uint32_t CB_ASM_OUT = 24;   // 計算カーネル -> ライタ：FP64 の下位語・上位語（32 bit の語のまま．1 出力タイルにつき 2 枚）
constexpr uint32_t ASM_DEPTH  = 2;    // どちらも 2 出力タイルぶん．FP64 の作業領域（書き出しの元）も 2 枚を交互に使う
}  // namespace f64_asm_args
