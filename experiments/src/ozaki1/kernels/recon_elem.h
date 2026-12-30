// SPDX-License-Identifier: Apache-2.0
//
// 尾崎スキーム I：再構成の出口の要素の組み立て（データ移動カーネルの RISC-V の整数演算）と，リーダとライタの分担
// ---------------------------------------------------------------------------
// 1 タイル 1024 要素のうち前半 [0, jsplit) をリーダ（recon_reader_i32in.cpp・recon_reader_f32in.cpp）が，残りをライタ
// （recon_f64_writer.cpp）が組み立てる．両者が同じ要素の手続きをこの 1 つから呼ぶ（片方だけを直すと，同じ C の中で前半と
// 後半の丸めが黙って食い違う．スキーム II の ozaki2/kernels/recon_elem.h と同じ理由）．
//
// 既定の構成は組み立てを SFPU で行う（common/kernels/f64_asm_sfpu.h）ので，分担するのは OZ_NO_SFPU_ASM などで RISC-V の版を使う
// ときだけである．要素の手続きは，SFPU の条件を外れた要素の計算し直しにも使う（recon_f64_writer.cpp）．
//
// 分担する理由
//   組み立てをライタだけで行うと，再構成段の律速は Horner（SFPU）ではなくライタの整数演算になる
//   （docs/nongemm_opt_results.md）．リーダは対角の部分和を読むだけで大半を遊んでいる．
//
// 受け渡し（スキーム II の recon_reader.cpp・recon_writer.cpp と同じ手順）
//   ライタ：limb 3 本が届き，行・列の指数差分を L1 に読み終えたら，limb の L1 アドレスを共有の 1 ページ（CB_RSYNC）に書き，
//           番号 tag（担当の何枚目か．1 から）をセマフォ sem_pub に書く．後半を組み立て，sem_done が tag になるのを待って
//           から出力タイルを DRAM へ書き，limb の CB を返す．
//   リーダ：次のタイルの部分和を先に読み込んでから（計算カーネルを止めない．CB_RECON_IN の深さは 2 タイルぶん），sem_pub が
//           tag になるのを待って前半を組み立て，sem_done に tag を書く．
//   limb の CB の出し入れはライタだけが行う（1 つの CB に読み手を 2 つ置くと，読み出しポインタが RISC-V ごとに別なので
//   黙って壊れる）．番号をセマフォに置くのは，プログラムの起動のたびに初期値 0 へ戻るのがセマフォだけだからである（CB の
//   中身は起動をまたいで残り，前回の番号を今回のものと取り違える）．出力タイルと指数差分の作業領域（CB_F64・CB_DLT_A・
//   CB_DLT_B）は同じコアの L1 なので，リーダはライタのものをそのまま見る．ライタが作業領域を次のタイルで上書きするのは
//   sem_done を見た後だけである．
//
// 順序の保証
//   相手が書いた L1 を読む前には invalidate_l1_cache() で L0 を捨てる．自分が書いた値を知らせる前には，最後に書いた番地を
//   読み戻す（common/kernels/l1_order.h の l1_writes_landed．コンパイラの並べ替えもここで止まる）．
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "../../common/kernels/f64_tf.h"
#include "../../common/kernels/l1_order.h"
#include "oz1_args.h"

namespace recon1_elem {

// [j0, j1) の要素を組み立てて，出力タイルの 2 語（下位語が先）へ置く．POW2W は最終スケールの仮数が 2^63 ちょうど（基数が
// 2 のべき）のときで，64 bit どうしの乗算が右シフトになる（f64_tf.h の pack_f64．結果はビット単位で同じ）．
// 差分タイルには shift-e が入っているので，掛け戻す指数は -(dA+dB)
template <bool POW2W>
inline void assemble_range(uint32_t hi, uint32_t mid, uint32_t lo, uint32_t ap, uint32_t bp, uint32_t op,
                           uint32_t j0, uint32_t j1, uint32_t Whi, uint32_t Wlo, int32_t qw) {
    volatile tt_l1_ptr uint32_t* ph = (volatile tt_l1_ptr uint32_t*)hi;
    volatile tt_l1_ptr uint32_t* pm = (volatile tt_l1_ptr uint32_t*)mid;
    volatile tt_l1_ptr uint32_t* pl = (volatile tt_l1_ptr uint32_t*)lo;
    volatile tt_l1_ptr int32_t*  da = (volatile tt_l1_ptr int32_t*)ap;
    volatile tt_l1_ptr int32_t*  db = (volatile tt_l1_ptr int32_t*)bp;
    volatile tt_l1_ptr uint32_t* po = (volatile tt_l1_ptr uint32_t*)op;
    for (uint32_t j = j0; j < j1; ++j) {
        const int32_t g = -(da[j] + db[j]);
        const uint64_t u = assemble_tf_f64_fast<POW2W>(ph[j], pm[j], pl[j], g, Whi, Wlo, qw);
        po[2 * j]     = (uint32_t)u;
        po[2 * j + 1] = (uint32_t)(u >> 32);
    }
}

// リーダの本体．fetch(i) が出力タイル i の入力を CB へ積む．SHARE が 0 なら読むだけ．
// rt0 は分担の実行時引数（oz1_args.h の ReaderShareRT）の先頭の番号
template <bool SHARE, bool POW2W, class Fetch>
inline void reader_loop(uint32_t start_id, uint32_t num_tiles, uint32_t rt0, Fetch fetch) {
    using namespace oz1_args;
    const uint32_t end_id = start_id + num_tiles;
    if constexpr (!SHARE) {
        for (uint32_t i = start_id; i < end_id; ++i) fetch(i);
        return;
    }
    const uint32_t jsplit = get_arg_val<uint32_t>(rt0 + RS_JSPLIT);
    const uint32_t Whi = get_arg_val<uint32_t>(rt0 + RS_WHI);
    const uint32_t Wlo = get_arg_val<uint32_t>(rt0 + RS_WLO);
    const int32_t  qw  = (int32_t)get_arg_val<uint32_t>(rt0 + RS_QW);
    volatile tt_l1_ptr uint32_t* pub  = (volatile tt_l1_ptr uint32_t*)get_semaphore(get_arg_val<uint32_t>(rt0 + RS_SEM_PUB));
    volatile tt_l1_ptr uint32_t* done = (volatile tt_l1_ptr uint32_t*)get_semaphore(get_arg_val<uint32_t>(rt0 + RS_SEM_DONE));
    volatile tt_l1_ptr uint32_t* sy = (volatile tt_l1_ptr uint32_t*)get_write_ptr(CB_RSYNC);
    const uint32_t op = get_write_ptr(CB_F64), ap = get_write_ptr(CB_DLT_A), bp = get_write_ptr(CB_DLT_B);
    if (num_tiles) fetch(start_id);
    for (uint32_t i = start_id; i < end_id; ++i) {
        if (i + 1 < end_id) fetch(i + 1);
        const uint32_t tag = i - start_id + 1;
        do { invalidate_l1_cache(); } while (*pub != tag);
        invalidate_l1_cache();
        assemble_range<POW2W>(sy[RSYNC_HI], sy[RSYNC_MID], sy[RSYNC_LO], ap, bp, op, 0, jsplit, Whi, Wlo, qw);
        l1_writes_landed(op + 8u * jsplit - 4u);
        *done = tag;
    }
}

}  // namespace recon1_elem
