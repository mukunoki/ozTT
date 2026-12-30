"""Cross-check stage times against the machine-readable RESULT record."""

import re
from lib.oz_logs import RESULT_SCHEMA, RESULT_TAG, config, finite_float
_D2D_I = re.compile(r"^DRAM->DRAM : ([\d.]+) ms/iter  \(scale\+norm\+slice ([\d.]+) \| GEMM ([\d.]+) \| recon ([\d.]+)\)"
                    r"  ([\d.]+) TFLOP/s", re.M)
_D2D_II = re.compile(r"^DRAM->DRAM : ([\d.]+) ms/iter  \(slice ([\d.]+) \| GEMM ([\d.]+) \| recon ([\d.]+)\)"
                     r"  ([\d.]+) TFLOP/s", re.M)
_OZ2_PARTS = {"total": r"^  TOTAL        : ([\d.]+) ms", "gemm": r"^  \d+ GEMMs      : ([\d.]+)",
              "recon": r"^  recon \(DS\)   : ([\d.]+)", "scale": r"^  scale        : ([\d.]+)",
              "slice_ab": r"^  slice A\+B    : ([\d.]+)"}
_OZ2_COMPOSE = r"^  compose      : ([\d.]+)"


def _floats(xs):
    """文字列の並びを有限の float の並びにする（[\\d.]+ が 1..0 のような形に当たった・nan などなら None．例外にしない）．"""
    out = [finite_float(x) for x in xs]
    return None if any(v is None for v in out) else out


def _display_stages(s, scheme):
    """段の時間と実効スループット（上の名前の dict．dict）．行が欠けるか数が読めなければ None（ほかの行の値で
    代えない）．scheme は "I"（ozaki_full）か "II"（ozaki2_full）．スキーム II は段の内訳（breakdown の scale・slice A+B・
    N GEMMs・recon (DS)・TOTAL）を要り，合成段（compose）の行が無くてよいのは桁分割しない経路（CONFIG,ozaki2_full の
    digit_max=0．INT8 の経路）だけ（0 とする．それ以外で compose の行が無ければ None）．"""
    if not s:
        return None
    if scheme == "I":
        m = _D2D_I.search(s)
        v = _floats(m.groups()) if m else None
        if v is None:
            return None
        t, sl, g, rc, tf = v
        return dict({"total": t, "slice": sl, "gemm": g, "compose": 0.0, "gemm_with_compose": g, "recon": rc, "tflops": tf})
    m = _D2D_II.search(s)
    parts = {k: re.search(p, s, re.M) for k, p in _OZ2_PARTS.items()}
    if not m or not all(parts.values()):
        return None
    x = dict(zip(parts, _floats(v.group(1) for v in parts.values()) or [None] * len(parts)))
    tf = finite_float(m.group(5))
    if tf is None or any(v is None for v in x.values()):
        return None
    mc = re.search(_OZ2_COMPOSE, s, re.M)
    if mc:
        comp = finite_float(mc.group(1))
        if comp is None:
            return None
    elif (config(s, "ozaki2_full") or {}).get("digit_max") == "0":
        comp = 0.0
    else:
        return None
    return dict({"total": x["total"], "slice": x["scale"] + x["slice_ab"], "gemm": x["gemm"], "compose": comp,
                    "gemm_with_compose": x["gemm"] + comp, "recon": x["recon"], "tflops": tf})


def dram2dram(s, scheme):
    """段の時間を読む．新しい I の CONFIG を優先し，旧版の表示との丸めの整合も確かめる．
    CONFIG の段の欄が一部だけある・非有限・負・表示と矛盾する場合は受け付けない．"""
    d = _display_stages(s, scheme)
    if d is None or scheme != "I":
        return d
    cfg = config(s, "ozaki_full") or {}
    fields = {"slice": "slice_ms", "gemm": "gemm_ms", "recon": "recon_ms"}
    if not any(k in cfg for k in fields.values()):
        return d
    fields["total"] = "d2d_ms"
    for name, key in fields.items():
        value = finite_float(cfg.get(key))
        if value is None or value < 0 or abs(value - d[name]) > 0.00055 + 1e-9:
            return None
        d[name] = value
    d["gemm_with_compose"] = d["gemm"]
    return d


def result_raw_rows(s, tag):
    """ログ s の RESULT,<tag> 行をすべて，RESULT_SCHEMA の欄の名前 → 生の文字列（前後の空白を除いたもの）の dict の並びで
    （欄の数が違う行は None の要素）．丸めの許容を表示の桁から決める読み手（stage_result_reasons・無誤差分割の表）が使う．"""
    sch, rt = RESULT_SCHEMA[tag], RESULT_TAG.get(tag, tag)
    out = []
    for ln in (s or "").splitlines():
        # タグのある種類は RESULT,<タグ>,…，タグの無い種類（素の BF16 GEMM・無誤差分割）は RESULT,<整数>,…
        if not (ln.startswith("RESULT,%s," % rt) if rt else re.match(r"RESULT,[0-9]", ln)):
            continue
        f = ln.rstrip().split(",")[1:]
        vals = f[1:] if rt else f
        out.append(dict((name, v.strip()) for (name, _), v in zip(sch, vals)) if len(vals) == len(sch) else None)
    return out


def stages_checked(s, scheme):
    """表と図が値に使う段の時間と実効スループット（dram2dram の dict）と，それを値にしてはいけない理由のリスト
    （stage_result_reasons の説明）の組 (値, 理由)．理由があれば値は None．ログを出どころにしてよいかの判定
    （oz_logs.reasons・route_reasons）は呼び出し側が別に行う．"""
    d = dram2dram(s, scheme)
    if d is None:
        return None, ["段の内訳の行（DRAM->DRAM%s）が読めない" % ("" if scheme == "I" else "・breakdown")]
    tag = "ozaki_full" if scheme == "I" else "ozaki2_full"
    raw = result_raw_rows(s, tag)
    if len(raw) != 1:
        return None, ["RESULT 行が 1 行でない（%d 行）" % len(raw)]
    f = raw[0]
    if f is None:
        return None, ["RESULT 行の欄の数が %s の RESULT_SCHEMA と違う" % tag]
    pairs = ((("gemm", d["gemm"], "gemm_ms"), ("recon", d["recon"], "recon_ms")) if scheme == "I" else
             (("total", d["total"], "d2d_ms"), ("slice", d["slice"], "slice_ms"),
              ("gemm+compose", d["gemm_with_compose"], "gemm_ms"), ("recon", d["recon"], "recon_ms")))
    off = []
    for what, v, k in pairs:
        x = finite_float(f[k])
        tol = 0.5 * 10 ** -len(f[k].partition(".")[2]) + 0.5e-3 + 1e-9
        if x is None or abs(x - v) > tol:
            off.append("%s（表示 %.4f・RESULT %s）" % (what, v, f[k]))
    if off:
        return None, ["段の時間が RESULT 行と表示の行で違う（%s）" % "，".join(off)]
    return d, []
