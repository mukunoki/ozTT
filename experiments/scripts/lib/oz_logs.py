"""Validate warm-up, clock stability and telemetry for each timed phase."""

import math
import os
import re
from lib import consts
LEGACY_ENV = "OZ_ALLOW_LEGACY_LOGS"
_PROV = re.compile(r"^PROVENANCE,(.*)$", re.M)
_CONFIG = re.compile(r"^CONFIG,([A-Za-z0-9_]+),(.*)$", re.M)


def _result_tables():
    schema, tag = {}, {}
    for k, v in consts.table().items():
        if k.startswith("RESULT_"):
            w = v.split()
            tag[k[len("RESULT_"):]] = "" if w[0] == "-" else w[0]
            schema[k[len("RESULT_"):]] = tuple(tuple(x.split(":", 1)) for x in w[1:])
    return schema, tag
RESULT_SCHEMA, RESULT_TAG = _result_tables()
_TELEM = re.compile(r"^TELEM,(.*)$", re.M)
OZAKI_TAGS = ("ozaki_full", "ozaki2_full")


def legacy_allowed():
    """OZ_ALLOW_LEGACY_LOGS=1 なら True（PROVENANCE の無い古いログを受け付ける移行用の指定）．"""
    return os.environ.get(LEGACY_ENV, "") == "1"


def fields(tail):
    """"k=v,k=v,..." を dict にする（= の無い欄は読まない）．無い欄を引けば KeyError（ログの欄の欠けを
    打ち間違いの KeyError と分ける．get・in・比較は dict と同じ）．"""
    out = dict()
    for p in tail.split(","):
        if "=" in p:
            k, v = p.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def to_float(v):
    """ログの欄の値を float に（読めなければ None．nan・inf もそのまま float で返す）．照合・図の Python はログの欄の数を
    これで読む（lib.texlib.num は TeX のセルの数を読む別のもの）．"""
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def finite_float(v):
    """数にでき，有限なら float（nan・inf・読めなければ None）．比べる前に nan を除く（nan との大小の比較はどれも偽に
    なるので，そのまま比べると条件の外れを見逃す）．"""
    x = to_float(v)
    return x if x is not None and math.isfinite(x) else None
TIMED_TAGS = ("ozaki_full", "ozaki2_full", "gemm_bf16", "gemm_bf16ext", "gemm_int8")
STEADY_WARMUP_SEC = 10.0
STEADY_TOL_PCT = 1.0
STEADY_DRIFT_PCT = 2.0
STEADY_WIN_SEC = 1.0
STEADY_GAP_MS = 50.0
STEADY_HOT_FACTOR = 20.0
STEADY_EXACT = (("warmup_win_sec", STEADY_WIN_SEC), ("warmup_gap_ms", STEADY_GAP_MS),
                ("warmup_hot_factor", STEADY_HOT_FACTOR))
STEADY_ITERS = 3
TELEM_STAGES = {"ozaki_full": ("fill", "gemm", "recon"), "ozaki2_full": ("scale", "slice", "gemm", "recon"),
                "gemm_bf16": ("gemm",), "gemm_bf16ext": ("gemm",), "gemm_int8": ("gemm",)}
_WARMUP_STAGE = re.compile(r"^WARMUP,stage=([^,\s]+)", re.M)
_COMPOSE_LINE = re.compile(r"^\s*compose\s*: ([\d.]+)", re.M)


def telem_need(s, tag, kv):
    """CONFIG 行（種類 tag・欄 kv）の実行が TELEM 行を要る段の集合（TELEM_STAGES に構成から決まる段を足したもの）．
      尾崎 I    K ブロックが複数（nkb>1）か PAIRLOOP（pairloop=1）なら，GEMM 段と再構成段を 1 回の掃き出しの中で交互に
                流すので（ozaki1_main.cpp の run_sweep．single_kb でない経路），掃き出しの段 sweep も要る
      尾崎 II   桁分割経路か，段の内訳に compose があれば合成段も要る．独立した合成を省いた構成（chunk=0 かつ 0 ms）を除く
      両方      全体の時間を通しで測った実行（time_whole が 0 でない．OZ_TIME_WHOLE）は通しの段 whole も要る（2026-11-04．
                それまでは WARMUP,stage=whole 行があるときだけ要った）"""
    need = set(TELEM_STAGES.get(tag, ()))
    if tag in ("ozaki_full", "ozaki2_full") and kv.get("time_whole", "0") not in ("0", ""):
        need.add("whole")
    if tag == "ozaki_full":
        nkb, pl = to_float(kv.get("nkb")), kv.get("pairloop")
        if (nkb is not None and nkb > 1) or pl == "1":
            need.add("sweep")
    elif tag == "ozaki2_full":
        dm = to_float(kv.get("digit_max"))
        line = _COMPOSE_LINE.search(s or "")
        # 桁積を GEMM 内で合成した法と 1 桁の法だけなら，内訳は 0 ms で計時の呼び出し自体が無い．
        omitted = kv.get("chunk") == "0" and line and finite_float(line.group(1)) == 0
        if not omitted and ((dm is not None and dm != 0) or line):
            need.add("compose")
    return need


def telem_stages(s):
    """TELEM 行の段の名前を並びどおりに返す（同じ段が 2 度出るかを timing_reasons が見る）．"""
    return [fields(m.group(1)).get("stage") for m in _TELEM.finditer(s or "")]


def telem(s):
    """TELEM 行（段ごとの計時区間のテレメトリ）を段の名前をキーにした dict で返す（値は数にできるものは float）．
    同じ段の行が複数あれば最初の行を使う（性能のログは 1 回の実行なので，2 度出るログは timing_reasons が拒む）．
    無ければ空の dict．"""
    out = dict()
    for m in _TELEM.finditer(s or ""):
        kv = fields(m.group(1))
        d = dict()
        for k, v in kv.items():
            x = to_float(v)
            d[k] = x if x is not None else v
        st = kv.get("stage")
        if st is not None and st not in out:
            out[st] = d
    return out
ARB_FW_CHECKED = consts.words("ARB_FW_CHECKED")   # 並びを確かめたファームウェアの版（lib/constants.tsv の注記）
_FWTELEM = re.compile(r"^FWTELEM,(.*)$", re.M)


def fwtelem_reasons(s):
    """FWTELEM 行（oz_timing.hpp．ファームウェアのテレメトリ表を UMD で読んだ記録．2026-10-23 から）の問題のリスト．
    行のあるログは，表を読めたこと（reader=umd），読み出しの失敗が無いこと（errors=0），表の版 fw_bundle が PROVENANCE の fw と
    同じで，AICLK を絞る仕組みの番号の並びを確かめた版（ARB_FW_CHECKED）であること，読んだカード dev が PROVENANCE の dev と
    同じことを要る（論文の電力の上限・Doppler の文はこの表の値で，読めないと TELEM の board_power_limit・arb が欠ける．2026-11-04）．
    行の無いログ（それより前）は見ない．"""
    r = []
    pv = provenance(s or "") or {}
    for line in _FWTELEM.findall(s or ""):
        d = fields(line)
        if d.get("reader") != "umd":
            r.append("ファームウェアのテレメトリ表が読めていない(FWTELEM reader=%s，why=%s)" % (d.get("reader"), d.get("why", "")))
            continue
        if finite_float(d.get("errors")) != 0:
            r.append("ファームウェアのテレメトリ表の読み出しに失敗がある(FWTELEM errors=%s)" % d.get("errors", "欄が無い"))
        fb = d.get("fw_bundle")
        if pv.get("fw") and fb != pv.get("fw"):
            r.append("FWTELEM の fw_bundle %s が PROVENANCE の fw %s と違う" % (fb, pv.get("fw")))
        if fb not in ARB_FW_CHECKED:
            r.append("AICLK を絞る仕組みの番号の並びをファームウェア %s で確かめていない（lib/constants.tsv の ARB_FW_CHECKED．"
                     "その版の tt-zephyr-platforms の aiclk_ppm.h の enum aiclk_arb_max を見てから足す）" % fb)
        if pv.get("dev") not in (None, "") and d.get("dev") != pv.get("dev"):
            r.append("FWTELEM の dev %s が PROVENANCE の dev %s と違う（テレメトリが別のカードを読んだ）" % (d.get("dev"), pv.get("dev")))
    return r


def timing_reasons(s, legacy=None, stages=None):
    """新しい形式の性能のログの計時の方式（timing=steady）と，各段の計時区間が定常状態にあったか（TELEM）の食い違い．
    計時した CONFIG 行が無いログ（単コアのタイル積など）は見ない．legacy（None なら OZ_ALLOW_LEGACY_LOGS=1 か）が真なら
    timing 欄の無い・cold のログは見ない（定常状態の計時より前のログを読むため）．今の形式でしか測っていない組
    （φ・単体 BF16 の検証）は呼び出し側が legacy=False を渡し，環境の指定によらず定常計時を要る．
    数の欄（CONFIG の warmup_*，TELEM の n・capped・drift_pct・calls・iters）は有限の数であることも要る．
    stages は定常状態（温めの打ち切り capped と drift_pct）を見る段の名前の集まり（None ならすべての段）．1 つの段の時間だけを
    値にする探針のログ（GEMM 段のサイクル数・再構成の 2x2 の再構成段）に，その段だけを渡す（使わない段のクロックの揺れで，
    値にする段が定常状態で測れたログを捨てない）．掃き出しの一部の段（sub=1．尾崎 I の GEMM 段・再構成段）は親の掃き出しの
    段で定常状態を見るので，その親の段も見る．段の欠け・計時の方式・回数・標本の検査はすべての段に当てる．"""
    legacy = legacy_allowed() if legacy is None else bool(legacy)
    tcf = [(t, kv) for t, kv in configs(s or "") if t in TIMED_TAGS]
    if not tcf:
        return []
    r = []
    steady = False
    for _, kv in tcf:
        t = kv.get("timing")
        if t == "steady":
            steady = True
            ws, tol = finite_float(kv.get("warmup_sec")), finite_float(kv.get("warmup_tol_pct"))
            if ws is None or ws < STEADY_WARMUP_SEC:
                r.append("定常状態の条件が論文と違う(warmup_sec=%s．%g 以上の有限の数のはず)"
                         % (kv.get("warmup_sec", "欄が無い"), STEADY_WARMUP_SEC))
            if tol is None or tol <= 0 or tol > STEADY_TOL_PCT:
                r.append("定常状態の条件が論文と違う(warmup_tol_pct=%s．0 より大きく %g 以下のはず)"
                         % (kv.get("warmup_tol_pct", "欄が無い"), STEADY_TOL_PCT))
            for k, want in STEADY_EXACT:
                v = finite_float(kv.get(k))
                if v is None or abs(v - want) > 1e-9 * want:
                    r.append("計時の手順が論文と違う(%s=%s．%g のはず)" % (k, kv.get(k, "欄が無い"), want))
        elif legacy:
            continue
        elif t is None:
            r.append("計時の方式の記録なし(CONFIG に timing 欄が無い．定常状態の計時より前のログ)")
        else:
            r.append("計時が定常状態でない(timing=%s)" % t)
    if not steady:
        return _uniq(r)
    tl = telem(s)
    if not tl:
        r.append("計時区間のテレメトリの記録なし(TELEM 行が無い)")
    else:
        # 段の欠けと重複．性能のログは 1 回の実行なので段ごとにちょうど 1 行（2 度目の行を telem が読み落とすと，
        # 後の行の capped・drift を見ない）．要る段は計時した実行の種類と構成から決まる段（telem_need）と，
        # 温めた段（WARMUP 行）と，sub=1 の段の親の段（群．掃き出しの一部の GEMM・再構成の区間は，親の掃き出しの段で
        # 定常状態を見るので，親の行が欠けると掃き出しの定常性を一度も見ないまま通ってしまう）
        names = telem_stages(s)
        dup = sorted({x for x in names if names.count(x) > 1}, key=str)
        if dup:
            r.append("同じ段の TELEM 行が 2 行以上ある(stage=%s)" % "・".join(str(x) for x in dup))
        need = set(_WARMUP_STAGE.findall(s or ""))
        for t, kv in tcf:
            need |= telem_need(s, t, kv)
        miss = sorted(need - set(tl))
        if miss:
            r.append("計時した段の TELEM 行が無い(stage=%s)" % "・".join(miss))
    scope = None if stages is None else set(stages) | {
        d.get("group") for st, d in tl.items() if st in stages and finite_float(d.get("sub")) == 1.0}
    for st, d in tl.items():
        if d.get("timing") != "steady":
            r.append("TELEM の計時の方式が違う(stage=%s，timing=%s)" % (st, d.get("timing")))
        n, capped, sub = finite_float(d.get("n")), finite_float(d.get("capped")), finite_float(d.get("sub"))
        if not n or n <= 0:
            r.append("計時区間のテレメトリが無い(stage=%s，n=%s)" % (st, d.get("n")))
            continue
        scoped = scope is None or st in scope
        # 計時区間のクロックの欠測（oz_timing.hpp の print_telem の miss・stale_ms．sysfs が読めずに捨てた回数と，標本が採取の
        # 間隔の 5 倍より古かった時間）．欠測のある区間は drift の計算から外してあるので，drift_pct だけでは見えない．
        # 欄のある行は 0 を要る（欄の無い行はこの欄より前のログ．2026-11-04 の点検で，説明にある検査が無かったのを足した）
        if scoped:
            for k in ("miss", "stale_ms"):
                if k in d and finite_float(d.get(k)) != 0:
                    r.append("計時区間のテレメトリに欠測がある(stage=%s，%s=%s)" % (st, k, d.get(k)))
        if scoped and (capped is None or capped != 0):
            r.append("温めが定常状態に届かないまま打ち切られた(stage=%s，capped=%s)" % (st, d.get("capped", "欄が無い")))
        # 計時の回数（STEADY_ITERS の注）．calls は計時の回数，iters はその反復の数の和
        calls, its = finite_float(d.get("calls")), finite_float(d.get("iters"))
        if calls is None or calls < 1 or calls != int(calls):
            r.append("計時の回数が読めない(stage=%s，calls=%s)" % (st, d.get("calls", "欄が無い")))
        elif sub not in (0.0, 1.0):
            r.append("TELEM の sub 欄が読めない(stage=%s，sub=%s)" % (st, d.get("sub", "欄が無い")))
        elif sub == 1.0:
            if its != 0:
                r.append("掃き出しの一部の段の反復の数が 0 でない(stage=%s，iters=%s)" % (st, d.get("iters", "欄が無い")))
        elif its is None or its != STEADY_ITERS * calls:
            r.append("計時の反復の数が論文と違う(stage=%s，calls=%s・iters=%s．各回 %d 回のはず)"
                     % (st, d.get("calls"), d.get("iters", "欄が無い"), STEADY_ITERS))
        if sub == 1.0:
            # 掃き出しの一部（基準を持たない．親の掃き出しの段そのものを見る）．親は sub=0 の TELEM 行を要る
            par = tl.get(d.get("group"))
            if (not isinstance(d.get("group"), str) or d.get("group") == st or par is None
                    or finite_float(par.get("sub")) != 0.0):
                r.append("掃き出しの一部の段の親の段の TELEM 行が無い(stage=%s，group=%s)" % (st, d.get("group", "欄が無い")))
            continue
        if not scoped:
            continue
        dp = finite_float(d.get("drift_pct"))
        if dp is None:
            r.append("計時区間の定常状態を確かめられない(stage=%s，drift_pct=%s)" % (st, d.get("drift_pct", "欄が無い")))
            continue
        if abs(dp) > STEADY_DRIFT_PCT:
            r.append("計時区間が定常状態でない(stage=%s，drift_pct=%.2f．絶対値が %g を超える)" % (st, dp, STEADY_DRIFT_PCT))
    r += fwtelem_reasons(s)
    return _uniq(r)


def configs(s):
    """全 CONFIG 行を [(タグ, dict)] で返す（タグは ozaki_full・ozaki2_full・gemm_bf16 など．s が None なら空）．"""
    return [(m.group(1), fields(m.group(2))) for m in _CONFIG.finditer(s or "")]


def config(s, tag=None):
    """最初の CONFIG 行（tag を与えればそのタグの行）を dict で返す．無ければ（s が None でも）None．"""
    for t, kv in configs(s):
        if tag is None or t == tag:
            return kv
    return None


def _uniq(xs):
    out = []
    for x in xs:
        if x not in out:
            out.append(x)
    return out
_RESULT_CFG = {tag: tuple(n for n, ty in RESULT_SCHEMA[tag] if ty == "i") for tag in OZAKI_TAGS}


def short(rev):
    return rev[:7] if rev and re.match(r"^[0-9a-f]{8,}$", rev) else (rev or "?")
_BUILD_KEYS = ("build_rev", "build_dirty", "build_sha")
_METAL_KEYS = ("metal", "metal_dirty", "metal_diff")
MACHINE_KEYS = consts.words("MACHINE_KEYS")


def provenance(s):
    """PROVENANCE 行を dict で返す（無ければ None）．1 本のログに rev・dirty・ビルド・tt-metal・イメージ・マシンの
    違う行が複数あれば（ONLY で後から足したときなど），rev を「混在(...)」・dirty を 1 とした dict を返す．"""
    ps = [fields(m.group(1)) for m in _PROV.finditer(s)]
    if not ps:
        return None
    keys = ("rev", "dirty") + _BUILD_KEYS + _METAL_KEYS + ("image", "allow_dirty") + MACHINE_KEYS
    sig = sorted({tuple(p.get(k, "unknown") for k in keys) for p in ps})
    if len(sig) > 1:
        revs = sorted({x[0] for x in sig})
        return {"rev": "混在(%s)" % "/".join(short(r) for r in revs), "dirty": "1", "mixed": "1"}
    return ps[0]
