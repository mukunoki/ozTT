# -*- coding: utf-8 -*-
"""scripts/lib/constants.tsv（測る側と検査する側が同じ値を使う定数の正本）を読む Python の部品（単独では実行しない）．

    from lib import consts
    consts.num("APPROVED_TMAX")     # 60.0
    consts.words("PHIN_PHIS")       # ("0.5", "1", "2", "4", "8")
    consts.get("OOM_RE")            # 値の文字列そのまま

値の意味は constants.tsv の注記．bash の読み手は lib/consts.sh の const_get で，表を確かめる規則も同じ（見出し
name<TAB>value・2 列・空でない値・名前の重複なし・名前の行の数が「# rows=<n>」と同じ．表の共通の読み方は lib/tsv.py）．
外れれば ValueError で止める（壊れた表から一部の値だけを読まない）．表は最初に値を引いたときに 1 度だけ読む（import しただけ
では読まない）．
"""
import os

from lib.tsv import read_table

TSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "constants.tsv")
_TABLE = {}


def table(path=TSV):
    """表全体を {名前: 値の文字列} で返す（読み方の規則は冒頭．列の数・空欄・行の数は lib/tsv.read_table が確かめる）．"""
    if path in _TABLE:
        return _TABLE[path]
    head, rows = read_table(path, "定数の表")
    if head != ["name", "value"]:
        raise ValueError("定数の表 %s の見出しが name<TAB>value でない: %r" % (path, "\t".join(head)))
    out = {}
    for _, (k, v) in rows:
        if k in out:
            raise ValueError("定数の表 %s に %s の行が 2 つある" % (path, k))
        out[k] = v
    _TABLE[path] = out
    return out


def get(name):
    """名前 name の値（文字列）．無ければ ValueError．"""
    t = table()
    if name not in t:
        raise ValueError("定数の表 %s に %s の行が無い" % (TSV, name))
    return t[name]


def words(name):
    """値を空白で分けた語の並び（tuple）．"""
    return tuple(get(name).split())


def num(name):
    """値を 1 つの数（float）として．数でなければ ValueError．"""
    v = get(name)
    try:
        return float(v)
    except ValueError:
        raise ValueError("定数の表 %s の %s=%r は数でない" % (TSV, name, v))
