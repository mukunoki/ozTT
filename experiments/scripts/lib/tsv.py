# -*- coding: utf-8 -*-
"""表（タブ区切りのテキスト）を読む部品（lib/consts.py の定数の表と lib/routes.py の経路の表が共有する．単独では実行しない）．

表の書き方（scripts/lib/constants.tsv・scripts/routes.tsv の冒頭の注記と，シェルの読み手 lib/consts.sh・routes.sh の規則と同じ）：
  ・# で始まる行と空行は読まない（空白だけの行は空行に数えない．シェルの読み手と同じく列の数の誤りになる）．
  ・注記の「# rows=<n>」（最初の 1 行）が，見出しの後の行の数．行を足す・消したら一緒に直す（行が消えたのに気づかず，
    読む経路・定数が黙って減らないように）．
  ・最初の読む行が見出し（列名の並び．同じ列名を 2 つ置かない）．
  ・どの行も見出しと同じ列の数で，空欄を作らない（該当しない欄は表ごとの決まりで - などと書く）．
どれかが外れれば ValueError（表の名前・パス・行番号つき）で止まり，一部の行だけを返さない．
"""
import re

_ROWS = re.compile(r"# rows=([0-9]+)")


def read_table(path, what):
    """表 path（what は説明に使う表の名前）を読み，(見出しの列名の並び, [(行番号, 値の並び)]) を返す（規則は冒頭）．"""
    head, rows, want = None, [], None
    with open(path, encoding="utf-8") as f:
        for i, ln in enumerate(f, 1):
            ln = ln.rstrip("\n")
            m = _ROWS.fullmatch(ln)
            if m:
                want = int(m.group(1)) if want is None else want
                continue
            if not ln or ln.startswith("#"):
                continue
            c = ln.split("\t")
            if head is None:
                if len(set(c)) != len(c) or not all(c):
                    raise ValueError("%s %s の見出しに同じ列名か空の列名がある: %r" % (what, path, ln))
                head = c
                continue
            if len(c) != len(head) or not all(c):
                raise ValueError("%s %s の %d 行目の列が %d 個か空欄がある（見出しは %d 個．空欄は作らない）: %r"
                                 % (what, path, i, len(c), len(head), ln))
            rows.append((i, c))
    if head is None:
        raise ValueError("%s %s に見出し行が無い" % (what, path))
    if want is None:
        raise ValueError("%s %s に行の数の注記「# rows=<n>」が無い" % (what, path))
    if len(rows) != want:
        raise ValueError("%s %s の行が %d 行で，注記の rows=%d と違う（行を足した・消したなら注記も直す）"
                         % (what, path, len(rows), want))
    return head, rows
