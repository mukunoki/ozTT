"""Generate host entry points next to a pristine copy of the measured code."""

from pathlib import Path


def change(text, before, after):
    if text.count(before) != 1:
        raise ValueError("unexpected host source: " + before)
    return text.replace(before, after)


# I uses the pair-loop sweep at this size for both p=10 and p=12.
d = Path("src/ozaki1/ozaki1_main.cpp").read_text()
h = Path("src/ozaki1/ozaki1_whole.hpp").read_text()
d = change(d, '#include "ozaki1/ozaki1_whole.hpp"', '#include "host1_whole.hpp"')
d = change(d, "whole_sweep(*sw, fs, br, t, wck);", "whole_sweep(*sw, fs, br, t, wck, op.A, op.Bm);")
pos = h.index("static void whole_sweep(")
head, sweep = h[:pos], h[pos:]
sweep = change(
    sweep,
    "oz_whole::Check& wck) {",
    """oz_whole::Check& wck,
        const std::vector<double>& a, const std::vector<double>& b) {""",
)
pos = sweep.rindex("}")
sweep = (
    sweep[:pos]
    + """
    const auto& c=s.c;
    host_measure::measure(md,a,b,s.in,br.rcn.out,c.auto_p,[&] {
        return oz_fp64_p(a,b,c.M,c.N,c.K,c.radix,c.dmax,c.nshift,c.ceil_mode())==c.p;
    },whole,[&] {
        return expdelta_check(md,fs.edA,"A",c.bf_ceil) && expdelta_check(md,fs.edB,"B",c.bf_ceil);
    });
"""
    + sweep[pos:]
)
Path("host1_whole.hpp").write_text('#include "host.hpp"\n' + head + sweep)
Path("host1.cpp").write_text(d)

# II records all the kernel dispatches in Oz2Whole. Use its existing replay order.
d = Path("src/ozaki2/ozaki2_main.cpp").read_text()
h = Path("src/ozaki2/ozaki2_whole.hpp").read_text()
assert "for (auto& f : steps_) f();" in h
h = change(h, "private:", "    void once() { for (auto& f : steps_) f(); }\nprivate:")
d = change(
    d, '#include "ozaki2/ozaki2_whole.hpp"', '#include "host2_whole.hpp"\n#include "host.hpp"'
)
# The normal uploader releases the host copies; keep originals for each replay.
d = change(
    d,
    "    upload_operands(r, A, B);",
    """    {
        auto a=A, b=B;
        upload_operands(r,a,b);
    }""",
)
mark = "    const bool acc_ok = print_report(r);"
d = change(
    d,
    mark,
    """    if (!r.whole || r.whole_same!=1) return 2;
    host_measure::measure(r.md,A,B,r,r.o64,r.auto_b,[&] {
        Oz2Plan p;
        p.M=r.M; p.N=r.N; p.K=r.K; p.S_req=opt.s_req;
        return choose_moduli_and_width(p,kn,A,B) && p.auto_b && p.b==r.b && p.S==r.S &&
            p.two_pass==r.two_pass && p.mo.m==r.mo.m && p.mo.mode==r.mo.mode;
    },[&] { r.whole->once(); },[&] {
        return expdelta_check(r.md,*r.edA,"A") && expdelta_check(r.md,*r.edB,"B");
    });
"""
    + mark,
)
Path("host2_whole.hpp").write_text(h)
Path("host2.cpp").write_text(d)
