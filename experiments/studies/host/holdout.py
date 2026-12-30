"""Make a new, disjoint input experiment with one prespecified calibration rule."""

from pathlib import Path

here = Path(__file__).resolve().parent
source = (here.parent / "series/series.cpp").read_text()


def change(old, new):
    global source
    if source.count(old) != 1:
        raise ValueError("unexpected series driver: " + old)
    source = source.replace(old, new)


change("n,n,n,12+i", "n,n,n,17+i")
change("bool fresh) {", "bool fresh, Oz2Run* fixed=nullptr) {")
change("Oz2Run* r=nullptr;", "Oz2Run* r=fixed;")
change("if (fresh || i==0)", "if (!fixed && (fresh || i==0))")
# Select the widest plan, breaking ties by the lowest training seed. Do so
# before preparing any evaluation programs. Never use test accuracy to tune it.
start = source.index("    Programs programs;")
stop = source.index("    programs.cache.clear();", start)
source = (
    source[:start]
    + r"""
    Programs programs;
    Inputs train;
    for (unsigned i=0;i<count;++i) {
        auto& x=train[i];
        oz_eval::gen_operands(x.a,x.b,n,n,n,7+i);
        std::printf("TRAIN,i=%u,ahash=%016llx,bhash=%016llx\n",i,
                (unsigned long long)oz_eval::fnv64(x.a),(unsigned long long)oz_eval::fnv64(x.b));
    }
    unsigned best=0;
    Oz2Plan selected;
    for(int round=-1;round<3;++round) {
        std::array<Oz2Plan,count> choices;
        auto start=Clock::now();
        unsigned k=0;
        for(unsigned i=0;i<count;++i) {
            choices[i]=programs.choose(train[i]);
            if(choices[i].b>choices[k].b) k=i;
        }
        double elapsed=ms(start);
        std::printf("CALIBRATION,round=%d,ms=%.6f,pick=%u,widths=%u|%u|%u|%u|%u\n",
            round,elapsed,k,choices[0].b,choices[1].b,choices[2].b,choices[3].b,choices[4].b);
        if(round>=0) check(best==k && choices[k].mo.m==selected.mo.m &&
            choices[k].mo.mode==selected.mo.mode && choices[k].two_pass==selected.two_pass &&
            choices[k].b==selected.b);
        best=k;
        selected=choices[k];
    }
    programs.prepare(train[best]);
    auto* fixed=programs.find(selected);
    check(fixed!=nullptr);
    for(const auto& x:data) programs.prepare(x);
    std::array<Record,3> each, calibrated;
    for(int j=-1;j<3;++j) {
        for(int step=0;step<3;++step) {
            Record warm;
            switch((step+std::max(0,j))%3) {
                case 0: programs.batch(data,j<0?warm:each[j],true); break;
                case 1: programs.batch(data,j<0?warm:first[j],false); break;
                case 2: programs.batch(data,j<0?warm:calibrated[j],false,fixed); break;
            }
        }
    }
"""
    + source[stop:]
)
change(
    'each[j].report("each",j,data);',
    """each[j].report("each",j,data);
        calibrated[j].report("calibrated",j,data);""",
)
Path("holdout.cpp").write_text(source)
