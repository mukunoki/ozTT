// SPDX-License-Identifier: Apache-2.0
// Five consecutive row-major FP64 products on the host. No input generation,
// reference computation or output comparisons in the elapsed time.
#include <array>
#include <chrono>
#include <fstream>
#include <stdexcept>
#ifdef SERIES_CPU
#include "common/host_eval.hpp"
#include <cblas.h>
#else
#include "series_driver.hpp"
#endif

namespace {
using Clock = std::chrono::steady_clock;
using Matrix = std::vector<double>;
constexpr unsigned n = 3520, count = 5;
struct Input { Matrix a, b, high, low; };
using Inputs = std::array<Input, count>;
using Outputs = std::array<Matrix, count>;
double ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now()-start).count();
}
void check(bool ok) {
    if (!ok) throw std::runtime_error("series check failed");
}
void inputs(Inputs& batch) {
    std::ifstream in("power.txt");
    for (unsigned i=0; i<count; ++i) {
        auto& [a,b,h,l] = batch[i];
        if (std::getenv("OZ_PHI")) {
            oz_eval::gen_operands(a,b,n,n,n,12+i);
        } else {
            Matrix x(2*n-1), y(2*n-1);
            for (size_t j=0; j<x.size(); ++j) check(bool(in >> x[j] >> y[j]));
            a.resize(n*n); b.resize(n*n);
            for (size_t k=0; k<n; ++k) {
                double sx=0, sy=0;
                for (size_t j=0; j<n; ++j) { sx+=x[k+j]; sy+=y[k+j]; }
                for (size_t j=0; j<n; ++j) {
                    a[k*n+j]=x[k+j]-sx/n;
                    b[j*n+k]=y[k+j]-sy/n;
                }
            }
        }
        std::printf("INPUT,i=%u,ahash=%016llx,bhash=%016llx\n",i,
                    (unsigned long long)oz_eval::fnv64(a),(unsigned long long)oz_eval::fnv64(b));
    }
}
struct Record {
    Outputs c;
    std::array<unsigned,count> width{}, passes{}, program{};
    double total=0, select=0, device=0;
    void report(const char* name, int round, const Inputs& data) const {
        std::printf("BATCH,policy=%s,round=%d,ms=%.6f,select=%.6f,device=%.6f\n",
                    name,round,total,select,device);
        for (unsigned i=0; i<count; ++i) {
            const auto acc=oz_eval::accuracy(c[i],data[i].high,data[i].low);
            check(std::isfinite(acc.rel_fro));
#ifndef SERIES_CPU
            std::printf("PROGRAM,policy=%s,round=%d,i=%u,id=%u\n",name,round,i,program[i]);
#endif
            std::printf("ITEM,policy=%s,round=%d,i=%u,b=%u,passes=%u,rel=%.17g,chash=%016llx\n",
                name,round,i,width[i],passes[i],acc.rel_fro,(unsigned long long)acc.chash);
        }
    }
};
#ifdef SERIES_CPU
void batch(const Inputs& data, Record& run) {
    auto start=Clock::now();
    for (unsigned i=0;i<count;++i)
        cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,n,n,n,1.,data[i].a.data(),n,
                    data[i].b.data(),n,0.,run.c[i].data(),n);
    run.total=ms(start);
}
#else
// Cache only executable programs and their buffers. A fresh policy still has
// to compute its plan on each input. Never use the reference to select it.
struct Programs {
    Oz2Diag dg=oz2_diag_from_env();
    Oz2Knobs kn=oz2_knobs_from_env(dg);
    std::shared_ptr<dist::MeshDevice> md=dist::MeshDevice::create_unit_mesh(0);
    std::vector<std::unique_ptr<Oz2Run>> cache;
    Oz2Plan choose(const Input& x) {
        Oz2Plan p;
        p.M=p.N=p.K=n; p.S_req=24;
        check(choose_moduli_and_width(p,kn,x.a,x.b) && p.auto_b);
        return p;
    }
    Oz2Run* find(const Oz2Plan& p) {
        for (auto& r: cache)
            if (r->b==p.b && r->two_pass==p.two_pass && r->mo.m==p.mo.m &&
                r->mo.mode==p.mo.mode && r->S==p.S) return r.get();
        return nullptr;
    }
    void prepare(const Input& x) {
        auto p=choose(x);
        if (find(p)) return;
        std::printf("PLANID,id=%zu,b=%u,passes=%d,moduli=",cache.size(),p.b,p.two_pass?2:1);
        for (int j=0;j<p.mo.s;++j)
            std::printf("%s%d:%d",j?"|":"",p.mo.m[j],p.mo.mode[j]);
        std::puts("");
        auto& r=*cache.emplace_back(std::make_unique<Oz2Run>());
        static_cast<Oz2Plan&>(r)=p;
        r.kn=kn; r.dg=dg; r.whole.emplace(); r.md=md;
        r.warmup=1; r.iters=1;
        r.gd=md->compute_with_storage_grid_size();
        check(dg.whole && !dg.nof64 && plan_panels(r,r.gd,kn));
        Matrix a=x.a, b=x.b;
        upload_operands(r,a,b);
        r.dram0=dram_free(md);
        check(plan_bands(r,r.dram0,r.out_written,kn.bands) && r.whole_fits);
        scale_and_slice(r);
        for (r.band=0;r.band<r.nband;r.band++) {
            if (r.nband>1) slice_band(r);
            run_gemm_stage(r);
            run_recon_stage(r);
        }
        check(read_back_and_verify(r));
        run_whole(r);
        check(r.whole_same==1);
    }
    void batch(const Inputs& data, Record& run, bool fresh) {
        auto& cq=md->mesh_command_queue();
        Oz2Run* r=nullptr;
        auto start=Clock::now();
        for (unsigned i=0;i<count;++i) {
            if (fresh || i==0) {
                auto s=Clock::now();
                r=find(choose(data[i]));
                check(r!=nullptr);
                run.select+=ms(s);
            }
            run.width[i]=r->b;
            run.passes[i]=r->two_pass?2:1;
            for (size_t j=0;j<cache.size();++j)
                if (cache[j].get()==r) run.program[i]=j;
            std::vector<uint32_t> zeros(r->gd.x*r->gd.y*1024,0);
            dist::EnqueueWriteMeshBuffer(cq,r->flgA,zeros,false);
            dist::EnqueueWriteMeshBuffer(cq,r->flgB,zeros,false);
            dist::Finish(cq);
            upload_operand_f64(md,data[i].a,n,n,r->rAf64);
            upload_operand_f64(md,data[i].b,n,n,r->rBf64);
            auto t=Clock::now();
            r->whole->once();
            dist::Finish(cq);
            run.device+=ms(t);
            std::vector<uint32_t> out(size_t(n)*n*2);
            dist::EnqueueReadMeshBuffer(cq,out,r->o64,true);
            check(expdelta_check(md,*r->edA,"A") && expdelta_check(md,*r->edB,"B"));
            run.c[i]=untilize_f64(out,n,n);
        }
        run.total=ms(start);
    }
};
#endif
}

int main() {
    Inputs data;
    inputs(data);
    std::array<Record,3> first;
#ifdef SERIES_CPU
    std::printf("DEVICE,version=%s,threads=%d\n",openblas_get_config(),openblas_get_num_threads());
    Record warm;
    for (auto& c: warm.c) c.resize(n*n);
    for (auto& rec: first) for (auto& c:rec.c) c.resize(n*n);
    auto start=Clock::now();
    do { batch(data,warm); } while(ms(start)<10000.);
    for (auto& rec:first) batch(data,rec);
#else
    Programs programs;
    for (const auto& x:data) programs.prepare(x);
    std::array<Record,3> each;
    for (bool fresh: {true,false}) {
        Record warm;
        programs.batch(data,warm,fresh);
    }
    for (int j=0;j<3;++j) {
        for (bool fresh: {j!=1,j==1})
            programs.batch(data,fresh?each[j]:first[j],fresh);
    }
    programs.cache.clear();
    check(programs.md->close());
#endif
    for (auto& x:data) oz_eval::reference_gemm(x.a,x.b,n,n,n,x.high,x.low);
    for (int j=0;j<3;++j) {
#ifdef SERIES_CPU
        first[j].report("cpu",j,data);
#else
        first[j].report("first",j,data);
        each[j].report("each",j,data);
#endif
    }
}
