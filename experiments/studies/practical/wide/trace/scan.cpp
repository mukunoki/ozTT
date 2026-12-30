// SPDX-License-Identifier: Apache-2.0
// Scan device dumps once. Keep every violation, every maximum, and the
// original affected entries for paired comparisons across configurations.
#include "common/host_eval.hpp"
#include <cblas.h>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <set>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    constexpr int n = 14080;
    constexpr size_t nn = size_t(n)*n;
    using Array = std::vector<double>;
    Array a, b, scale(nn), out(nn), hi(nn), lo(nn), cpu(nn);
    oz_eval::gen_operands(a, b, n, n, n, 7);
    assert(oz_eval::fnv64(a) == 0x06a054c9ebbe99f2ULL && oz_eval::fnv64(b) == 0x4db5bcc9a3ab3784ULL);
    auto gemm = [&](Array& c) {
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n,n,n,
                    1., a.data(),n, b.data(),n, 0., c.data(),n);
    };
    gemm(cpu);
    assert(oz_eval::fnv64(cpu) == 0xe1f35de07b7e43dbULL);
    for (auto* v : {&a, &b}) for (double& x : *v) x = std::abs(x);
    gemm(scale);
    // Same Dot2 and |A||B| test as practical/bounds.cpp, retaining the sign.
    constexpr double gamma = n*0x1p-53/(1.-n*0x1p-53);
    auto ratio = [&](size_t k) {
        auto [h,l] = oz_eval::accuracy_reference(hi[k],lo[k]);
        double r = ((out[k]-h)-l)/scale[k]/gamma;
        assert(std::isfinite(r));
        return r;
    };
    std::set<size_t> original;
    assert(argc > 1 && std::string(argv[1]) == "extended-19");
    puts("run,chash,violations,i,j,out,cpu,ratio");
    for (int f = 1; f < argc; ++f) {
        std::string name = argv[f];
        std::ifstream in(name+".bin",std::ios::binary);
        in.exceptions(std::ios::failbit | std::ios::badbit);
        char magic[8];
        uint32_t dim[4];
        in.read(magic,8);
        in.read((char*)dim,16);
        assert(std::string(magic,8) == std::string("OZDUMP1\0",8));
        assert(dim[0] == n && dim[1] == n && dim[2] == n && !dim[3]);
        for (auto* v : {&out,&hi,&lo}) in.read((char*)v->data(),8*nn);
        auto hash = (unsigned long long)oz_eval::fnv64(out);
        std::set<size_t> points;
        double worst = 0.;
        size_t index = 0;
        for (size_t k = 0; k < nn; ++k) {
            double r = std::abs(ratio(k));
            if (r > 1) points.insert(k);
            if (r > worst) { index = k; worst = r; }
        }
        auto count = points.size();
        if (f == 1) {
            original = points;
            original.insert(size_t(5209)*n+9065);  // Additional violation in boost-19.
        }
        if (name.starts_with("extended-") || name.starts_with("boost-"))
            points.insert(original.begin(),original.end());
        points.insert(size_t(4604)*n+9065);
        points.insert(index);
        for (auto k : points)
            printf("%s,%016llx,%zu,%zu,%zu,%a,%a,%.17g\n",
                   name.c_str(),hash,count,k/n,k%n,out[k],cpu[k],ratio(k));
        fprintf(stderr,"%s %016llx count=%zu max=%.10g at (%zu,%zu)\n",
                name.c_str(),hash,count,worst,index/n,index%n);
        fflush(stdout);
    }
}
