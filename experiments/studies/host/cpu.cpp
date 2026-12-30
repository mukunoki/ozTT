// SPDX-License-Identifier: Apache-2.0
#define HOST_CPU
#include "host.hpp"
#include <cblas.h>

int main() {
    using namespace host_measure;
    std::printf("DEVICE,version=%s,threads=%d\n",openblas_get_config(),openblas_get_num_threads());
    Matrix a,b,c(length),saved[3];
    for(auto& out:saved) out.resize(length);
    oz_eval::gen_operands(a,b,n,n,n,7);
    inputs(a,b);
    auto product=[&](Matrix& out) {
        cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,n,n,n,1.,a.data(),n,
                    b.data(),n,0.,out.data(),n);
    };
    const auto start=Clock::now();
    do { product(c); } while(ms(start,Clock::now())<10000.);
    std::printf("WARM,ms=%.6f\n",ms(start,Clock::now()));
    for(int j=0;j<3;++j) {
        const auto t=Clock::now();
        product(saved[j]);
        const auto end=Clock::now();
        std::printf("HOSTRUN,round=%d,total=%.6f\n",j,ms(t,end));
    }
    for(int j=0;j<3;++j) {
        std::printf("OUTPUT,round=%d,chash=%016llx\n",j,(unsigned long long)oz_eval::fnv64(saved[j]));
    }
}
