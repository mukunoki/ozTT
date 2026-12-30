// SPDX-License-Identifier: Apache-2.0
#include "bounds.hpp"
#include "common/host_eval.hpp"
#include <cblas.h>
#include <fstream>
#include <stdexcept>

using practical::Matrix;
int main(int argc,char** argv) try {
    if (argc!=3) throw std::runtime_error("check dump seed");
    std::ifstream in(argv[1],std::ios::binary);
    in.exceptions(std::ios::failbit|std::ios::badbit);
    char magic[8]; uint32_t dim[4];
    in.read(magic,8); in.read((char*)dim,16);
    const unsigned n=dim[0], seed=oz_env::arg_u32(argc,argv,2,7);
    if (std::string(magic,8)!=std::string("OZDUMP1\0",8) || n<2 || n>14080 ||
        dim[1]!=n || dim[2]!=n || dim[3]) throw std::runtime_error("bad header");
    const size_t count=size_t(n)*n;
    Matrix a,b,hi(count),lo(count),c(count),cpu(count),ma(n),mb(n);
    for (auto v:{&c,&hi,&lo,&ma,&mb}) in.read((char*)v->data(),8*v->size());
    if (in.peek()!=EOF) throw std::runtime_error("extra data");
    oz_eval::gen_operands(a,b,n,n,n,seed);
    std::printf("OPERANDS,n=%u,seed=%u,ahash=%016llx,bhash=%016llx\n",n,seed,
                (unsigned long long)oz_eval::fnv64(a),(unsigned long long)oz_eval::fnv64(b));
    Matrix x(n),y(n);
    for (size_t k=0;k<count;++k) {
        x[k/n]=std::max(x[k/n],std::abs(a[k]));
        y[k%n]=std::max(y[k%n],std::abs(b[k]));
    }
    if (x!=ma || y!=mb) throw std::runtime_error("inputs disagree with dump");
    cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,n,n,n,1.,a.data(),n,b.data(),n,0.,cpu.data(),n);
    practical::Bounds test(n,a,b);
    test.report("p150a",c,hi,lo);
    test.report("OpenBLAS",cpu,hi,lo);
} catch (const std::exception& e) { std::fprintf(stderr,"check failed: %s\n",e.what()); return 1; }
