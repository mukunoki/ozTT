// SPDX-License-Identifier: Apache-2.0
// Keep the denominator and Dot2 pair in memory for all runs on the same inputs.
#include "reference.hpp"
#include "../../bounds.hpp"
#include <cblas.h>
#include <string>

int main(int argc, char** argv) try {
    if (argc < 5) throw std::runtime_error("check n seed file.ref OUT.c ...");
    unsigned n = std::stoul(argv[1]), seed = std::stoul(argv[2]);
    practical::Matrix a,b,hi,lo,c(size_t(n)*n);
    oz_eval::gen_operands(a,b,n,n,n,seed);
    retune::load(argv[3],a,b,n,n,n,hi,lo);
    printf("OPERANDS,n=%u,seed=%u,ahash=%016llx,bhash=%016llx\n",n,seed,
           (unsigned long long)oz_eval::fnv64(a),(unsigned long long)oz_eval::fnv64(b));
    cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,n,n,n,1.,a.data(),n,b.data(),n,0.,c.data(),n);
    practical::Bounds test(n,a,b);
    test.report("OpenBLAS",c,hi,lo);
    for (int i=4; i<argc; ++i) {
        const char* path = argv[i];
        std::ifstream file(path, std::ios::binary);
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file.read(reinterpret_cast<char*>(c.data()),8*c.size());
        if (file.peek() != EOF) throw std::runtime_error("extra data in output");
        printf("OUTPUT,%s\n",path);
        test.report("p150a",c,hi,lo);
    }
} catch (const std::exception& e) {
    std::fprintf(stderr,"check failed: %s\n",e.what());
    return 1;
}
