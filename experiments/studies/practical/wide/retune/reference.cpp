// SPDX-License-Identifier: Apache-2.0
#include "reference.hpp"
int main(int argc, char** argv) {
    if (argc != 4) return 2;
    const unsigned n = std::stoul(argv[1]), seed = std::stoul(argv[2]);
    retune::Matrix a,b,hi,lo;
    oz_eval::gen_operands(a,b,n,n,n,seed);
    oz_eval::reference_gemm(a,b,n,n,n,hi,lo);
    retune::Header h{n,oz_eval::fnv64(a),oz_eval::fnv64(b),oz_eval::fnv64(hi),oz_eval::fnv64(lo)};
    std::ofstream file(argv[3], std::ios::binary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.write(reinterpret_cast<const char*>(h.data()),sizeof h);
    for (auto* v : {&hi,&lo}) file.write(reinterpret_cast<const char*>(v->data()),8*v->size());
    file.close();
    printf("n=%u seed=%u\n", n, seed);
}
