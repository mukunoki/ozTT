// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "common/host_eval.hpp"
#include <fstream>
#include <stdexcept>

// Identical row-major FP64 operands for the two original drivers and BLAS.
// A lag here is one recorded observation. Do not impute missing hours.
inline void paper_operands(std::vector<double>& A, std::vector<double>& B,
                           uint32_t m, uint32_t k, uint32_t n) {
    const char* value = std::getenv("PAPER_CASE");
    const std::string name = value ? value : "random";
    if (m != k || k != n || n < 2 || n % 2)
        throw std::invalid_argument("expected an even square size");
    if (name != "random" && std::getenv("OZ_PHI"))
        throw std::invalid_argument("OZ_PHI only applies to random inputs");
    if (name == "bike") {
        std::ifstream in("bike.txt");
        std::vector<double> x(2*n-1), y(2*n-1);
        for (size_t j=0; j<x.size(); ++j)
            if (!(in >> x[j] >> y[j])) throw std::runtime_error("missing bike observations");
        A.resize(size_t(n)*n);
        B.resize(A.size());
        for (size_t i=0; i<n; ++i) {
            double sx=0, sy=0;
            for (size_t j=0; j<n; ++j) { sx+=x[i+j]; sy+=y[i+j]; }
            for (size_t j=0; j<n; ++j) {
                A[i*n+j] = x[i+j] - sx/n;
                B[j*n+i] = y[i+j] - sy/n;
            }
        }
    } else if (name=="positive") {
        // Match the interval and size of the previously published GPU study.
        oz_eval::gen_operands(A,B,n,n,n);
        for (auto* matrix : {&A,&B})
            for (double& x : *matrix) x=5.5+4.5*x;
    } else if (name=="cancel") {
        // AB = [X X] [Y; -(1-2^-12)Y]. The subtraction is ill-conditioned.
        oz_eval::gen_operands(A,B,n,n,n);
        for (size_t i=0; i<n; ++i)
            for (size_t j=0; j<n/2; ++j) {
                A[i*n+j+n/2]=A[i*n+j];
                B[(j+n/2)*n+i]=-(1.-0x1p-12)*B[j*n+i];
            }
    } else if (name=="random") {
        oz_eval::gen_operands(A,B,n,n,n);
    } else throw std::invalid_argument("unknown PAPER_CASE");
    std::printf("OPERANDS,case=%s,n=%u,ahash=%016llx,bhash=%016llx\n",name.c_str(),n,
                (unsigned long long)oz_eval::fnv64(A),(unsigned long long)oz_eval::fnv64(B));
}
