// SPDX-License-Identifier: Apache-2.0
#include "bounds.hpp"
#include "common/host_eval.hpp"
#include <stdexcept>
#include <limits>
#ifdef PAPER_OPENBLAS
#include <cblas.h>
#endif

namespace practical {
Bounds::Bounds(unsigned dim, const Matrix& left, const Matrix& right)
    : a(left), b(right), n(dim) {
    if (!n || n > 16384 || a.size() != size_t(n)*n || b.size() != a.size())
        throw std::invalid_argument("bounds dimensions");
    Matrix x(a), y(b);
    for (double& v:x) v = std::fabs(v);
    for (double& v:y) v = std::fabs(v);
    d.resize(x.size());
#ifdef PAPER_OPENBLAS
    cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,n,n,n,1.,x.data(),n,
                y.data(),n,0.,d.data(),n);
#else
    // Portable host implementation for the RTX machine without BLAS headers.
    #pragma omp parallel for schedule(static)
    for (unsigned i=0; i<n; i+=32)
        for (unsigned j=0; j<n; j+=128)
            for (unsigned k=0; k<n; ++k)
                for (unsigned r=i; r<std::min(n,i+32); ++r) {
                    const double v=x[r*n+k];
                    #pragma omp simd
                    for (unsigned c=j; c<std::min(n,j+128); ++c)
                        d[r*n+c] += v*y[k*n+c];
                }
#endif
}

static double ratio(double residual, double denominator) {
    if (!std::isfinite(residual) || !std::isfinite(denominator) || denominator<0)
        throw std::runtime_error("nonfinite residual or invalid denominator");
    if (denominator==0)
        return residual==0 ? 0. : std::numeric_limits<double>::infinity();
    return std::abs(residual)/denominator;
}

Error Bounds::evaluate(const Matrix& out, const Matrix& hi, const Matrix& lo) const {
    if (out.size()!=d.size() || hi.size()!=d.size() || lo.size()!=d.size())
        throw std::invalid_argument("output dimensions");
    const double gamma=n*0x1p-53/(1.-n*0x1p-53);
    Error e{gamma,0,0,0,0,0};
    for (size_t k=0;k<d.size();++k) {
        const auto [h,l]=oz_eval::accuracy_reference(hi[k],lo[k]);
        const double v=ratio((out[k]-h)-l,d[k])/gamma;
        e.zeros += d[k]==0;
        e.violations += v>1.;
        if (v>e.worst) { e.worst=v; e.index=k; }
    }
    // Independent binary128 check of the maximum, including the scale.
    __float128 exact=0, scale=0;
    const size_t i=e.index/n, j=e.index%n;
    for (unsigned k=0;k<n;++k) {
        const __float128 x=(__float128)a[i*n+k]*b[k*n+j];
        exact+=x; scale+=x<0 ? -x : x;
    }
    const __float128 diff=out[e.index]-exact;
    if (scale==0) e.quad=ratio(diff==0 ? 0. : 1.,0.);
    else e.quad=std::abs(double(diff/(scale*gamma)));
    if (std::isinf(e.worst)!=std::isinf(e.quad) || std::isnan(e.quad) ||
        std::abs(e.quad-e.worst)>1e-6*std::max(e.worst,1e-12))
        throw std::runtime_error("worst entry disagrees with binary128");
    return e;
}

void Bounds::report(const char* device, const Matrix& out, const Matrix& hi, const Matrix& lo) const {
    const auto e=evaluate(out,hi,lo);
    const auto f=oz_eval::accuracy(out,hi,lo);
    if (!std::isfinite(f.rel_fro)) throw std::runtime_error("invalid norm");
    std::printf("ERR,device=%s,chash=%016llx,fro=%.17g,bits=%.9f,gamma=%.17g,worst=%.17g,"
                "count=%zu,total=%zu,zeros=%zu,i=%zu,j=%zu,quad=%.17g\n",
                device,(unsigned long long)f.chash,f.rel_fro,f.ebits,e.gamma,e.worst,e.violations,
                d.size(),e.zeros,e.index/n,e.index%n,e.quad);
    std::fflush(stdout);
}
}
