// SPDX-License-Identifier: Apache-2.0
// Companion to ../workloads/blas.cpp. Share a single, untimed Dot2 reference
// across the selected modulus counts for each square matrix size.
#ifdef PAPER_BOUNDS
#include "../practical/gpu_inputs.hpp"
#else
#include "../workloads/inputs.hpp"
#endif
#include <gemmul8.hpp>
#include <chrono>
#include <stdexcept>

using Clock = std::chrono::steady_clock;
using Matrix = std::vector<double>;

static void check(cudaError_t s) {
    if (s != cudaSuccess) throw std::runtime_error(cudaGetErrorString(s));
}
static void check(cublasStatus_t s) {
    if (s != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuBLAS status " + std::to_string(s));
}

template<gemmul8::Backend backend>
static void measure(cublasLtHandle_t handle, int n, int count, const double* a, const double* b,
                    double* c, const Matrix& hi, const Matrix& lo, Matrix& out, bool fast=false
#ifdef PAPER_BOUNDS
                    , const practical::Bounds* bounds=nullptr
#endif
                    ) {
    const char* name = backend == gemmul8::Backend::INT8 ? "INT8" : "FP8";
    const double one = 1., zero = 0.;
    // FP64 row-major C=AB via column-major C^T=B^T A^T.
    // Both operands are scaled and split on every invocation.
    auto multiply = [&](void* work) {
        return gemmul8::gemmLt<backend>(
            handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n,
            &one, b, n, a, n, &zero, c, n, count, fast, work);
    };
    const double required = multiply(nullptr).at(0);
    if (!(required > 0 && required < 0x1p53 && required == std::floor(required)))
        throw std::runtime_error("invalid workspace size");
    void* work = nullptr;
    check(cudaMalloc(&work, size_t(required)));
    check(cudaMemset(c, 0xff, out.size() * sizeof(double)));
    check(cudaDeviceSynchronize());
    const auto begin = Clock::now();
    double warm;
    do {
        multiply(work);
        check(cudaDeviceSynchronize());
        warm = std::chrono::duration<double>(Clock::now() - begin).count();
    } while (warm < 10.);
    constexpr int repeats = 3;
    const auto start = Clock::now();
    for (int j = 0; j < repeats; ++j) multiply(work);
    check(cudaDeviceSynchronize());
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count() / repeats;
    check(cudaMemcpy(out.data(), c, out.size()*sizeof(double), cudaMemcpyDeviceToHost));
    check(cudaFree(work));
    const auto acc = oz_eval::accuracy(out, hi, lo);
    if (!std::isfinite(acc.rel_fro) || !(ms > 0)) throw std::runtime_error("invalid result");
    std::printf("BASELINE,backend=%s,moduli=%d,fastmode=%d,reuse=0,workspace=%.0f,n=%d,"
                "warm_s=%.6f,iters=%d,ms=%.6f,chash=%016llx,rel_fro=%.17g,bits=%.2f\n",
                name, count, int(fast), required, n, warm, repeats, ms,
                (unsigned long long)acc.chash, acc.rel_fro, acc.ebits);
#ifdef PAPER_BOUNDS
    if (!bounds) throw std::runtime_error("missing bounds");
    bounds->report(name,out,hi,lo);
#endif
    std::fflush(stdout);
}

int main(int argc, char** argv) try {
    if (argc != 2) throw std::invalid_argument("usage: gemmul8 N");
    const auto n = oz_env::arg_u32(argc,argv,1,0);
    if (n != 3520 && n != 7040 && n != 14080) throw std::invalid_argument("bad size");
    Matrix A, B, hi, lo;
#ifdef PAPER_BOUNDS
    practical_operands(A,B,n);
#else
    paper_operands(A, B, n, n, n);
#endif
    if (std::getenv("PAPER_CHECK_INPUTS")) return 0;

    check(cudaSetDevice(0));
    cudaDeviceProp prop{};
    int driver = 0, runtime = 0, version = 0;
    check(cudaGetDeviceProperties(&prop, 0));
    check(cudaDriverGetVersion(&driver));
    check(cudaRuntimeGetVersion(&runtime));
    cublasHandle_t query;
    check(cublasCreate(&query));
    check(cublasGetVersion(query, &version));
    check(cublasDestroy(query));
    cublasLtHandle_t handle;
    check(cublasLtCreate(&handle));
    std::printf("DEVICE,name=%s,cc=%d.%d,driver=%d,runtime=%d,cublas=%d,policy=gemmul8,uuid=",
                prop.name, prop.major, prop.minor, driver, runtime, version);
    for (const auto byte : prop.uuid.bytes) std::printf("%02x",static_cast<unsigned char>(byte));
    std::puts("");
    std::fflush(stdout);
    oz_eval::reference_gemm(A, B, n, n, n, hi, lo);
    Matrix C(A.size());
    const size_t bytes = A.size()*sizeof(double);
    double *a, *b, *c;
    check(cudaMalloc(&a, bytes));
    check(cudaMalloc(&b, bytes));
    check(cudaMalloc(&c, bytes));
    check(cudaMemcpy(a, A.data(), bytes, cudaMemcpyHostToDevice));
    check(cudaMemcpy(b, B.data(), bytes, cudaMemcpyHostToDevice));
#ifdef PAPER_BOUNDS
    const practical::Bounds bounds(n,A,B);
    for (bool fast : {false,true}) {
        for (int s : {14,15,16})
            measure<gemmul8::Backend::INT8>(handle,n,s,a,b,c,hi,lo,C,fast,&bounds);
        for (int s : {10,11,12})
            measure<gemmul8::Backend::FP8>(handle,n,s,a,b,c,hi,lo,C,fast,&bounds);
    }
#else
    for (int s : {13, 14, 15})
        measure<gemmul8::Backend::INT8>(handle, n, s, a, b, c, hi, lo, C);
    for (int s : {9, 10, 11})
        measure<gemmul8::Backend::FP8>(handle, n, s, a, b, c, hi, lo, C);
#endif
    check(cudaFree(a));
    check(cudaFree(b));
    check(cudaFree(c));
    check(cublasLtDestroy(handle));
} catch (const std::exception& e) {
    std::fprintf(stderr, "failed: %s\n", e.what());
    return 1;
}
