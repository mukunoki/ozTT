// SPDX-License-Identifier: Apache-2.0
// Resident FP64 -> FP64, including completion of the entire batch. Validate with
// exactly the Dot2 and Frobenius error computation used by the two TT drivers.
#ifdef PAPER_BOUNDS
#include "../practical/gpu_inputs.hpp"
#else
#include "inputs.hpp"
#endif
#include <chrono>
#include <stdexcept>
#ifdef USE_CUBLAS
#include <cublas_v2.h>
#include <cuda_runtime_api.h>
static void check(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}
static void check(cublasStatus_t code) {
    if (code != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuBLAS status " + std::to_string(code));
}

// The policy is observable. cuBLAS may still fall back on individual calls,
// so this is not evidence of which implementation ran.
static const char* configure(cublasHandle_t handle) {
    cublasMath_t expected = CUBLAS_DEFAULT_MATH;
    const char* policy = "native";
#ifdef PAPER_REQUEST_ADP
    expected = CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH;
    policy = "adp-requested";
#endif
    check(cublasSetMathMode(handle,expected));
    cublasMath_t actual{};
    check(cublasGetMathMode(handle,&actual));
    if (actual != expected) throw std::runtime_error("unexpected cuBLAS math mode");
#ifdef PAPER_REQUEST_ADP
    check(cublasSetEmulationStrategy(handle,CUBLAS_EMULATION_STRATEGY_EAGER));
    check(cublasSetFixedPointEmulationMantissaControl(handle,CUDA_EMULATION_MANTISSA_CONTROL_DYNAMIC));
    check(cublasSetFixedPointEmulationMantissaBitOffset(handle,0));
    cublasEmulationStrategy_t strategy{};
    cudaEmulationMantissaControl_t control{};
    int offset = -1, maxbits = 0;
    check(cublasGetEmulationStrategy(handle,&strategy));
    check(cublasGetFixedPointEmulationMantissaControl(handle,&control));
    check(cublasGetFixedPointEmulationMantissaBitOffset(handle,&offset));
    check(cublasGetFixedPointEmulationMaxMantissaBitCount(handle,&maxbits));
    if (strategy != CUBLAS_EMULATION_STRATEGY_EAGER ||
        control != CUDA_EMULATION_MANTISSA_CONTROL_DYNAMIC || offset != 0)
        throw std::runtime_error("unexpected cuBLAS fixed-point controls");
    std::printf("EMULATION,strategy=eager,control=dynamic,offset=%d,maxbits=%d\n",offset,maxbits);
#endif
    return policy;
}
#else
#include <cblas.h>
#endif

using Clock = std::chrono::steady_clock;
int main(int argc, char** argv) try {
    if (argc!=2) throw std::invalid_argument("usage: blas N");
    const auto n = oz_env::arg_u32(argc,argv,1,0);
    if (!n || n>16384 || n%2) throw std::invalid_argument("bad size");
#ifdef USE_CUBLAS
    if (std::getenv("PAPER_CHECK_INPUTS")) {
        std::vector<double> A, B;
#ifdef PAPER_BOUNDS
        practical_operands(A,B,n);
#else
        paper_operands(A,B,n,n,n);
#endif
        return 0;
    }
#endif
    std::vector<double> A, B, C(size_t(n)*n), hi, lo;
#ifdef USE_CUBLAS
    cudaDeviceProp prop{};
    int driver=0, runtime=0;
    check(cudaGetDeviceProperties(&prop,0));
    check(cudaDriverGetVersion(&driver));
    check(cudaRuntimeGetVersion(&runtime));
    check(cudaSetDevice(0));
    cublasHandle_t handle;
    check(cublasCreate(&handle));
    const char* policy=configure(handle);
    int version=0;
    check(cublasGetVersion(handle,&version));
    std::printf("DEVICE,name=%s,cc=%d.%d,driver=%d,runtime=%d,cublas=%d,policy=%s,uuid=",
                prop.name,prop.major,prop.minor,driver,runtime,version,policy);
    for (const auto byte : prop.uuid.bytes) std::printf("%02x",static_cast<unsigned char>(byte));
    std::puts("");
    const char* backend = "cuBLAS";
#else
    std::printf("DEVICE,version=%s,threads=%d\n",openblas_get_config(),openblas_get_num_threads());
    const char* backend = "OpenBLAS";
#endif
#ifdef PAPER_BOUNDS
    practical_operands(A,B,n);
#else
    paper_operands(A,B,n,n,n);
#endif
#ifdef USE_CUBLAS
    double *a, *b, *c;
    const size_t bytes=sizeof(double)*C.size();
    check(cudaMalloc((void**)&a,bytes));
    check(cudaMalloc((void**)&b,bytes));
    check(cudaMalloc((void**)&c,bytes));
    check(cudaMemcpy(a,A.data(),bytes,cudaMemcpyHostToDevice));
    check(cudaMemcpy(b,B.data(),bytes,cudaMemcpyHostToDevice));
    const double one=1.,zero=0.;
    auto multiply=[&]() {
        // FP64 row-major C=AB via column-major C^T=B^T A^T.
        check(cublasDgemm(handle,CUBLAS_OP_N,CUBLAS_OP_N,n,n,n,&one,b,n,a,n,&zero,c,n));
    };
    auto finish=[]() { check(cudaDeviceSynchronize()); };
#else
    auto multiply=[&]() {
        cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,n,n,n,1.,A.data(),n,B.data(),n,0.,C.data(),n);
    };
    auto finish=[]() {};
#endif
    const auto t0=Clock::now();
    double warm;
    do {
        multiply();
        finish();
        warm=std::chrono::duration<double>(Clock::now()-t0).count();
    } while (warm < 10.);
    constexpr int repeats=3;
    const auto start=Clock::now();
    for (int i=0; i<repeats; ++i) multiply();
    finish();
    const double ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count()/repeats;
#ifdef USE_CUBLAS
    check(cudaMemcpy(C.data(),c,bytes,cudaMemcpyDeviceToHost));
    check(cudaFree(a)); check(cudaFree(b)); check(cudaFree(c));
    check(cublasDestroy(handle));
#endif
    oz_eval::reference_gemm(A,B,n,n,n,hi,lo);
#ifdef PAPER_BOUNDS
    practical::Bounds(n,A,B).report(backend,C,hi,lo);
#endif
    const auto acc=oz_eval::accuracy(C,hi,lo);
    if (!std::isfinite(acc.rel_fro) || !(ms>0.)) throw std::runtime_error("invalid result");
    std::printf("BASELINE,backend=%s,n=%u,warm_s=%.6f,iters=%d,ms=%.6f,chash=%016llx,rel_fro=%.17g,bits=%.2f\n",
                backend,n,warm,repeats,ms,(unsigned long long)acc.chash,acc.rel_fro,acc.ebits);
} catch (const std::exception& e) {
    std::fprintf(stderr,"failed: %s\n",e.what());
    return 1;
}
