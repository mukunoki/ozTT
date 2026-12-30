// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <vector>
#include "common/host_eval.hpp"
#ifndef HOST_CPU
#include "common/ozaki_scale.hpp"
#endif

namespace host_measure {
using Matrix = std::vector<double>;
using Clock = std::chrono::steady_clock;
constexpr unsigned n = 14080;
constexpr size_t length = size_t(n)*n;
inline double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double,std::milli>(b-a).count();
}
inline void inputs(const Matrix& a, const Matrix& b) {
    if (a.size()!=length || b.size()!=length) throw std::runtime_error("unexpected input");
    std::printf("INPUT,n=%u,ahash=%016llx,bhash=%016llx\n",n,
        (unsigned long long)oz_eval::fnv64(a),(unsigned long long)oz_eval::fnv64(b));
}
#ifndef HOST_CPU
namespace dist = tt::tt_metal::distributed;
// Replay one product in the same resident program after serial host input,
// using the same flag clearing, transfers and order as the five-input study.
template<class Device, class Buffers, class Output, class Select, class Issue, class Check>
void measure(Device& md, const Matrix& a, const Matrix& b, const Buffers& in,
             Output output, bool choose, Select select, Issue issue, Check check) {
    inputs(a,b);
    auto& cq=md->mesh_command_queue();
    auto grid=md->compute_with_storage_grid_size();
    auto flag_a=in.flgA, flag_b=in.flgB;
    // Keep all output matrices until timing is finished. Only the warm-up
    // result is discarded. Hashing and validation never interrupt the three calls.
    Matrix results[3];
    for(int j=-1; j<3; ++j) {
        const auto t0=Clock::now();
        if (choose && !select()) throw std::runtime_error("selected plan differs from built plan");
        const auto t1=Clock::now();
        std::vector<uint32_t> zero(size_t(grid.x)*grid.y*1024,0);
        dist::EnqueueWriteMeshBuffer(cq,flag_a,zero,false);
        dist::EnqueueWriteMeshBuffer(cq,flag_b,zero,false);
        dist::Finish(cq);
        upload_operand_f64(md,a,n,n,in.rAf64);
        upload_operand_f64(md,b,n,n,in.rBf64);
        const auto t2=Clock::now();
        issue();
        dist::Finish(cq);
        const auto t3=Clock::now();
        std::vector<uint32_t> raw(2*length);
        dist::EnqueueReadMeshBuffer(cq,raw,output,true);
        if (!check()) throw std::runtime_error("input out of range");
        auto c=untilize_f64(raw,n,n);
        const auto t4=Clock::now();
        if(j>=0) results[j]=std::move(c);
        const double selection=choose ? ms(t0,t1) : 0.0;
        std::printf("HOSTRUN,round=%d,select=%.6f,upload=%.6f,device=%.6f,download=%.6f,total=%.6f\n",
                    j,selection,ms(t0,t2)-selection,ms(t2,t3),ms(t3,t4),ms(t0,t4));
        std::fflush(stdout);
    }
    for(int j=0; j<3; ++j) {
        if (results[j]!=results[0]) throw std::runtime_error("replay mismatch");
        std::printf("OUTPUT,round=%d,chash=%016llx\n",j,(unsigned long long)oz_eval::fnv64(results[j]));
    }
}
#endif
}
