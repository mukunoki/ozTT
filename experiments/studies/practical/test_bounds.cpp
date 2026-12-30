// SPDX-License-Identifier: Apache-2.0
#include "bounds.hpp"
#include <cassert>
#include <cmath>
#include <limits>
#include <stdexcept>

int main() {
    using practical::Matrix;
    const Matrix a{1,1,0,0}, b{1,0,-1,0}, zero(4);
    practical::Bounds bounds(2,a,b);
    auto e=bounds.evaluate(zero,zero,zero);
    assert(e.worst==0 && !e.violations && e.zeros==3);
    // A nonzero scale with complete cancellation. The two reference
    // words must be normalized before subtracting them from the result.
    Matrix hi{-0x1p53,0,0,0}, lo{0x1p53,0,0,0}, out{0x1p-53,0,0,0};
    e=bounds.evaluate(out,hi,lo);
    assert(!e.violations && e.worst>0.249 && e.worst<=0.25);
    out[0]=1e-12;
    e=bounds.evaluate(out,hi,lo);
    assert(e.violations==1 && e.index==0 && e.worst>1.);
    out[1]=1;
    e=bounds.evaluate(out,hi,lo);
    assert(e.violations==2 && std::isinf(e.worst) && std::isinf(e.quad));
    out[1]=std::numeric_limits<double>::quiet_NaN();
    try { bounds.evaluate(out,hi,lo); return 1; }
    catch (const std::runtime_error&) {}
    try { bounds.evaluate(out,{},lo); return 1; }
    catch (const std::invalid_argument&) {}
}
