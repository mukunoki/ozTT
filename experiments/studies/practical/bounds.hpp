// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <cstddef>
#include <vector>

namespace practical {
using Matrix = std::vector<double>;

struct Error {
    double gamma, worst, quad;
    size_t violations, zeros, index;
};

// All arrays are square, row-major. Keep a and b alive and immutable.
// The denominator is computed once, outside every timed interval.
class Bounds {
    const Matrix &a, &b;
    Matrix d;
    unsigned n;
public:
    Bounds(unsigned dim, const Matrix& a, const Matrix& b);
    Error evaluate(const Matrix& out, const Matrix& hi, const Matrix& lo) const;
    void report(const char* device, const Matrix& out, const Matrix& hi, const Matrix& lo) const;
};
}
