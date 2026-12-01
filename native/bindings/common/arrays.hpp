#pragma once

#include <algorithm>
#include "ndarray.hpp"
#include "tpmshx/result_arithmetic.hpp"

namespace tpmshx::bindings {
struct View {
    std::vector<std::size_t> shape;
    const double* data;
    explicit View(const Input& input): shape(dimensions(input)), data(input.data()) {}
    result::RawArray raw() const { return {data, shape.size(), shape.data()}; }
    operator result::Array() const { return result::Array(raw()); }
};

inline void fill(const result::arithmetic::Tensor& tensor, const Output& target, bool flat) {
    if (target.size() != tensor.values.size() || (!flat && dimensions(target) != tensor.shape))
        throw std::invalid_argument("result output shape differs from the computed shape");
    std::copy(tensor.values.begin(), tensor.values.end(), target.data());
}
}  // namespace tpmshx::bindings
