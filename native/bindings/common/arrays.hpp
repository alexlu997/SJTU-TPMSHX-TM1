#pragma once

#include <nanobind/ndarray.h>
#include <algorithm>
#include "tpmshx/result_arithmetic.hpp"

namespace tpmshx::bindings {
namespace nb = nanobind;
using Input = nb::ndarray<nb::numpy, const double, nb::c_contig, nb::device::cpu>;
using Output = nb::ndarray<nb::numpy, double, nb::c_contig, nb::device::cpu>;
using Labels = nb::ndarray<nb::numpy, const std::int32_t, nb::c_contig, nb::device::cpu>;

// DLPack stores signed dimensions. The numerical views borrow size_t dimensions.
template<class T> std::vector<std::size_t> dimensions(const T& array) {
    std::vector<std::size_t> shape;
    shape.reserve(array.ndim());
    for (std::size_t i = 0; i < array.ndim(); ++i) shape.push_back(array.shape(i));
    return shape;
}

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
