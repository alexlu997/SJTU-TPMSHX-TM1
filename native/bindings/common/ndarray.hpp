#pragma once

#include <nanobind/ndarray.h>
#include <cstddef>
#include <cstdint>
#include <vector>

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
}  // namespace tpmshx::bindings
