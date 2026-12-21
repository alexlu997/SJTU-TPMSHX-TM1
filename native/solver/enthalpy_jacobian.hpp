#pragma once

#include "tpmshx/finite_volume.hpp"
#include "tpmshx/thread_pool.hpp"

#include <Eigen/SparseCore>

#include <array>

namespace tpmshx::enthalpy_detail {

struct EnthalpyJacobianSide {
    ArrayView<const double> hv;
    std::array<ArrayView<const double>, 3> mass;
    ArrayView<const double> h;
    ArrayView<const double> cp;
    ArrayView<const double> k;
    double hin = 0.;
};

void build_enthalpy_jacobian_pattern(
    const GridView& grid,
    const std::array<EnthalpyJacobianSide, 2>& sides,
    Eigen::SparseMatrix<double, Eigen::RowMajor>& jacobian,
    ThreadPool& pool);

void assemble_enthalpy_jacobian(
    const GridView& grid,
    const std::array<EnthalpyJacobianSide, 2>& sides,
    ArrayView<const double> k_ss,
    bool second_order,
    Eigen::SparseMatrix<double, Eigen::RowMajor>& jacobian,
    ThreadPool& pool);

}  // namespace tpmshx::enthalpy_detail
