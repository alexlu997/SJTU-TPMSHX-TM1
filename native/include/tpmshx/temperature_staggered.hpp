#pragma once

#include "tpmshx/temperature_driver.hpp"
#include <array>
#include <memory>
#include <vector>

namespace tpmshx {

struct MacProjectionInfo {
    bool skipped = false, used_bordered_lu = false;
    std::size_t cg_iterations = 0;
    double rhs_mean = 0, residual_relative = 0;
};
struct MacProjectionResult {
    std::array<std::vector<double>,3> velocity;
    std::vector<double> potential;
    MacProjectionInfo info;
};

// Mean-zero Neumann fallback [[L,1],[1^T,0]] [phi,mu]=[D,0] using SuperLU.
std::vector<double> solve_mac_neumann_bordered(
    const GridView& grid, ArrayView<const double> divergence);

// Capacity-weighted staggered MAC velocity projection (used by true-h mass faces).
// Uses parallel StructuredPressureGmg PCG on a pinned SPD Laplacian (zero-mean
// shifted) with bordered SuperLU fallback for tiny grids.
class StaggeredTemperatureDriver {
public:
    StaggeredTemperatureDriver();
    ~StaggeredTemperatureDriver();
    StaggeredTemperatureDriver(const StaggeredTemperatureDriver&) = delete;
    StaggeredTemperatureDriver& operator=(const StaggeredTemperatureDriver&) = delete;

    MacProjectionResult project_capacity_faces(
        const GridView& grid, ArrayView<const double> epsilon,
        ArrayView<const double> rho_cp,
        const std::array<ArrayView<const double>,3>& velocity,
        std::size_t cpu_threads = 1);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace tpmshx
