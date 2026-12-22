#pragma once

#include "flow/simple_types.hpp"

struct tpmshx_simple_2d_result_v1 {
    std::uint32_t stop, converged, post_closure_measured, post_closure_certified;
    std::size_t iterations, pressure_clip_hits;
    double legacy_residual;
    tpmshx_simple_momentum_v1 momentum;
    tpmshx_simple_mass_v1 mass;
    std::uint32_t have_massflux_target;
    double massflux_target;
    std::uint32_t pressure_success;
    int pressure_superlu_info;
    double pressure_relative_residual, pressure_pin_maximum;
    char pressure_exit[64], pressure_detail[512];
};
