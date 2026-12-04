#pragma once

#include "tpmshx/result_types.hpp"

struct tpmshx_result_norm_values_v1 {
    double signed_sum, l1, cell_max;
    std::size_t cell_count;
};

struct tpmshx_result_mass_values_v1 {
    tpmshx_result_norm_values_v1 residual;
    double inflow, outflow, scale, relative_net, relative_l1;
    double boundary_out[6], telescoping_error;
    std::uint32_t has_scale, reserved;
};

struct tpmshx_result_plane_values_v1 {
    double values[6], total;
};

struct tpmshx_result_energy_phase_v1 {
    tpmshx_result_norm_values_v1 residual;
    double source_integral, advective_out_sum, diffusive_out_sum;
};

struct tpmshx_result_energy_values_v1 {
    double boundary_out, source_integral, prescribed_b_power;
    double net_external_in, residual_sum, telescoping_error;
    double scale, relative_external_imbalance;
    double l1_relative[3], cell_max_relative[3];
};

struct tpmshx_result_zone_temperatures_v1 {
    std::size_t cells;
    double mean[3], deviation[3], minimum[2], maximum[2];
};
