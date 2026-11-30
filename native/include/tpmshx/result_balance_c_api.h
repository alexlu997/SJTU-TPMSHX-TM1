#ifndef TPMSHX_RESULT_BALANCE_C_API_H
#define TPMSHX_RESULT_BALANCE_C_API_H

#include "result_c_api.h"

typedef struct {
    double signed_sum, l1, cell_max;
    size_t cell_count;
} tpmshx_result_norm_values_v1;

typedef struct {
    tpmshx_result_norm_values_v1 residual;
    double inflow, outflow, scale, relative_net, relative_l1;
    double boundary_out[6], telescoping_error;
    uint32_t has_scale, reserved;
} tpmshx_result_mass_values_v1;

typedef struct {
    double values[6], total;
} tpmshx_result_plane_values_v1;

typedef struct {
    tpmshx_result_norm_values_v1 residual;
    double source_integral, advective_out_sum, diffusive_out_sum;
} tpmshx_result_energy_phase_v1;

typedef struct {
    double boundary_out, source_integral, prescribed_b_power;
    double net_external_in, residual_sum, telescoping_error;
    double scale, relative_external_imbalance;
    double l1_relative[3], cell_max_relative[3];
} tpmshx_result_energy_values_v1;

typedef struct {
    size_t cells;
    double mean[3], deviation[3], minimum[2], maximum[2];
} tpmshx_result_zone_temperatures_v1;

#endif
