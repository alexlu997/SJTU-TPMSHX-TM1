#pragma once

#include "tpmshx/result_types.hpp"

struct tpmshx_result_range_sample_v1 {
    double minimum, maximum;
    std::size_t minimum_index, maximum_index, low, high, size, nonfinite;
    std::uint32_t have_finite;
};
struct tpmshx_result_scalar_sample_indices_v1 {
    std::size_t indices[8], count;
};
struct tpmshx_result_source_bounds_values_v1 {
    double lower, upper, allowance_fraction;
    std::uint32_t positive;
};
enum tpmshx_result_range_case_v1 {
    TPMSHX_RESULT_WITHIN_ORIGINAL = 1, TPMSHX_RESULT_DOMAIN_RULE_REQUIRED = 2,
    TPMSHX_RESULT_WITHIN_MARGIN = 3, TPMSHX_RESULT_OUTSIDE_LIMIT = 4
};
struct tpmshx_result_range_decision_v1 {
    double relative_extrapolation;
    std::uint32_t numerical_case, relative_present;
};
struct tpmshx_result_array_check_values_v1 {
    std::uint32_t all_finite, all_zero;
};

struct tpmshx_result_recorded_ratio_v1 {
    std::uint32_t present;
    double value;
};
struct tpmshx_result_check_v1 {
    const char* label;
    std::uint32_t passed;
};
struct tpmshx_result_phase2a_values_v1 {
    tpmshx_result_check_v1 gates[6];
    std::size_t gate_count;
    double source_residual, source_normalization, epsilon_ltne;
    std::uint32_t coupling_checked;  /* The disabled-side gate used the coupling samples. */
};

enum tpmshx_result_target_kind_v1 {
    TPMSHX_RESULT_OUTLET_TARGET_K = 1, TPMSHX_RESULT_DUTY_TARGET_W = 2
};
struct tpmshx_result_condition_v1 {
    double T_out_hot_K, T_out_cold_K, Q_hot_W, Q_cold_W;
    double dP_hot_frac, dP_cold_frac, Re_hot, Re_cold;
    std::uint32_t converged, target_kind;
    double target, pressure_limit_frac[2], re_bounds[2][2], degeneration_frac;
};
/* pressure_exceeded identifies each side of a quick.pressure_final rejection.
 * nonfinite identifies each metric of a quick.nonfinite_final rejection in input order. */
struct tpmshx_result_condition_values_v2 {
    const char* reasons[3];
    std::size_t reason_count;
    std::uint32_t re_low[2], re_high[2], pressure_degraded[2], pressure_exceeded[2], nonfinite[8];
};
