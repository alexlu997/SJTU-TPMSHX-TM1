#ifndef TPMSHX_RESULT_CHECKS_C_API_H
#define TPMSHX_RESULT_CHECKS_C_API_H

#include "tpmshx/result_c_api.h"

typedef struct {
    double minimum, maximum;
    size_t minimum_index, maximum_index, low, high, size, nonfinite;
    uint32_t have_finite;
} tpmshx_result_range_sample_v1;
typedef struct {
    size_t indices[8], count;
} tpmshx_result_scalar_sample_indices_v1;
typedef struct {
    double lower, upper, allowance_fraction;
    uint32_t positive;
} tpmshx_result_source_bounds_values_v1;
enum tpmshx_result_range_case_v1 {
    TPMSHX_RESULT_WITHIN_ORIGINAL = 1, TPMSHX_RESULT_DOMAIN_RULE_REQUIRED = 2,
    TPMSHX_RESULT_WITHIN_MARGIN = 3, TPMSHX_RESULT_OUTSIDE_LIMIT = 4
};
typedef struct {
    double relative_extrapolation;
    uint32_t numerical_case, relative_present;
} tpmshx_result_range_decision_v1;
typedef struct {
    uint32_t all_finite, all_zero;
} tpmshx_result_array_check_values_v1;

typedef struct {
    uint32_t present;
    double value;
} tpmshx_result_recorded_ratio_v1;
typedef struct {
    const char* label;
    uint32_t passed;
} tpmshx_result_check_v1;
typedef struct {
    tpmshx_result_check_v1 gates[6];
    size_t gate_count;
    double source_residual, source_normalization, epsilon_ltne;
    uint32_t coupling_checked;  /* The disabled-side gate used the coupling samples. */
} tpmshx_result_phase2a_values_v1;

enum tpmshx_result_target_kind_v1 {
    TPMSHX_RESULT_OUTLET_TARGET_K = 1, TPMSHX_RESULT_DUTY_TARGET_W = 2
};
typedef struct {
    double T_out_hot_K, T_out_cold_K, Q_hot_W, Q_cold_W;
    double dP_hot_frac, dP_cold_frac, Re_hot, Re_cold;
    uint32_t converged, target_kind;
    double target, pressure_limit_frac[2], re_bounds[2][2], degeneration_frac;
} tpmshx_result_condition_v1;
/* pressure_exceeded identifies each side of a quick.pressure_final rejection.
 * nonfinite identifies each metric of a quick.nonfinite_final rejection in input order. */
typedef struct {
    const char* reasons[3];
    size_t reason_count;
    uint32_t re_low[2], re_high[2], pressure_degraded[2], pressure_exceeded[2], nonfinite[8];
} tpmshx_result_condition_values_v2;

#endif
