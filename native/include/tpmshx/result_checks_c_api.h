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
    uint32_t strict[4], source_pass;
    double source_residual, source_normalization, epsilon_ltne;
} tpmshx_result_strict_values_v1;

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
typedef struct {
    const char* reasons[3];
    size_t reason_count;
    uint32_t re_low[2], re_high[2], pressure_degraded[2];
} tpmshx_result_condition_values_v1;

#ifdef __cplusplus
extern "C" {
#endif

/* Names have qualification order and image lifetime. An out-of-range index returns NULL. */
TPMSHX_RESULT_API const char* TPMSHX_RESULT_CALL tpmshx_result_saved_gate_name_v1(size_t index);

/* All numerical outputs are exact extents. Input arrays borrow storage.
 * Double arguments use the Python float rules of result_c_api.h.
 * The common diagnostic and error buffers follow result_c_api.h.
 */
TPMSHX_RESULT_API int TPMSHX_RESULT_CALL tpmshx_result_collect_range_v1(
    tpmshx_result_array_v2 values, double lower, double upper,
    tpmshx_result_range_sample_v1* output, tpmshx_result_diagnostics_v1*, char*, size_t);
TPMSHX_RESULT_API int TPMSHX_RESULT_CALL tpmshx_result_scalar_samples_v1(
    tpmshx_result_array_v2 values, double lower, double upper,
    tpmshx_result_scalar_sample_indices_v1* output, tpmshx_result_diagnostics_v1*, char*, size_t);
TPMSHX_RESULT_API int TPMSHX_RESULT_CALL tpmshx_result_parameter_bounds_v1(
    double lower, double upper, double* output, size_t output_count,
    tpmshx_result_diagnostics_v1*, char*, size_t);
TPMSHX_RESULT_API int TPMSHX_RESULT_CALL tpmshx_result_source_bounds_v1(
    double lower, double upper, tpmshx_result_source_bounds_values_v1* output,
    tpmshx_result_diagnostics_v1*, char*, size_t);
TPMSHX_RESULT_API int TPMSHX_RESULT_CALL tpmshx_result_range_values_v1(
    double lower, double upper, double minimum, double maximum, uint32_t hard_bounds,
    tpmshx_result_range_decision_v1* output, tpmshx_result_diagnostics_v1*, char*, size_t);
TPMSHX_RESULT_API int TPMSHX_RESULT_CALL tpmshx_result_array_checks_v1(
    tpmshx_result_array_v2 values, tpmshx_result_array_check_values_v1* output,
    tpmshx_result_diagnostics_v1*, char*, size_t);
TPMSHX_RESULT_API int TPMSHX_RESULT_CALL tpmshx_result_strict_certificate_v1(
    uint32_t active_b, const double* ratios, size_t ratios_count, double source_a, double source_b,
    tpmshx_result_strict_values_v1* output, tpmshx_result_diagnostics_v1*, char*, size_t);
/* Ratios have A global, A cell maximum, B global and B cell maximum order.
 * Set present to 0 for an absent ratio. Ledger completeness is -1 for no ledger, or 0/1.
 * All labels and reason codes have image lifetime. */
TPMSHX_RESULT_API int TPMSHX_RESULT_CALL tpmshx_result_phase2a_v1(
    uint32_t active_b, const tpmshx_result_recorded_ratio_v1 ratios[4], double source_a, double source_b,
    tpmshx_result_array_v2 coupling_b, int32_t ledger_complete, tpmshx_result_phase2a_values_v1* output,
    tpmshx_result_diagnostics_v1*, char*, size_t);
/* The target uses K for an outlet or W for a duty. Limits and ranges use hot, cold order. */
TPMSHX_RESULT_API int TPMSHX_RESULT_CALL tpmshx_result_final_condition_v1(
    const tpmshx_result_condition_v1* input, tpmshx_result_condition_values_v1* output,
    tpmshx_result_diagnostics_v1*, char*, size_t);
TPMSHX_RESULT_API int TPMSHX_RESULT_CALL tpmshx_result_energy_ratio_v1(
    double ratio, double tolerance, uint32_t* output,
    tpmshx_result_diagnostics_v1*, char*, size_t);
TPMSHX_RESULT_API int TPMSHX_RESULT_CALL tpmshx_result_pressure_square_v1(
    double inlet, double* output, tpmshx_result_diagnostics_v1*, char*, size_t);
TPMSHX_RESULT_API int TPMSHX_RESULT_CALL tpmshx_result_outlet_pressure_squared_v1(
    double square, double gas_constant, double temperature, double drag, double length,
    double* output, tpmshx_result_diagnostics_v1*, char*, size_t);
TPMSHX_RESULT_API int TPMSHX_RESULT_CALL tpmshx_result_sound_speed_v1(
    double gamma, double gas_constant, double temperature,
    double* output, tpmshx_result_diagnostics_v1*, char*, size_t);
TPMSHX_RESULT_API int TPMSHX_RESULT_CALL tpmshx_result_mach_from_sound_v1(
    double speed, double sound, double* output, tpmshx_result_diagnostics_v1*, char*, size_t);
TPMSHX_RESULT_API int TPMSHX_RESULT_CALL tpmshx_result_field_temperature_floor_v1(
    tpmshx_result_array_v2 temperature, double* output, size_t output_count,
    tpmshx_result_diagnostics_v1*, char*, size_t);
TPMSHX_RESULT_API int TPMSHX_RESULT_CALL tpmshx_result_field_sound_speed_v1(
    tpmshx_result_array_v2 temperature, double gamma, double gas_constant,
    double* output, size_t output_count, tpmshx_result_diagnostics_v1*, char*, size_t);
TPMSHX_RESULT_API int TPMSHX_RESULT_CALL tpmshx_result_field_mach_max_v1(
    tpmshx_result_array_v2 speed, tpmshx_result_array_v2 sound,
    double* output, tpmshx_result_diagnostics_v1*, char*, size_t);
TPMSHX_RESULT_API int TPMSHX_RESULT_CALL tpmshx_result_pressure_flags_v1(
    double pressure, double floor, double allowance, uint32_t* output,
    tpmshx_result_diagnostics_v1*, char*, size_t);
TPMSHX_RESULT_API int TPMSHX_RESULT_CALL tpmshx_result_mach_limit_flags_v1(
    double mach, double limit, uint32_t* output,
    tpmshx_result_diagnostics_v1*, char*, size_t);
TPMSHX_RESULT_API int TPMSHX_RESULT_CALL tpmshx_result_mach_limit_array_flags_v1(
    double mach, tpmshx_result_array_v2 limit, uint32_t* output,
    tpmshx_result_diagnostics_v1*, char*, size_t);
TPMSHX_RESULT_API int TPMSHX_RESULT_CALL tpmshx_result_box_solid_mass_v1(
    double bulk_mass, double epsilon, double* output,
    tpmshx_result_diagnostics_v1*, char*, size_t);
TPMSHX_RESULT_API int TPMSHX_RESULT_CALL tpmshx_result_box_density_length_v1(
    double density, double length, double* output,
    tpmshx_result_diagnostics_v1*, char*, size_t);
TPMSHX_RESULT_API int TPMSHX_RESULT_CALL tpmshx_result_box_bulk_mass_v1(
    double density_length, double height, double depth, double* output,
    tpmshx_result_diagnostics_v1*, char*, size_t);
TPMSHX_RESULT_API int TPMSHX_RESULT_CALL tpmshx_result_box_density_length_array_v1(
    tpmshx_result_array_v2 density, tpmshx_result_array_v2 length, const tpmshx_result_array_v2* output,
    tpmshx_result_diagnostics_v1*, char*, size_t);
TPMSHX_RESULT_API int TPMSHX_RESULT_CALL tpmshx_result_box_bulk_mass_array_v1(
    tpmshx_result_array_v2 density_length, tpmshx_result_array_v2 height, tpmshx_result_array_v2 depth,
    const tpmshx_result_array_v2* output, tpmshx_result_diagnostics_v1*, char*, size_t);
TPMSHX_RESULT_API int TPMSHX_RESULT_CALL tpmshx_result_box_solid_mass_array_v1(
    tpmshx_result_array_v2 bulk_mass, tpmshx_result_array_v2 epsilon, const tpmshx_result_array_v2* output,
    tpmshx_result_diagnostics_v1*, char*, size_t);

#ifdef __cplusplus
}
#endif
#endif
