#pragma once

#include "tpmshx/result_types.hpp"

#define TPMSHX_RESULT_STAGE_ABI_VERSION 1u

/* All input storage is borrowed for the call. A null pointer means absent
 * evidence. Truth values are -1 (unknown), 0 (false), and 1 (true).
 * Values -2 and -3 retain non-boolean truthy and False-equal declarations.
 * Value -5 retains a falsy declaration that does not compare equal to False.
 * A true-h completeness value of -4 means that the key was not recorded. */
struct tpmshx_stage_named_array_v1 { const char* name; tpmshx_result_array_v2 value; };
/* Non-boolean gates require their original numeric scalar or text for reports.
 * Supply at most one recorded value. Boolean and unknown gates need none. */
struct tpmshx_stage_gate_v1 {
    const char* name;
    int value;
    const double* recorded_number;
    const std::int64_t* recorded_integer;
    const char* recorded_text;
};
struct tpmshx_stage_grid_v1 { const tpmshx_result_array_v2* widths[3]; };
struct tpmshx_stage_field_declaration_v1 { const char* name; const char* unit; const char* state; };
struct tpmshx_stage_pressure_v1 {
    const tpmshx_result_array_v2* pressure;
    tpmshx_stage_grid_v1 grid;
    const tpmshx_result_array_v2 *inlet_fraction, *outlet_fraction, *outlet_geom_fraction;
    const double *reference, *inlet_absolute, *outlet_absolute;
    const char* unit;
};
struct tpmshx_stage_energy_phase_v1 {
    const char* name;
    int solved;
    const tpmshx_result_array_v2* residual;
    const tpmshx_stage_named_array_v1 *advective_out, *diffusive_out;
    std::size_t advective_count, diffusive_count;
    const tpmshx_result_array_v2* source_integral;
};
struct tpmshx_stage_energy_v1 {
    const char *definition, *power_units;
    int physical_dimension, physical_boundary_complete;
    const tpmshx_stage_energy_phase_v1* phases;
    std::size_t phase_count;
    const tpmshx_result_array_v2* prescribed_b_power;
};
struct tpmshx_stage_model_side_v1 {
    int physical_boundary_complete;
    const tpmshx_result_array_v2* staggered_power;
    std::size_t staggered_count;
    const tpmshx_stage_named_array_v1* boundary_power;
    std::size_t boundary_count;
};
struct tpmshx_stage_model_certificate_v1 {
    int passed, physical_boundary_complete;
    tpmshx_stage_model_side_v1 sides[2];
};
struct tpmshx_stage_true_h_v1 {
    const char *energy_algorithm, *boundary_power_units;
    const int* energy_algorithm_version;
    int physical_boundary_complete;
    const tpmshx_result_array_v2* enthalpy[2];
    const double* inlet_enthalpy[2];
    const tpmshx_result_array_v2* mass[2];
    std::size_t mass_count[2];
    const tpmshx_stage_named_array_v1* boundary_power[2];
    std::size_t boundary_count[2];
    int invalid_version_type;
};
struct tpmshx_stage_thermal_v1 {
    const tpmshx_result_array_v2* mass[2];
    std::size_t mass_count[2];
    const tpmshx_stage_energy_v1 *energy, *temperature;
    const tpmshx_stage_true_h_v1* true_h;
    const tpmshx_stage_model_certificate_v1* model_h;
    const int* report_direction[2];
};
struct tpmshx_stage_fine_v1 {
    tpmshx_stage_grid_v1 grid;
    const tpmshx_stage_named_array_v1* fields;
    std::size_t field_count;
    tpmshx_stage_thermal_v1 thermal;
    const tpmshx_result_array_v2 *rho_cp[2], *inlet_fraction[2], *outlet_fraction[2], *epsilon;
    int empty_record;
};
struct tpmshx_stage_true_h_certificate_v1 {
    int converged;
    const tpmshx_result_array_v2* clip_counts;
    const double *ratios[2], *tolerances[2];
};
struct tpmshx_stage_model_level_v1 { const char* level; tpmshx_stage_model_certificate_v1 value; };
struct tpmshx_stage_execution_side_v1 { const char *side, *fluid; int solved; };
struct tpmshx_stage_range_sample_v1 {
    int captured;
    const char *side, *quantity, *constraint, *stage, *layout, *unit, *reason;
    const char* const* source;
    std::size_t source_count;
    double bounds[2];
    const std::size_t* shape;
    std::size_t rank, size, low, high, nonfinite;
    const double *minimum, *maximum;
    const std::size_t *minimum_index, *maximum_index;
};
struct tpmshx_stage_required_range_v1 {
    const char *group, *side;
    const char* const* source;
    std::size_t source_count;
};
struct tpmshx_stage_applicability_v1 {
    const char* version;
    const tpmshx_stage_range_sample_v1 *inlet, *final_state;
    std::size_t inlet_count, final_count;
    const tpmshx_stage_required_range_v1* required;
    std::size_t required_count;
    int inlet_recorded;
    const char* const* scope_notes;
    std::size_t scope_note_count;
};
struct tpmshx_stage_quick_side_v1 {
    const double *inlet_temperature, *mass_flow, *cp, *rho, *velocity, *viscosity;
};
struct tpmshx_result_evidence_v1 {
    std::uint32_t abi_version;
    std::size_t struct_size;
    const char* result_id;
    int dimension;
    const int* metadata_dimension;
    const char *quantity_basis, *mass_unit, *mode, *thermal_mode, *temperature_transport;
    tpmshx_stage_grid_v1 grid;
    const tpmshx_stage_named_array_v1* fields;
    std::size_t field_count;
    const tpmshx_stage_field_declaration_v1* field_metadata;
    std::size_t field_metadata_count;
    const tpmshx_stage_pressure_v1* pressure[2];
    tpmshx_stage_thermal_v1 thermal;
    const tpmshx_stage_fine_v1* fine;
    const char *thermal_state, *execution;
    int converged;
    const int* outer_index;
    const tpmshx_stage_gate_v1* convergence_gates;
    std::size_t convergence_gate_count;
    const tpmshx_stage_true_h_certificate_v1* true_h_certificate;
    const tpmshx_stage_model_level_v1* model_certificates;
    std::size_t model_certificate_count;
    const double *strict_ratios[4], *source_power[2];
    int model_active_b, richardson_extrapolated;
    const char* execution_version;
    const tpmshx_stage_execution_side_v1* executed_sides;
    std::size_t executed_side_count;
    const tpmshx_stage_applicability_v1* applicability;
    int active_fluids[2];
    const int* direction[2];
    const double* inlet_temperature[2];
    const tpmshx_result_array_v2 *inlet_geom_fraction[2], *outlet_geom_fraction[2], *rho_cp[2];
    const tpmshx_result_array_v2 *parameter_epsilon, *design_epsilon;
    const double *split_a, *solid_density;
    const char *quick_model, *arrangement;
    tpmshx_stage_quick_side_v1 quick[2];
    const double* hydraulic_diameter;
    /* Absent original DTO containers preserve historical first-error reasons. */
    const char* const* absent_records;
    std::size_t absent_record_count;
    const char* model_certificate_error;
};
