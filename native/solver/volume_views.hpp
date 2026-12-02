#pragma once

#include "tpmshx/property_sampling_c_api.h"
#include "tpmshx/simple_3d_c_api.h"
#include "tpmshx/model_h_c_api.h"
#include "tpmshx/enthalpy_driver_c_api.h"
#include "tpmshx/closure_evidence_c_api.h"
#include "tpmshx/temperature_evidence_c_api.h"
#include "tpmshx/physical_ledger_c_api.h"
#include <memory>

namespace tpmshx::stages {
struct VolumeBuffers;

using VolumeArray = tpmshx_model_h_array_v1;

struct VolumeSide {
    uint32_t fluid, direction, solver_axes[3];
    double inlet_temperature, inlet_pressure, inlet_velocity;
    double inlet_rectangle[4], outlet_rectangle[4];
    VolumeArray inlet_opening, outlet_opening;
    double permeability_scale, forchheimer_scale, dispersion, sco2_nusselt_multiplier;
    double heat_transfer_geometry[4];
};

struct VolumeInput {
    size_t shape[3];
    VolumeArray widths[3], epsilon, epsilon_a, epsilon_b, permeability, forchheimer;
    VolumeArray solid_conductivity, cell_length, area_density, hydraulic_diameter;
    double reference_cell_length, reference_hydraulic_diameter;
    uint32_t topology, spatial, asymmetric, solve_b;
    VolumeSide sides[2];
    VolumeArray sources[3];
};

struct VolumeControl {
    size_t max_outer, initial_simple_iterations, warm_simple_iterations, thermal_iterations;
    double outer_temperature_tolerance, thermal_relaxation;
    uint32_t pressure_shooting, variable_rho_cp, conservative, strict_mass_balance, force_cell_centered;
    uint32_t refined_port_energy, red_black_energy, sco2_local_pressure_a, coarse_bootstrap;
    size_t coarse_iterations;
    uint32_t roughness_mode, envelope_mode, has_initial_solid_temperature;
    double roughness_height, initial_solid_temperature;
    tpmshx_simple_3d_config_v1 simple;
    size_t enthalpy_iterations, enthalpy_sweeps;
    double enthalpy_omega, enthalpy_update_tolerance;
    const char* table_directory;
};

struct VolumeCallbacks {
    int (TPMSHX_THERMAL_CALL *cancel)(void*);
    void (TPMSHX_THERMAL_CALL *progress)(void*, double);
    void (TPMSHX_THERMAL_CALL *outer_iteration)(void*, size_t, size_t);
    void* context;
};

struct VolumePressureState {
    uint32_t available, passed;
    double specified, realized, outlet, outlet_gauge, minimum, relative_error, relative_tolerance;
    const char* definition;
};

struct VolumePressureIteration {
    const char* stage;
    double anchor, estimate, relative_error, target, step_fraction;
    uint32_t has_estimate, has_relative_error, has_target, has_step_fraction;
    const char* method;
};

struct VolumeBootstrap {
    uint32_t available, applied, converged;
    size_t iterations, shape[3];
    double residual;
    const char* reason;
};

struct VolumeFlow {
    VolumeArray widths[3], epsilon, permeability, forchheimer, temperature;
    VolumeArray viscosity, effective_viscosity, density, u, v, w, pressure, pressure_correction, d_u, d_v, d_w;
    VolumeArray inlet_velocity, inlet_opening, outlet_opening, outlet_u_fraction, outlet_w_fraction, fixed_inlet_massflux;
    VolumeArray pressure_real, density_real, speed_real, velocity_real[3], face_velocity_real[3];
    double pressure_reference;
    tpmshx_simple_3d_result_v1 last;
    VolumeArray legacy, local_mass, global_mass, momentum;
    const VolumePressureIteration* pressure_iterations;
    size_t pressure_iteration_count;
    VolumePressureState inlet_pressure;
    VolumeBootstrap bootstrap;
};

struct VolumeProjection {
    uint32_t available, skipped, used_bordered_lu;
    size_t cg_iterations;
    double rhs_mean, residual_relative;
    VolumeArray residual_cells;
    uint32_t residual_available;
    double residual_sum, residual_max, exchange, global_ratio, cell_ratio;
};

struct VolumeOuter {
    size_t outer_index, thermal_iterations;
    double thermal_residual, temperature_change[3];
    VolumePressureState inlet_pressure[2];
    double pressure_reference[2], pressure_range[2][2];
    uint32_t thermal_converged, coupling_converged;
    const size_t* rejected_startup_iterations;
    size_t rejected_startup_count, startup_total_iterations;
    const char* const* rejected_startup_reasons;
    uint32_t has_model_h, has_true_h;
    tpmshx_model_h_result_v1 model_h;
    tpmshx_enthalpy_result_v1 true_h;
};

struct VolumeBootstrapLevel {
    size_t depth, fine_shape[3], coarse_shape[3], iteration_cap, charged_iterations;
    uint32_t solve_started, applied, converged, child_selected;
    const char* stop;
};

struct VolumeBootstrapTrace {
    uint32_t available, selected;
    const char* policy;
    const char* decision;
    size_t fine_shape[3], coarse_iteration_cap, recursive_iteration_cap, auto_cell_threshold, min_coarse_axis;
    const VolumeBootstrapLevel* levels;
    size_t level_count, actual_levels, started_cap_sum, total_charged_iterations;
};

struct VolumeEnergySettings {
    tpmshx_energy_effective_settings_v1 resolved, last;
    const tpmshx_energy_effective_settings_v1* outer;
    size_t outer_count;
};

struct VolumeEnergyEvidence {
    uint32_t available;
    tpmshx_energy_result_v1 energy;
    VolumeArray actual_conductivity[2];
    VolumeArray boundary_power[2][6];
    const tpmshx_energy_result_v1* outer;
    size_t outer_count;
};

struct VolumeRaw {
    uint32_t stop, converged, simple_ok, thermal_ok, outer_ok, finite_fields, envelope_ok, post_after_last_thermal;
    uint32_t thermal_mode;
    size_t thermal_outer_index;
    VolumeFlow flow[2];
    VolumeArray temperature[3], thermal_pressure[2], hv[2], rho_cp[2], conductivity[2];
    VolumeArray mass[2][3], face_velocity[2][3], inlet_capacity[2], enthalpy[2];
    uint32_t has_model_h, has_true_h;
    tpmshx_model_h_result_v1 model_h;
    tpmshx_enthalpy_result_v1 true_h;
    VolumeProjection staggered[2];
    const VolumeOuter* outer;
    size_t outer_count;
    const char* const* simple_failures;
    size_t simple_failure_count;
    const char* const* warnings;
    size_t warning_count;
    const char* const* envelope_reasons;
    size_t envelope_reason_count;
    VolumeArray final_conductivity[2], final_rho_cp[2];
    double inlet_cp[2];
    tpmshx_nu_observation_v1 nu_observations[2];
    const tpmshx_range_observation_v1* range_observations;
    size_t range_observation_count;
    double pressure_drop[2], outlet_temperature[2], inlet_mass[2], duty[2], maximum_mach[2], minimum_pressure[2];
    double solid_exchange[2], interior_exchange[2], physical_mass_in[2], physical_mass_out[2], mass_imbalance[2];
    double energy_imbalance, interior_duty, interior_imbalance, enthalpy_imbalance;
    VolumeBootstrapTrace bootstrap_traces[2];
    VolumeEnergySettings energy_settings;
    VolumeEnergyEvidence energy_evidence;
    tpmshx_energy_update_scale_v1 update_scale;
    tpmshx_model_enthalpy_evidence_v1 temperature_ledger;
    tpmshx_physical_heat_ledger_v1 heat_ledger;
    tpmshx_range_observations_view_v1 last_ranges;
    tpmshx_property_sampling_v1 sampling;
    tpmshx_model_h_iteration_records_v1 model_h_iterations;
    const tpmshx_model_h_acceleration_v1* model_h_acceleration;
    size_t model_h_acceleration_count;
    std::unique_ptr<VolumeBuffers> buffers;
    VolumeRaw() = default;
    ~VolumeRaw();
};
}  // namespace tpmshx::stages
