#pragma once
#include "tpmshx/property_sampling_c_api.h"
#include "tpmshx/simple_2d_c_api.h"
#include "tpmshx/model_h_c_api.h"
#include "tpmshx/enthalpy_driver_c_api.h"
#include "tpmshx/closure_evidence_c_api.h"
#include "tpmshx/temperature_evidence_c_api.h"
#include "tpmshx/physical_ledger_c_api.h"
#include <memory>

namespace tpmshx::stages {
struct PlaneBuffers;
struct PlaneSide {
    uint32_t fluid,direction,uniform_inlet;
    double inlet_temperature,inlet_pressure,inlet_velocity,initial_viscosity;
    double seed_permeability,seed_forchheimer,inlet_lo,inlet_hi,outlet_lo,outlet_hi;
    double side_area_density,side_hydraulic_diameter,reference_area_density,reference_hydraulic_diameter;
};

struct PlaneConfig {
    uint32_t topology,thermal_mode,asymmetric,have_solid_seed,pressure_shooting,red_black,spatial_geometry;
    PlaneSide sides[2];
    double reference_cell_length,reference_porosity,split_a,sco2_nu_multiplier,solid_seed;
    size_t simple_iterations,simple_sweeps,outer_iterations,thermal_iterations,thermal_chunk;
    double alpha_velocity,alpha_pressure,alpha_density,gas_constant,cf_anisotropy;
    uint32_t massflux_inlet,close_outlet_on_exit;
    tpmshx_simple_f2_v1 f2;
    double outer_temperature_tolerance,outer_density_tolerance,outer_relaxation;
    double thermal_q_tolerance,enthalpy_update_tolerance;
    const char* envelope_mode;
    const char* table_directory;
};

struct PlaneCallbacks {
    int (TPMSHX_THERMAL_CALL *cancel)(void*);
    void (TPMSHX_THERMAL_CALL *progress)(void*,size_t,size_t);
    void (TPMSHX_THERMAL_CALL *residual)(void*,size_t,size_t,double);
    void* context;
};

struct PlanePressure {
    uint32_t available,passed;
    double specified_Pa,realized_Pa,outlet_Pa,outlet_gauge_Pa,minimum_Pa;
    double relative_error,relative_tolerance;
    const char* definition;
};

struct PlanePressureStep {
    const char* stage;
    double anchor_Pa;
    uint32_t have_estimate,have_relative_error,have_target,have_step;
    double estimate_Pa2,relative_error,target_Pa2,step_fraction;
    const char* method;
};

struct PlaneFlow {
    tpmshx_model_h_array_v1 dx,dy,u,v,pressure,pressure_correction,d_u,d_v,density,inlet_velocity;
    tpmshx_model_h_array_v1 viscosity,effective_viscosity,temperature,epsilon,uc,vc,absolute_pressure,mass_x,mass_y;
    double reference_pressure,taper_flux_scale;
    tpmshx_simple_2d_result_v1 result;
    /* Histories: legacy, local mass, global mass, momentum (rows of 8 doubles
       iteration,max,num_u,num_v,den_u,den_v,res_u,res_v). */
    tpmshx_model_h_array_v1 history[4];
    PlanePressure inlet_pressure;
    const PlanePressureStep* pressure_iterations;
    size_t pressure_iteration_count;
    uint32_t envelope_valid;
    const char* const* envelope_reasons;
    size_t envelope_reason_count;
};

struct PlaneThermal {
    size_t nx,ny;
    uint32_t mode,stop;
    size_t iterations;
    double residual,q_b;
    tpmshx_model_h_array_v1 dx,dy,temperature[3],hv[2],conductivity[2],pressure[2],rho_cp[2];
    tpmshx_model_h_array_v1 mass_x[2],mass_y[2],inlet_capacity[2],solid_conductivity,enthalpy[2];
    tpmshx_model_h_array_v1 uc[2],vc[2],epsilon,inlet_profile[2],outlet_profile[2];
    /* Only the matching mode is meaningful. model_h views borrow the outer
       owner; its nested owner is NULL and must not be separately released. */
    tpmshx_model_h_result_v1 model_h;
    tpmshx_enthalpy_result_v1 true_h;
};

struct PlaneOuterStep {
    size_t iteration,thermal_iterations;
    uint32_t thermal_converged,outer_converged;
    double relative_density_change[2],temperature_change[3];
};

struct PlaneEnergyState {
    uint32_t available;
    tpmshx_energy_result_v1 energy;
    tpmshx_model_h_array_v1 actual_conductivity[2];
    /* Outward signed W/m, x-,x+,y-,y+,z-,z+; singleton-z boundary planes. */
    tpmshx_model_h_array_v1 boundary_power[2][6];
};

struct PlaneEnergyControl {
    size_t max_iterations,sweeps;
    double omega,update_tolerance;
    tpmshx_energy_options_v2 energy;
};

struct PlaneEnergy {
    PlaneEnergyState main,fine;
    const tpmshx_energy_result_v1* outer;
    size_t outer_count;
};

struct PlaneEnergySettings {
    tpmshx_energy_effective_settings_v1 resolved,last;
    const tpmshx_energy_effective_settings_v1* outer;
    size_t outer_count;
};

struct PlaneTemperatures {
    tpmshx_model_enthalpy_evidence_v1 main,fine;
};

struct PlaneFlowMethod {
    const char* algorithm;
    size_t iterations,proposal_steps,accepted_proposals;
};

struct PlaneRaw {
    uint32_t cancelled,converged,outer_converged,post_after_last_thermal;
    uint32_t simple_ok,thermal_ok,envelope_ok,pair_balance_ok,model_balance_ok;
    size_t iterations;
    PlaneFlow flow[2];
    PlaneThermal main,fine;
    uint32_t have_fine,fine_accepted,fine_extrapolated,fine_warning;
    double fine_duty[2],extrapolated_duty[2];
    tpmshx_model_h_array_v1 density[2],viscosity[2],rho_cp[2];
    const PlaneOuterStep* outer_history;
    size_t outer_history_count;
    double pressure_drop[2],outlet_temperature[2],inlet_mass[2],duty[2];
    double q_total,q_solid,energy_imbalance;
    tpmshx_nu_observation_v1 nu_observations[2];
    const tpmshx_range_observation_v1* range_observations;
    size_t range_observation_count;
    PlaneEnergy energy;
    PlaneEnergySettings settings;
    tpmshx_energy_update_scale_v1 update_scale;
    PlaneTemperatures temperature;
    tpmshx_full_2d_physical_heat_ledger_v1 ledgers;
    tpmshx_range_observations_view_v1 last_ranges;
    tpmshx_property_sampling_v1 sampling;
    tpmshx_model_h_iteration_records_v1 model_h;
    PlaneFlowMethod methods[2];
    std::unique_ptr<PlaneBuffers> buffers;
    PlaneRaw() = default;
    ~PlaneRaw();
};
}  // namespace tpmshx::stages
