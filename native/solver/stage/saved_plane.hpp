#pragma once

#include "stage/plane_views.hpp"
#include "stage/stage_run_types.hpp"
#include "tpmshx/full_2d.hpp"
#include "tpmshx/run_state.hpp"
#include <stdexcept>

namespace tpmshx::stages {
struct PlaneExecution {
    tpmshx_stage_execution_v1 execution;
    PlaneEnergySettings settings;
    PlaneEnergy energy;
};

struct PlaneRequest {
    tpmshx_stage_size_option_v1 max_iter_simple,max_outer_ltne;
    tpmshx_stage_double_option_v1 outer_tol_K,simple_velocity_relaxation;
    tpmshx_stage_double_option_v1 mom_tol,mass_local_tol,mass_global_tol,solid_seed_K;
    uint32_t have_pressure_shooting,pressure_shooting;
    const char* convergence_mode;
    const char* envelope_mode;
    tpmshx_model_h_iteration_options_v1 model_h;
    /* NULL selects temperature_sou with a 1e-8 K temperature update tolerance. */
    const tpmshx_energy_options_v1* energy;
    tpmshx_stage_size_option_v1 energy_iterations,energy_sweeps;
    tpmshx_stage_double_option_v1 energy_omega,energy_update_tolerance;
    tpmshx_stage_double_option_v1 energy_coupled_tolerance,energy_equation_tolerance;
    uint32_t require_enthalpy_update_on_temperature;
};

struct PlaneControl {
    const char* result_id;
    const char* table_directory;
    size_t cpu_threads;
    PlaneCallbacks callbacks;
};

struct PlaneResultView {
    const PlaneRaw& raw;
    const tpmshx_result_evidence_v1& evidence;
    const PlaneConfig& resolved;
};

struct PlaneSummary {
    uint32_t model_h_available[2],nu_available[2],pressure_available;
    size_t model_h_cell_count[2];
    double model_h_area_m2[2],nu_floor[2],nu_floor_fraction[2];
    double pressure_min_Pa[2],pressure_max_Pa[2];
    double q_net,absolute_duty[2],application_hv[2];
    size_t pressure_clip_hits;
    uint32_t have_finite_duty,red_black[2];
};

struct PlaneFlowGrid {
    tpmshx_preparation_array_v1 cross,stream;
    uint32_t direction;
    double bounds[4];
};

struct PlaneDesignField {
    tpmshx_preparation_text_v1 name;
    tpmshx_preparation_array_v1 values;
};

struct PlaneExperiment {
    uint32_t topology,geometry_mode,domain_count;
    uint32_t fluids[2],configured_flow[2];
    double domain_m[3],cell_length_mm,wall_thickness_mm,delta_levelset,velocity_m_s[2];
};

struct SavedPlane {
    const tpmshx_preparation_case_2d_v1* prepared;
    tpmshx_preparation_array_v1 area_density_per_m,hydraulic_diameter_m,fluid_conductivity[2];
    uint32_t inlet_recorded;
    const uint32_t* range_captured;
    uint32_t have_side_geometry;
    double side_geometry[2][4];
    double lengths_m[2];
    PlaneFlowGrid flow_grid[2];
    /* Models in the prepared view are in role order: fluid A, fluid B, geometry, drag. */
    tpmshx_preparation_text_v1 resource_fluids[2],resource_topology;
    tpmshx_preparation_sco2_nu_v2 resource_nu[2];
    const PlaneDesignField* additional_fields;
    size_t additional_count;
    PlaneExperiment experiment;
};

struct PlaneError : std::runtime_error {
    int status;
    tpmshx_preparation_case_failure_v2 detail{};
    PlaneError(int code, const char* message) : std::runtime_error(message), status(code) {}
};

bool plane_port_windows_fit(double cross, double inlet_center, double inlet_width,
                            double outlet_center, double outlet_width);
bool prepare_solver_mesh(tpmshx_stage_mesh_v1& mesh);
void admit_plane_experiment(const PlaneExperiment&, const tpmshx_preparation_case_2d_v1* = nullptr);

class Capture2D;
struct CaptureDeleter { void operator()(Capture2D*) const noexcept; };
using OwnedCapture2D = std::unique_ptr<Capture2D, CaptureDeleter>;

class SavedPlaneRun {
public:
    SavedPlaneRun(const SavedPlane&, const PlaneRequest&, const PlaneControl&, const RunStateRecord*);
    ~SavedPlaneRun();
    Full2DPhase phase() const;
    Full2DPhase advance();
    int drive(tpmshx_checkpoint_due_v1, void*);
    RunStateRecord snapshot() const;
    OwnedCapture2D take_result();
private:
    struct Impl;
    struct ImplDeleter { void operator()(Impl*) const noexcept; };
    std::unique_ptr<Impl, ImplDeleter> impl_;
    const SavedPlane& saved_;
    PlaneConfig config_{};
    std::string result_id_, table_directory_, envelope_mode_;
    void initialize(const size_t*, const double* const*, const size_t*, const tpmshx_energy_options_v1*,
                    const PlaneEnergyControl*, const tpmshx_model_h_iteration_options_v1*,
                    const PlaneControl&, const RunStateRecord*);
    std::unique_ptr<PlaneRaw> transfer();
};

}  // namespace tpmshx::stages
