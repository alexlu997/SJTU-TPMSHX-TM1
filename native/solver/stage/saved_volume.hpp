#pragma once

#include "stage/volume_views.hpp"
#include "stage/stage_run_types.hpp"
#include "tpmshx/full_3d.hpp"
#include "tpmshx/run_state.hpp"
#include <memory>
#include <stdexcept>
#include <string>

namespace tpmshx::stages {
struct VolumeUintOption {
    uint32_t present, value;
};

struct VolumeRequest {
    tpmshx_stage_size_option_v1 max_iter_simple, max_outer_ltne, thermal_iterations;
    tpmshx_stage_size_option_v1 coarse_iterations, parallel_threshold;
    tpmshx_stage_double_option_v1 outer_tol_K, thermal_relaxation, simple_velocity_relaxation;
    tpmshx_stage_double_option_v1 mom_tol, mass_local_tol, mass_global_tol, solid_seed_K;
    VolumeUintOption pressure_shooting, variable_rho_cp, conservative;
    VolumeUintOption strict_mass_balance, force_cell_centered, refined_port_energy;
    VolumeUintOption sco2_local_pressure_a, coarse_bootstrap, adaptive_pressure_tolerance, track_momentum;
    VolumeUintOption envelope_mode;
    const char* convergence_mode;
    tpmshx_model_h_iteration_options_v1 model_h;
    const tpmshx_energy_options_v1* energy;
    tpmshx_stage_size_option_v1 energy_iterations, energy_sweeps;
    tpmshx_stage_double_option_v1 energy_omega, energy_update_tolerance;
    tpmshx_stage_double_option_v1 energy_coupled_tolerance, energy_equation_tolerance;
    uint32_t require_enthalpy_update_on_temperature, use_anderson;
};

struct VolumeHostControl {
    const char* result_id;
    const char* table_directory;
    size_t cpu_threads;
    VolumeCallbacks callbacks;
};

struct VolumeSavedAxes {
    int32_t solver_to_real[3], reverse;
    size_t counts[3], solver_counts[3];
    double lengths[3], solver_lengths[3];
    tpmshx_preparation_array_v1 widths[3];
    tpmshx_grid_port_v1 port;
};

struct SavedVolume {
    const VolumeInput* input;
    double nominal_cell_length_mm, nominal_wall_thickness_mm, nominal_porosity;
    tpmshx_preparation_array_v1 wall_thickness_m;
    tpmshx_preparation_flow_evidence_v3 preparation;
    const tpmshx_preparation_text_v1* notices;
    size_t notice_count;
    uint32_t inlet_recorded;
    const uint32_t* range_captured;
    double lengths_m[3];
    uint32_t design_mode, have_z_controls;
    VolumeSavedAxes axes[2];
    tpmshx_preparation_model_ref_v1 models[4];
    tpmshx_preparation_text_v1 resource_fluids[2], resource_topology;
    tpmshx_preparation_sco2_nu_v2 sco2_nu, resource_nu[2];
    uint32_t df_mode;
};

struct VolumeResultView {
    const VolumeRaw& raw;
    const tpmshx_result_evidence_v1& evidence;
    const VolumeControl& resolved;
};

struct VolumeExecution {
    tpmshx_stage_execution_v1 execution;
    VolumeEnergySettings settings;
    VolumeEnergyEvidence energy;
};

struct VolumeSummary {
    uint32_t nu_available[2];
    size_t model_h_cell_count;
    double nu_floor[2], nu_floor_fraction[2], q_net;
    size_t pressure_clip_hits;
    VolumeArray audit_outlet[2];
};

struct VolumeError : std::runtime_error {
    int status;
    VolumeError(int code, const char* message) : std::runtime_error(message), status(code) {}
};

void admit_volume_flow(uint32_t use_anderson);

class Capture3D;
struct VolumeCaptureDeleter { void operator()(Capture3D*) const noexcept; };
using OwnedCapture3D = std::unique_ptr<Capture3D, VolumeCaptureDeleter>;

class SavedVolumeRun {
public:
    SavedVolumeRun(const SavedVolume&, const VolumeRequest&, const VolumeHostControl&, const RunStateRecord*);
    ~SavedVolumeRun();
    Full3DPhase phase() const;
    Full3DPhase advance();
    Full3DPhase advance_complete();
    int drive(tpmshx_checkpoint_due_v1, void*);
    RunStateRecord snapshot() const;
    OwnedCapture3D take_result();
private:
    struct Impl;
    struct ImplDeleter { void operator()(Impl*) const noexcept; };
    struct Packed;
    struct PackedDeleter { void operator()(Packed*) const noexcept; };
    std::unique_ptr<Packed, PackedDeleter> packed_;
    std::unique_ptr<Impl, ImplDeleter> impl_;
    VolumeControl resolved_{};
    std::string result_id_, table_directory_;
    void initialize(const VolumeInput*, const VolumeControl*, const tpmshx_energy_options_v2*,
                    const tpmshx_model_h_iteration_options_v1*, const VolumeHostControl&, const RunStateRecord*);
    VolumeArray owned_scale_field(size_t side) const noexcept;
    std::unique_ptr<VolumeRaw> transfer();
};
}  // namespace tpmshx::stages
