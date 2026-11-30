#ifndef TPMSHX_STAGE_RUN_3D_C_API_H
#define TPMSHX_STAGE_RUN_3D_C_API_H
#include "tpmshx/stage_run_c_api.h"
#include "tpmshx/preparation_case_3d_c_api.h"
#include "tpmshx/full_3d_run_c_api.h"

#define TPMSHX_STAGE_RUN_3D_ABI_VERSION 1u
#define TPMSHX_STAGE_CAPTURE_3D_ABI_VERSION 2u
#define TPMSHX_STAGE_RUN_3D_SAVED_ABI_VERSION 4u
#define TPMSHX_STAGE_RUN_3D_REQUEST_ABI_VERSION 2u

typedef struct { uint32_t present,value; } tpmshx_stage_uint_option_v1;
/* Absent values select the current application defaults, not the low-level
 * Full3DControl defaults. Thermal iterations default to 20000. Supply a saved
 * budget, such as 50000, explicitly. This operation never changes the grid.
 * max_iter_simple overrides both initial (2000) and warm (600) budgets.
 * Null energy selects T-SOU. Model-h overrides and EOS overrides are exclusive.
 * Boolean values are 0/1. roughness_mode is 0/1/2; envelope_mode is 0/1/2.
 * Host environment choices must be resolved before this call. */
typedef struct {
    uint32_t abi_version;
    size_t struct_size;
    tpmshx_stage_size_option_v1 max_iter_simple,max_outer_ltne,thermal_iterations;
    tpmshx_stage_size_option_v1 coarse_iterations,parallel_threshold;
    tpmshx_stage_double_option_v1 outer_tol_K,thermal_relaxation,simple_velocity_relaxation;
    /* For mom_tol, mass_local_tol and mass_global_tol, present=1 with value=0 selects the 3D default. */
    tpmshx_stage_double_option_v1 mom_tol,mass_local_tol,mass_global_tol,solid_seed_K,roughness_height_m;
    tpmshx_stage_uint_option_v1 pressure_shooting,variable_rho_cp,conservative;
    tpmshx_stage_uint_option_v1 strict_mass_balance,force_cell_centered,refined_port_energy;
    tpmshx_stage_uint_option_v1 sco2_local_pressure_a,coarse_bootstrap,adaptive_pressure_tolerance,track_momentum;
    tpmshx_stage_uint_option_v1 roughness_mode,envelope_mode;
    const char* convergence_mode;
    tpmshx_model_h_iteration_options_v1 model_h;
    /* NULL selects temperature_sou with a 1e-8 K temperature update tolerance. */
    const tpmshx_energy_options_v1* energy;
    tpmshx_stage_size_option_v1 energy_iterations,energy_sweeps;
    tpmshx_stage_double_option_v1 energy_omega,energy_update_tolerance;
    tpmshx_stage_double_option_v1 energy_coupled_tolerance,energy_equation_tolerance;
    uint32_t require_enthalpy_update_on_temperature,use_anderson;
} tpmshx_stage_run_request_3d_v2;
typedef struct {
    const char* result_id;
    const char* table_directory;
    size_t cpu_threads;
    tpmshx_full3d_callbacks_v1 callbacks;
} tpmshx_stage_run_control_3d_v1;

/* Arrays use physical XYZ order. Axis records use cross1, stream, cross2 order.
 * design_mode selects uniform (0), XY extrusion (1), or XYZ controls (2). */
typedef struct {
    int32_t solver_to_real[3], reverse;
    size_t counts[3], solver_counts[3];
    double lengths[3], solver_lengths[3];
    tpmshx_preparation_array_v1 widths[3];
    tpmshx_grid_port_v1 port;
} tpmshx_stage_saved_axes_3d_v2;
/* Flat validated saved 3D descriptor (abi_version=4, struct_size=sizeof(*)).
 * No raw preparation or geometry calculation is performed. The nominal values
 * and wall field supply recorded scope evidence; they do not replace input
 * geometry. inlet_recorded distinguishes absent evidence from a recorded empty
 * set. range_captured has preparation.range_count flags; NULL means all recorded.
 * All referenced storage stays unchanged until result transfer or run release. */
typedef struct {
    uint32_t abi_version;
    size_t struct_size;
    const tpmshx_full3d_input_v1* input;
    double nominal_cell_length_mm,nominal_wall_thickness_mm,nominal_porosity;
    tpmshx_preparation_array_v1 wall_thickness_m;
    tpmshx_preparation_flow_evidence_v3 preparation;
    const tpmshx_preparation_text_v1* notices;
    size_t notice_count;
    uint32_t inlet_recorded;
    const uint32_t* range_captured;
    double lengths_m[3];
    uint32_t design_mode,have_z_controls;
    tpmshx_stage_saved_axes_3d_v2 axes[2];
    tpmshx_preparation_model_ref_v1 models[4];
    tpmshx_preparation_text_v1 resource_fluids[2],resource_topology;
    tpmshx_preparation_sco2_nu_v2 sco2_nu,resource_nu[2];
    uint32_t df_mode; /* 0 CFD, 1 experimental */
} tpmshx_stage_saved_case_3d_v4;
typedef struct {
    uint32_t abi_version;
    size_t struct_size;
    void* owner;
    tpmshx_full3d_result_v1 raw;
    tpmshx_result_evidence_v1 evidence;
    tpmshx_full3d_control_v1 resolved;
    tpmshx_stage_input_v3 evaluation;
} tpmshx_stage_run_result_3d_v1;
typedef struct {
    tpmshx_stage_execution_v1 execution;
    tpmshx_full3d_energy_effective_settings_v1 settings;
    tpmshx_full3d_energy_evidence_v1 energy;
} tpmshx_stage_run_3d_execution_v1;

/* Capture values retain the Python application reduction order. Audit outlet
 * arrays are borrowed from this result owner and use solver cross-plane order.
 * They are display evidence only; raw openings own the solved physical faces. */
typedef struct {
    uint32_t nu_available[2];
    size_t model_h_cell_count;
    double nu_floor[2],nu_floor_fraction[2],q_net;
    size_t pressure_clip_hits;
    tpmshx_full3d_array_v1 audit_outlet[2];
} tpmshx_stage_capture_3d_v1;

#ifdef __cplusplus
extern "C" {
#endif
/* Returns TPMSHX_STAGE_RUN_3D_SAVED_ABI_VERSION (4). Check at load time before
 * any typed 3D stage run call. */
TPMSHX_THERMAL_API uint32_t TPMSHX_THERMAL_CALL tpmshx_stage_run_3d_abi_version(void);
/* Test the saved SIMPLE acceleration flag at the flow admission point. */
TPMSHX_THERMAL_API int TPMSHX_THERMAL_CALL tpmshx_stage_run_3d_admit_flow_v1(
    uint32_t use_anderson,char* error,size_t capacity);
/* The saved descriptor supplies validated solver input and saved evidence.
 * Saved storage is borrowed until transfer or release; numerical run inputs and
 * controls are copied. Callback functions/context stay valid until release.
 * Calls on one run must not overlap. Control requires a positive CPU limit and
 * result label. A null request selects defaults. Initialize *run=NULL.
 * Output and error storage must not overlap inputs or each other.
 * Immutable input arrays can share storage.
 * Storage checks precede error writes. Failure preserves caller output.
 * Status 1/2/3/4 means invalid input/water state/arithmetic/native failure. */
TPMSHX_THERMAL_API int TPMSHX_THERMAL_CALL tpmshx_stage_run_3d_create_saved_v4(
    const tpmshx_stage_saved_case_3d_v4*,const tpmshx_stage_run_request_3d_v2*,
    const tpmshx_stage_run_control_3d_v1*,void**,char*,size_t);
TPMSHX_THERMAL_API int TPMSHX_THERMAL_CALL tpmshx_stage_run_3d_restore_saved_v4(
    const tpmshx_stage_saved_case_3d_v4*,const tpmshx_stage_run_request_3d_v2*,
    const tpmshx_stage_run_control_3d_v1*,const tpmshx_run_state_field_v1*,size_t,void**,char*,size_t);
/* Phases use the TPMSHX_FULL3D_* values in full_3d_run_c_api.h; active phases
 * 1, 2, 6, 7, 8, 9 and 10 can be saved. advance_step advances one complete
 * SIMPLE step, thermal block, or controller transition; coarse bootstrap stays
 * atomic before its fine SIMPLE boundary. Cancelled and failed runs cannot
 * produce a new checkpoint; a failed advance leaves its phase readable as FAILED.
 * Restore requires the exact build, input, controls and overrides, retains actual
 * call records, and does not reset counters or rerun initialization; host paths
 * and a positive CPU limit can differ. Snapshots own independent storage; release
 * them with tpmshx_run_state_release_v1. */
TPMSHX_THERMAL_API int TPMSHX_THERMAL_CALL tpmshx_stage_run_3d_advance_step_v1(void*,uint32_t*,char*,size_t);
/* Advance before each probe. A null predicate runs to a terminal phase.
 * Return a TPMSHX_DRIVE outcome or a positive stage error. */
TPMSHX_THERMAL_API int TPMSHX_THERMAL_CALL tpmshx_stage_run_3d_drive_v1(
    void* run,tpmshx_checkpoint_due_v1 due,void* context,char* error,size_t capacity);
/* Advance to completion or cancellation with the registered callbacks. */
TPMSHX_THERMAL_API int TPMSHX_THERMAL_CALL tpmshx_stage_run_3d_finish_v1(void*,char*,size_t);
TPMSHX_THERMAL_API int TPMSHX_THERMAL_CALL tpmshx_stage_run_3d_phase_v1(const void*,uint32_t*);
TPMSHX_THERMAL_API int TPMSHX_THERMAL_CALL tpmshx_stage_run_3d_snapshot_v1(
    const void*,tpmshx_run_state_v1*,char*,size_t);
/* Transfer a completed or cancelled result once. Initialize abi_version=1,
 * struct_size and owner=NULL. raw.stop=2 retains cancellation diagnostics but
 * evidence.abi_version=0: no completed evaluation evidence is published.
 * evaluation retains the complete capture, including explicitly absent faces.
 * The v1 evidence view cannot represent an explicitly absent mass-face record.
 * evaluation and all its views share this result owner.
 * All raw evidence queries use this library. raw is borrowed; never release it
 * separately. The result survives preparation and run release. */
TPMSHX_THERMAL_API int TPMSHX_THERMAL_CALL tpmshx_stage_run_3d_take_result_v1(
    void*,tpmshx_stage_run_result_3d_v1*,char*,size_t);
TPMSHX_THERMAL_API void TPMSHX_THERMAL_CALL tpmshx_stage_run_3d_release_run_v1(void**);
TPMSHX_THERMAL_API void TPMSHX_THERMAL_CALL tpmshx_stage_run_3d_release_v1(tpmshx_stage_run_result_3d_v1*);
/* This version and the capture query identify the complete host protocol. */
TPMSHX_THERMAL_API uint32_t TPMSHX_THERMAL_CALL tpmshx_stage_capture_3d_abi_version(void);
/* include_audit is 0 or 1. Query only completed results. Failure preserves
 * output. Status 1 is invalid storage/input; 4 is a native failure. */
/* A null return indicates an invalid or incomplete result. */
TPMSHX_THERMAL_API const tpmshx_stage_run_records_v1* TPMSHX_THERMAL_CALL tpmshx_stage_run_3d_records_v1(
    const tpmshx_stage_run_result_3d_v1* result);
TPMSHX_THERMAL_API const tpmshx_stage_run_3d_execution_v1* TPMSHX_THERMAL_CALL tpmshx_stage_run_3d_execution_view_v1(
    const tpmshx_stage_run_result_3d_v1* result);
TPMSHX_THERMAL_API int TPMSHX_THERMAL_CALL tpmshx_stage_run_3d_get_capture_v1(
    const tpmshx_stage_run_result_3d_v1*,uint32_t include_audit,tpmshx_stage_capture_3d_v1*);
/* Run to completion with one native owner.
 * Status 0 reports transfer, not convergence. Check raw.stop and raw.converged. */
TPMSHX_THERMAL_API int TPMSHX_THERMAL_CALL tpmshx_run_saved_case_3d_v4(
    const tpmshx_stage_saved_case_3d_v4*,const tpmshx_stage_run_request_3d_v2*,
    const tpmshx_stage_run_control_3d_v1*,tpmshx_stage_run_result_3d_v1*,char*,size_t);
/* Borrow the scalar execution report until result release. Cell and face arrays
 * stay in their typed views. NULL means that no report is available. */
TPMSHX_THERMAL_API const char* TPMSHX_THERMAL_CALL tpmshx_stage_run_3d_report_v1(
    const tpmshx_stage_run_result_3d_v1*, char* error, size_t capacity);
#ifdef __cplusplus
}
#endif
#endif
