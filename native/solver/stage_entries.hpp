#pragma once
// Internal entries for the saved 3D run.
#include <cstdio>
#include "tpmshx/full_3d_run_c_api.h"

extern "C" {
/* Full 3D run. Creation copies all prepared arrays, controls and the callback
 * table. Full immutable fields, physical port rectangles and D-F application
 * scales are mandatory. Sources are optional empty arrays. SIMPLE controls
 * preserve their v1 meaning except max_iterations/reference/ideal_gas, which
 * the outer driver owns. The optional energy argument uses strict finite,
 * positive thresholds and requires the two-sided true-h route. Optional
 * model_h adds integral h(T) controls and cannot be combined with energy.
 * Status: 0 returned, 1 invalid input, 2 water phase, 3 arithmetic,
 * 4 native error. Output handles must be null. Restore requires the same
 * build, input and controls. Calls on one run must not overlap.
 * A taken result owns its views until tpmshx_full_3d_release_v1. */
int TPMSHX_THERMAL_CALL tpmshx_full_3d_run_create_v3(
    const tpmshx_full3d_input_v1* in,const tpmshx_full3d_control_v1* c,const tpmshx_energy_options_v2* energy,
    const tpmshx_model_h_iteration_options_v1* model_h,size_t cpu_threads,const tpmshx_full3d_callbacks_v1* callbacks,void** run,char* error,size_t capacity);
int TPMSHX_THERMAL_CALL tpmshx_full_3d_run_restore_v3(
    const tpmshx_full3d_input_v1* in,const tpmshx_full3d_control_v1* c,const tpmshx_energy_options_v2* energy,
    const tpmshx_model_h_iteration_options_v1* model_h,size_t cpu_threads,const tpmshx_full3d_callbacks_v1* callbacks,const tpmshx_run_state_field_v1* fields,size_t count,
    void** run,char* error,size_t capacity);
/* Advance one complete SIMPLE step, thermal block, or controller transition.
 * Coarse bootstrap stays atomic before its fine SIMPLE boundary. */
int TPMSHX_THERMAL_CALL tpmshx_full_3d_run_advance_step_v1(void* run,uint32_t* phase,char* error,size_t capacity);
int TPMSHX_THERMAL_CALL tpmshx_full_3d_run_phase_v1(const void* run,uint32_t* phase);
int TPMSHX_THERMAL_CALL tpmshx_full_3d_run_snapshot_v1(
    const void* run,tpmshx_run_state_v1* state,char* error,size_t capacity);
/* Transfer the completed or cancelled result once. */
int TPMSHX_THERMAL_CALL tpmshx_full_3d_run_take_result_v1(
    void* run,tpmshx_full3d_result_v1* result,char* error,size_t capacity);
void TPMSHX_THERMAL_CALL tpmshx_full_3d_run_release_v1(void** run);
/* Release accepts NULL or an already cleared result and clears the entire POD. */
void TPMSHX_THERMAL_CALL tpmshx_full_3d_release_v1(tpmshx_full3d_result_v1* result);
}

namespace tpmshx::stages {
// Both saved protocols share the terminal values and contiguous inner safe phases.
template<class Phase, class Advance>
int drive(void* run, Phase read_phase, Advance advance, uint32_t last_safe,
          int failure_status, tpmshx_checkpoint_due_v1 due, void* context,
          char* error, size_t capacity) {
    uint32_t phase=0;
    int status=read_phase(run,&phase);
    bool advanced=false;
    while (!status) {
        switch (phase) {
        case TPMSHX_FULL3D_COMPLETED: return TPMSHX_DRIVE_COMPLETED;
        case TPMSHX_FULL3D_CANCELLED: return TPMSHX_DRIVE_CANCELLED;
        case TPMSHX_FULL3D_FAILED:
            std::snprintf(error,capacity,"native run is in the failed phase");
            return failure_status;
        }
        if (advanced && due && (phase==1 || phase==2 || (phase>=6 && phase<=last_safe))) {
            const int decision=due(context);
            if (decision==1) return TPMSHX_DRIVE_CHECKPOINT;
            if (decision!=0) {
                std::snprintf(error,capacity,"checkpoint predicate failed");
                return failure_status;
            }
        }
        status=advance(run,&phase,error,capacity);
        advanced=true;
    }
    return status;
}
}
