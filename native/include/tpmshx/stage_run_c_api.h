#ifndef TPMSHX_STAGE_RUN_C_API_H
#define TPMSHX_STAGE_RUN_C_API_H
#include "tpmshx/preparation_case_c_api.h"
#include "tpmshx/grid_c_api.h"
#include "tpmshx/property_sampling_c_api.h"
#include "tpmshx/simple_2d_c_api.h"
#include "tpmshx/model_h_c_api.h"
#include "tpmshx/enthalpy_driver_c_api.h"
#include "tpmshx/closure_evidence_c_api.h"
#include "tpmshx/temperature_evidence_c_api.h"
#include "tpmshx/physical_ledger_c_api.h"
#include "tpmshx/result_balance_c_api.h"
#include "tpmshx/result_stage_c_api.h"

/* The host returns 1 to publish, 0 to continue, or -1 on a callback error. */
typedef int (TPMSHX_THERMAL_CALL *tpmshx_checkpoint_due_v1)(void* context);
/* All positive drive returns are errors from the saved stage. */
enum {
    TPMSHX_DRIVE_COMPLETED = 0, TPMSHX_DRIVE_CHECKPOINT = -1, TPMSHX_DRIVE_CANCELLED = -2
};

typedef struct {
    const char *relation,*provider,*state_update,*eos_fluid;
    uint32_t solved;
} tpmshx_stage_energy_relation_v1;
/* These views remain valid while the completed stage result owns its storage.
 * Temperature uses the main and optional fine grid. Energy and SIMPLE use sides A and B.
 * The 3D drag summaries use permeability first and the Forchheimer coefficient second. */
typedef struct {
    tpmshx_property_sampling_v1 sampling;
    const tpmshx_stage_range_record_v1 *observations,*last;
    size_t observation_count,last_count;
    const tpmshx_model_enthalpy_evidence_v1* temperature[2];
    const char* simple_stop[2];
    tpmshx_stage_energy_relation_v1 energy[2];
    const char *const *transient_failures,*const *final_failures;
    size_t transient_count,final_count;
    tpmshx_preparation_df_summary_v1 base_drag[2],applied_drag[2][2];
    uint32_t thermal_history_converged;
} tpmshx_stage_run_records_v1;

/* Execution views remain valid until stage result release. Model-h settings
 * refer to the last main call. The index equals count when it is absent.
 * Acceleration, when present, has one entry per model-h record. */
typedef struct {
    const tpmshx_stage_run_records_v1* records;
    tpmshx_energy_update_scale_v1 update_scale;
    tpmshx_model_h_iteration_records_v1 model_h;
    const tpmshx_model_h_acceleration_v1* acceleration;
    size_t last_main_model_h;
    const char *unknown,*algorithm;
    const char* sco2_notices[2];
    uint32_t red_black;
} tpmshx_stage_execution_v1;
typedef struct { uint32_t present; size_t value; } tpmshx_stage_size_option_v1;
typedef struct { uint32_t present; double value; } tpmshx_stage_double_option_v1;

#ifdef __cplusplus
extern "C" {
#endif
/* Produce borrowed solver views for an aligned double mesh. Keep this record
 * and its inputs alive through the solve. On success, uniform thermal views
 * have one value. Spatial views have one value per cell. A zero return leaves
 * the outputs unused. Axis maps contain the physical axes and their inverse. */
typedef struct {
    size_t dimension;
    tpmshx_result_array_v2 widths[3], edges[3];
    double area_density, hydraulic_diameter, porosity, split_a;
    tpmshx_result_array_v2 fields[3], side_geometry[2];
    uint32_t axis_present[2];
    int32_t axes[2][6];
    tpmshx_preparation_array_v1 solver_widths[3], solver_area, solver_diameter;
} tpmshx_stage_mesh_v1;
#ifdef __cplusplus
}
#endif
#endif
