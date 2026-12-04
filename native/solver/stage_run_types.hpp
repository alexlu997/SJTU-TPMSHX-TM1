#pragma once

#include "saved_preparation_types.hpp"
#include "property_sampling_types.hpp"
#include "simple_2d_types.hpp"
#include "model_h_types.hpp"
#include "enthalpy_driver_types.hpp"
#include "closure_evidence_types.hpp"
#include "temperature_evidence_types.hpp"
#include "physical_ledger_types.hpp"
#include "tpmshx/result_balance_types.hpp"
#include "stage_evidence_types.hpp"

/* The host returns 1 to publish, 0 to continue, or -1 on a callback error. */
using tpmshx_checkpoint_due_v1 = int (*)(void* context);
/* All positive drive returns are errors from the saved stage. */
enum {
    TPMSHX_DRIVE_COMPLETED = 0, TPMSHX_DRIVE_CHECKPOINT = -1, TPMSHX_DRIVE_CANCELLED = -2
};

struct tpmshx_stage_energy_relation_v1 {
    const char *relation, *provider, *state_update, *eos_fluid;
    std::uint32_t solved;
};
/* These views remain valid while the completed stage result owns its storage.
 * Temperature uses the main and optional fine grid. Energy and SIMPLE use sides A and B.
 * The 3D drag summaries use permeability first and the Forchheimer coefficient second. */
struct tpmshx_stage_run_records_v1 {
    tpmshx_property_sampling_v1 sampling;
    const tpmshx_stage_range_record_v1 *observations, *last;
    std::size_t observation_count, last_count;
    const tpmshx_model_enthalpy_evidence_v1* temperature[2];
    const char* simple_stop[2];
    tpmshx_stage_energy_relation_v1 energy[2];
    const char *const *transient_failures, *const *final_failures;
    std::size_t transient_count, final_count;
    tpmshx_preparation_df_summary_v1 base_drag[2], applied_drag[2][2];
    std::uint32_t thermal_history_converged;
};

/* Execution views remain valid until stage result release. Model-h settings
 * refer to the last main call. The index equals count when it is absent.
 * Acceleration, when present, has one entry per model-h record. */
struct tpmshx_stage_execution_v1 {
    const tpmshx_stage_run_records_v1* records;
    tpmshx_energy_update_scale_v1 update_scale;
    tpmshx_model_h_iteration_records_v1 model_h;
    const tpmshx_model_h_acceleration_v1* acceleration;
    std::size_t last_main_model_h;
    const char *unknown, *algorithm;
    const char* sco2_notices[2];
    std::uint32_t red_black;
};
struct tpmshx_stage_size_option_v1 { std::uint32_t present; std::size_t value; };
struct tpmshx_stage_double_option_v1 { std::uint32_t present; double value; };

/* Produce borrowed solver views for an aligned double mesh. Keep this record
 * and its inputs alive through the solve. On success, uniform thermal views
 * have one value. Spatial views have one value per cell. A zero return leaves
 * the outputs unused. Axis maps contain the physical axes and their inverse. */
struct tpmshx_stage_mesh_v1 {
    std::size_t dimension;
    tpmshx_result_array_v2 widths[3], edges[3];
    double area_density, hydraulic_diameter, porosity, split_a;
    tpmshx_result_array_v2 fields[3], side_geometry[2];
    std::uint32_t axis_present[2];
    std::int32_t axes[2][6];
    tpmshx_preparation_array_v1 solver_widths[3], solver_area, solver_diameter;
};
