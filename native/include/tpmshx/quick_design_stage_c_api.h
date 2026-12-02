#ifndef TPMSHX_QUICK_DESIGN_STAGE_C_API_H
#define TPMSHX_QUICK_DESIGN_STAGE_C_API_H

#include "tpmshx/preparation_case_c_api.h"
#include "tpmshx/property_c_api.h"

/* The v3 preparation operations use the v2 input and output descriptor layouts. */
#define TPMSHX_QUICK_PREPARATION_ABI_VERSION 2u
#define TPMSHX_QUICK_RANGE_CAPACITY 8u

enum tpmshx_quick_value_v2 {
    TPMSHX_QUICK_CELL=0, TPMSHX_QUICK_WALL, TPMSHX_QUICK_SPAN,
    TPMSHX_QUICK_LENGTH, TPMSHX_QUICK_HEIGHT, TPMSHX_QUICK_CONDUCTIVITY,
    TPMSHX_QUICK_TOLERANCE, TPMSHX_QUICK_MASS_A, TPMSHX_QUICK_MASS_B,
    TPMSHX_QUICK_TEMPERATURE_A, TPMSHX_QUICK_TEMPERATURE_B,
    TPMSHX_QUICK_PRESSURE_A, TPMSHX_QUICK_PRESSURE_B,
    TPMSHX_QUICK_VALUE_COUNT
};
typedef struct {
    uint32_t abi_version; size_t struct_size;
    double values[TPMSHX_QUICK_VALUE_COUNT];
    tpmshx_preparation_text_v1 topology,arrangement,property_mode,fluids[2];
    uint32_t have_height,have_chi,strict; double chi;
    uint32_t warm_start; size_t initial_shape[3];
    tpmshx_preparation_array_v1 initial[3];
} tpmshx_quick_input_v2;
typedef struct {
    uint32_t dir_b; size_t ny,nz,max_iterations;
    double alpha,q_relative_tolerance; size_t chunk_iterations;
    uint32_t have_q_relative_tolerance,have_chunk_iterations;
} tpmshx_quick_controls_v2;
/* One fitted empirical property range at the inlet temperature.
 * label points to static library storage. side is 0=A or 1=B.
 */
typedef struct {
    const char* label;
    uint32_t side;
    double bounds[2];
    double temperature_K;
} tpmshx_quick_range_v2;
/* floating_events has one word for each side and stage, in the order
 * A properties, A Prandtl, B properties, B Prandtl. Each word combines the
 * stage's FP flag bits and keeps the operation code of its first event.
 * inlet_pressure keeps the ordered D-F pressure events. ranges keeps the
 * fitted property ranges in calculation order.
 */
typedef struct {
    uint32_t abi_version; size_t struct_size; void* owner;
    size_t shape[3];
    tpmshx_preparation_array_v1 widths[3],edges[3],initial[3];
    tpmshx_preparation_array_v1 epsilon,epsilon_a,solid_conductivity;
    tpmshx_preparation_geometry_cache_v3 geometry;
    double cell_length_m,wall_thickness_m,fractions[2];
    tpmshx_quick_controls_v2 controls;
    tpmshx_preparation_df_pressure_v1 inlet_pressure[2];
    uint32_t floating_events[4];
    tpmshx_quick_range_v2 ranges[TPMSHX_QUICK_RANGE_CAPACITY];
    size_t range_count;
} tpmshx_quick_prepared_v2;
typedef struct {
    uint32_t abi_version; size_t struct_size;
    double fractions[2];
    tpmshx_preparation_df_pressure_v1 inlet_pressure[2];
    uint32_t floating_events[4];
    tpmshx_quick_range_v2 ranges[TPMSHX_QUICK_RANGE_CAPACITY];
    size_t range_count;
} tpmshx_quick_pressure_v2;


#ifdef __cplusplus
extern "C" {
#endif
/* Float64 preparation retains the validation and calculation order.
 * Text uses explicit byte lengths. No environment is read.
 * Native callers provide all 13 values; have_height=0 substitutes span.
 * Status 10/11/12 reports a water/CO2/sCO2 state error.
 * Status 13 reports scalar division by zero.
 * The pressure-only query skips full validation and allocates no thermal grid.
 * Every non-cross arrangement uses counter sections for that query only.
 * Results require version=2, exact struct_size and owner=NULL where present.
 * Failure keeps the result. Optional geometry_reason receives the scalar
 * geometry reason on failure (1 cell, 2 wall, 3 closed pore, 4 degenerate).
 * A successful call sets it to zero.
 * Release full output with the same preparation library.
 */
TPMSHX_PREPARATION_API int TPMSHX_PREPARATION_CALL tpmshx_prepare_quick_design_v3(
    const tpmshx_quick_input_v2*,uint32_t* geometry_reason,
    tpmshx_quick_prepared_v2*,char*,size_t);
TPMSHX_PREPARATION_API int TPMSHX_PREPARATION_CALL tpmshx_quick_pressure_fractions_v3(
    const tpmshx_quick_input_v2*,uint32_t* geometry_reason,
    tpmshx_quick_pressure_v2*,char*,size_t);
TPMSHX_PREPARATION_API void TPMSHX_PREPARATION_CALL tpmshx_quick_prepared_release_v2(
    tpmshx_quick_prepared_v2*);

#ifdef __cplusplus
}
#endif
#endif
