#ifndef TPMSHX_PREPARATION_DF_C_API_H
#define TPMSHX_PREPARATION_DF_C_API_H

#include "tpmshx/preparation_c_api.h"
#include "tpmshx/property_c_api.h"

typedef struct {
    double dP_Pa, outlet_squared_Pa;
    uint32_t no_positive_outlet;
    uint32_t floating_events[TPMSHX_PREPARATION_FP_EVENT_COUNT];
} tpmshx_preparation_df_pressure_v1;

typedef struct {
    uint32_t branch, campaign, scope, flags;
    double scale_K, scale_F;
    double application_u[2], calibration_u[2], runtime_u[2];
} tpmshx_preparation_df_selection_v1;

typedef struct {
    double minimum, maximum;
    uint32_t scalar;
} tpmshx_preparation_df_summary_v1;

enum {
    TPMSHX_DF_HX_TRANSFER = 1u,
    TPMSHX_DF_EXPERIMENT_LAYOUT = 2u,
    TPMSHX_DF_HX_DOMAIN = 4u
};

#endif
