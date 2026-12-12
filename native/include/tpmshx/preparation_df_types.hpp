#pragma once

#include "tpmshx/preparation_types.hpp"

struct tpmshx_preparation_df_pressure_v1 {
    double dP_Pa, outlet_squared_Pa;
    std::uint32_t no_positive_outlet;
    std::uint32_t floating_events[TPMSHX_PREPARATION_FP_EVENT_COUNT];
};

struct tpmshx_preparation_df_selection_v1 {
    std::uint32_t branch, campaign, scope, flags;
    double scale_K, scale_F;
    double application_u[2], calibration_u[2], runtime_u[2];
};

struct tpmshx_preparation_df_summary_v1 {
    double minimum, maximum;
    std::uint32_t scalar;
};

enum {
    TPMSHX_DF_HX_TRANSFER = 1u,
    TPMSHX_DF_EXPERIMENT_LAYOUT = 2u,
    TPMSHX_DF_HX_DOMAIN = 4u,
    TPMSHX_DF_SYMMETRIC = 8u
};

enum {
    TPMSHX_DF_FLAG_HX = 1u,
    TPMSHX_DF_FLAG_VELOCITY_EXTRAP = 2u,
    TPMSHX_DF_FLAG_CONTINUOUS_TRANSFER = 4u,
    TPMSHX_DF_FLAG_GEOMETRY_TRANSFER = 8u,
    TPMSHX_DF_FLAG_SIZE_TRANSFER = 16u,
    TPMSHX_DF_FLAG_PORT_TRANSFER = 32u,
    TPMSHX_DF_FLAG_MASK = 63u
};
