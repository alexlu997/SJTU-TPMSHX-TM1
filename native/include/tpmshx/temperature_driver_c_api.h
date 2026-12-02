#ifndef TPMSHX_TEMPERATURE_DRIVER_C_API_H
#define TPMSHX_TEMPERATURE_DRIVER_C_API_H
#include "tpmshx/thermal_c_api.h"
#ifdef __cplusplus
extern "C" {
#endif

enum tpmshx_temperature_scheme {
    TPMSHX_TEMPERATURE_CC_2D = 0,
    TPMSHX_TEMPERATURE_CC_3D = 1,
    TPMSHX_TEMPERATURE_STAGGERED_3D = 2
};
#ifdef __cplusplus
}
#endif
#endif
