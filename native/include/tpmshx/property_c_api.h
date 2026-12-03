#ifndef TPMSHX_PROPERTY_C_API_H
#define TPMSHX_PROPERTY_C_API_H

#include "tpmshx/preparation_c_api.h"

#define TPMSHX_PROPERTY_EVENT_COUNT TPMSHX_PREPARATION_FP_EVENT_COUNT

/* SIZE_MAX means that no logical index is available. detail holds a phase
 * code or a melting temperature when the corresponding reason supplies it.
 * Water reason 6 is a policy error; reason 7 is an EOS error.
 */
typedef struct {
    uint32_t reason,input;
    size_t index,first_t_index,first_p_index;
    double temperature,pressure,detail;
    tpmshx_preparation_fp_failure_v1 fp;
} tpmshx_property_failure_v1;

enum tpmshx_preparation_cache_id {
    TPMSHX_PREPARATION_CACHE_GEOMETRY=0, TPMSHX_PREPARATION_CACHE_CO2=1, TPMSHX_PREPARATION_CACHE_SCO2=2,
    TPMSHX_PREPARATION_CACHE_INLET=3, TPMSHX_PREPARATION_CACHE_SIGMOID=4
};
typedef struct {size_t hits,misses,maxsize,currsize;} tpmshx_preparation_cache_info_v1;

#endif
