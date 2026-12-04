#pragma once

#include <cstddef>
#include <cstdint>

#define TPMSHX_PREPARATION_FP_EVENT_COUNT 32u

enum tpmshx_preparation_status_v1 {
    TPMSHX_PREPARATION_OK = 0, TPMSHX_PREPARATION_INVALID = 1,
    TPMSHX_PREPARATION_ALLOCATION = 2, TPMSHX_PREPARATION_RUNTIME = 3,
    TPMSHX_PREPARATION_WATER_STATE = 10, TPMSHX_PREPARATION_CO2_STATE = 11,
    TPMSHX_PREPARATION_SCO2_STATE = 12,
    TPMSHX_PREPARATION_SCALAR_DIVISION = 13
};

enum tpmshx_preparation_python_cause_v1 {
    TPMSHX_PREPARATION_NO_PYTHON_CAUSE = 0,
    TPMSHX_PREPARATION_ZERO_DIVISION = 1, TPMSHX_PREPARATION_OVERFLOW = 2,
    TPMSHX_PREPARATION_VALUE_ERROR = 3, TPMSHX_PREPARATION_TYPE_ERROR = 4
};

/* Failure diagnostics can publish ordered FP events before a terminal cause.
 * They are error data, separate from the unchanged numerical output buffers.
 */
struct tpmshx_preparation_fp_failure_v1 {
    std::uint32_t python_cause, event_count;
    std::uint32_t events[TPMSHX_PREPARATION_FP_EVENT_COUNT];
};

/* SIZE_MAX means that no logical index is available. detail holds a phase
 * code or a melting temperature when the corresponding reason supplies it.
 * Water reason 6 is a policy error; reason 7 is an EOS error.
 */
struct tpmshx_property_failure_v1 {
    std::uint32_t reason, input;
    std::size_t index, first_t_index, first_p_index;
    double temperature, pressure, detail;
    tpmshx_preparation_fp_failure_v1 fp;
};

enum tpmshx_preparation_cache_id {
    TPMSHX_PREPARATION_CACHE_GEOMETRY = 0, TPMSHX_PREPARATION_CACHE_CO2 = 1,
    TPMSHX_PREPARATION_CACHE_SCO2 = 2, TPMSHX_PREPARATION_CACHE_INLET = 3,
    TPMSHX_PREPARATION_CACHE_SIGMOID = 4
};
struct tpmshx_preparation_cache_info_v1 {
    std::size_t hits, misses, maxsize, currsize;
};
