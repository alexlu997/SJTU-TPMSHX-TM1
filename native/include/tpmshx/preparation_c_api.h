#ifndef TPMSHX_PREPARATION_C_API_H
#define TPMSHX_PREPARATION_C_API_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#  if defined(TPMSHX_PREPARATION_BUILD_SHARED)
#    define TPMSHX_PREPARATION_API __declspec(dllexport)
#  elif defined(TPMSHX_PREPARATION_USE_SHARED)
#    define TPMSHX_PREPARATION_API __declspec(dllimport)
#  else
#    define TPMSHX_PREPARATION_API
#  endif
#  define TPMSHX_PREPARATION_CALL __cdecl
#else
#  if defined(__GNUC__) || defined(__clang__)
#    define TPMSHX_PREPARATION_API __attribute__((visibility("default")))
#  else
#    define TPMSHX_PREPARATION_API
#  endif
#  define TPMSHX_PREPARATION_CALL
#endif

#define TPMSHX_PREPARATION_ABI_VERSION 5u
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
typedef struct {
    uint32_t python_cause, event_count;
    uint32_t events[TPMSHX_PREPARATION_FP_EVENT_COUNT];
} tpmshx_preparation_fp_failure_v1;
#endif
