#pragma once

#include <cstddef>
#include <cstdint>

#define TPMSHX_RESULT_FP_EVENT_COUNT 64u

enum tpmshx_result_status_v1 {
    TPMSHX_RESULT_OK = 0, TPMSHX_RESULT_INVALID = 1,
    TPMSHX_RESULT_ALLOCATION = 2, TPMSHX_RESULT_RUNTIME = 3,
    TPMSHX_RESULT_NUMERIC = 4
};
enum tpmshx_result_python_cause_v1 {
    TPMSHX_RESULT_NO_CAUSE = 0, TPMSHX_RESULT_ZERO_DIVISION = 1,
    TPMSHX_RESULT_OVERFLOW = 2, TPMSHX_RESULT_VALUE_ERROR = 3,
    TPMSHX_RESULT_TYPE_ERROR = 4, TPMSHX_RESULT_INDEX_ERROR = 5
};
enum tpmshx_result_operation_v1 {
    TPMSHX_RESULT_ADD = 1, TPMSHX_RESULT_SUBTRACT = 2,
    TPMSHX_RESULT_MULTIPLY = 3, TPMSHX_RESULT_DIVIDE = 4,
    TPMSHX_RESULT_POWER = 5, TPMSHX_RESULT_LOG = 6,
    TPMSHX_RESULT_EXP = 7, TPMSHX_RESULT_CAST = 8,
    TPMSHX_RESULT_LOG10 = 9, TPMSHX_RESULT_SQRT = 10,
    TPMSHX_RESULT_REDUCE = 11, TPMSHX_RESULT_ABSOLUTE = 12,
    TPMSHX_RESULT_MAXIMUM = 13, TPMSHX_RESULT_MINIMUM = 14,
    TPMSHX_RESULT_SQUARE = 15
};

/* A view borrows contiguous C-order binary64 values for one call.
 * The shape has rank entries. NULL data is valid only for an empty view.
 * A double argument uses the Python float rules; a view of any rank uses
 * the NumPy float64 array rules. Values can be NaN or infinite.
 */
struct tpmshx_result_array_v2 {
    const double* data;
    std::size_t rank;
    const std::size_t* shape;
};
/* Zone labels borrow contiguous C-order int32 values with the same rules. */
struct tpmshx_result_labels_v1 {
    const std::int32_t* data;
    std::size_t rank;
    const std::size_t* shape;
};

/* flags use NumPy's divide/overflow/underflow/invalid bits: 1/2/4/8.
 * Events preserve operation order. Failure diagnostics can publish these events
 * before the terminal cause. Numerical output buffers stay unchanged on failure.
 * scalar is 1 when the operation used a NumPy scalar produced by a reduction.
 */
struct tpmshx_result_fp_event_v1 {
    std::uint32_t flags, operation, scalar, reserved;
};
struct tpmshx_result_diagnostics_v1 {
    std::uint32_t python_cause, event_count;
    std::int32_t error_number;
    std::uint32_t reserved;
    tpmshx_result_fp_event_v1 events[TPMSHX_RESULT_FP_EVENT_COUNT];
};
