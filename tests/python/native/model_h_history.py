"""Read-only test-bridge observations shared by 2D and 3D model-h tests."""
import ctypes

import numpy as np


def driver_function(library, dimension):
    function = getattr(library, f"test_model_h_{dimension}d")
    sp, dp = ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_double)
    function.argtypes = [sp, ctypes.POINTER(dp), sp, sp, dp, sp, dp,
                         ctypes.POINTER(ctypes.c_char), ctypes.c_size_t]
    function.restype = ctypes.c_int
    return function


def read_progress(library, shape):
    size, read = library.test_model_h_progress_size, library.test_model_h_progress_read
    size.argtypes, size.restype = [], ctypes.c_size_t
    dp = ctypes.POINTER(ctypes.c_double)
    read.argtypes, read.restype = [ctypes.c_size_t, dp, ctypes.c_size_t], ctypes.c_int
    count = int(np.prod(shape))
    rows = []
    for index in range(size()):
        values = np.empty(1 + 3 * count)
        assert read(index, values.ctypes.data_as(dp), values.size) == 0
        rows.append((int(values[0]), [x.copy().reshape(shape) for x in values[1:].reshape(3, count)]))
    return rows


def heat_in_driver_order(c, state):
    """Same physical volume integral, with sequential binary64 accumulation."""
    volume = c["widths"][0][:, None] * c["widths"][1][None, :]
    if len(c["shape"]) == 3:
        volume = volume[:, :, None] * c["widths"][2][None, None, :]
    terms = c["b"][1] * (state[2] - state[1]) * volume
    heat = 0.
    for term in terms.flat:
        heat += float(term)
    return heat


def stable_chunks(c, history):
    """Independently reconstruct which accepted step states trigger finishing."""
    previous, previous_q = None, None
    for done, state in history:
        heat = heat_in_driver_order(c, state)
        stable = previous is not None and (
            abs(heat - previous_q) / max(abs(heat), abs(previous_q), 1.) < c["qtol"]
            and max(float(np.max(np.abs(a - b))) for a, b in zip(state, previous)) < c.get("temperature_tol", .01))
        yield done, state, stable
        previous, previous_q = state, heat
