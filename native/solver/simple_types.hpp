#pragma once

#include <cstddef>
#include <cstdint>

enum tpmshx_simple_stop {
    TPMSHX_SIMPLE_ONGOING = 0, TPMSHX_SIMPLE_TOL = 1, TPMSHX_SIMPLE_STALL = 2,
    TPMSHX_SIMPLE_ITERATION_LIMIT = 3, TPMSHX_SIMPLE_NONFINITE = 4,
    TPMSHX_SIMPLE_CANCELLED = 5, TPMSHX_SIMPLE_PRESSURE_FAILURE = 6,
    TPMSHX_SIMPLE_POST_CLOSURE = 7
};

struct tpmshx_simple_f2_v1 {
    double momentum_tolerance, local_mass_tolerance, global_mass_tolerance;
    double backflow_maximum, velocity_check_tolerance, stall_ratio;
    std::size_t confirmations, momentum_interval, stall_window;
};

struct tpmshx_simple_momentum_v1 {
    double numerator[3], denominator[3], component[3], maximum;
};  /* unused 2D w component is zero */

struct tpmshx_simple_mass_v1 {
    double local_residual, mass_in, mass_out, global_residual, backflow_fraction;
    std::size_t counted_cells;
};  /* mass is kg/(s m) in 2D, kg/s in 3D */
