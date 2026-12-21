#pragma once

#include <algorithm>
#include <cstddef>

namespace tpmshx::coupled_newton {

// Shared adaptive inexact-Newton GMRES forcing schedule for large 3D grids.
// Solves each Newton step to 2e-3..5e-4 far from convergence and relies on
// caller-controlled tightening near convergence if progress stalls.
inline double adaptive_inexact_gmres_tol(double residual_ratio) noexcept {
    if (residual_ratio > 1e-4) return 2e-3;
    if (residual_ratio > 1e-7) return 1e-3;
    return 5e-4;
}

enum class TrialStatus {
    accepted,
    rejected,
    cancelled,
    abort
};

// Zero-overhead backtracking alpha loop shared across coupled 3D thermal drivers.
template <typename EvalFn>
inline TrialStatus backtrack_alpha(double initial_alpha, double min_alpha,
                                   int max_trials, EvalFn&& eval_trial) {
    double alpha = initial_alpha;
    for (int trial = 0; trial < max_trials && alpha >= min_alpha * 0.999999; ++trial, alpha *= 0.5) {
        const TrialStatus status = eval_trial(trial, alpha);
        if (status != TrialStatus::rejected) return status;
    }
    return TrialStatus::rejected;
}

}  // namespace tpmshx::coupled_newton
