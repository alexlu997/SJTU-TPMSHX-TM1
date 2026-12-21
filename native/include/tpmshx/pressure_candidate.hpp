#pragma once

#include <cstddef>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace tpmshx {
class ThreadPool;

// Pressure system used by the native SIMPLE drivers. SuperLU is called only
// through the protected C allocation/ABORT boundary; no C++ frame is jumped.
// Canonical, sorted, duplicate-free square CSR, with 32-bit indices.
// pin_mask identifies the original zero-Dirichlet pressure-correction rows;
// these must be unit rows with b=0. No post-solve pin projection is applied.
struct PressureSystem {
    std::vector<int> row_offsets, columns;
    std::vector<double> values, rhs;
    std::vector<unsigned char> pin_mask;
};

// Direct 7-point symmetric structured 3D pressure system used by Simple3DSolver
// on large grids (> 2,000 cells) to avoid per-iteration CSR build/validate/unpack.
// cx[p] is the positive conductance between p and p + ny*nz (zero if either is pinned);
// cy[p] between p and p + nz; cz[p] between p and p + 1.
struct StructuredPressure3D {
    std::size_t nx = 0, ny = 0, nz = 0;
    std::vector<double> diag, inv_diag, cx, cy, cz, rhs;
    std::vector<unsigned char> pin_mask;
};

struct PressureControl {
    int dimension = 3;  // 2D uses LU. The 3D solver depends on the cell count.
    double relative_tolerance = 1e-7;  // SIMPLE tolerance for 3D grids above 2,000 cells.
    // The SIMPLE caller passes its existing 100-iteration cadence here.
    bool force_rebuild = false;
    double diagonal_drift_threshold = .05;  // zero disables drift rebuilding
    // Optional structured 3D grid shape and thread budget for parallel GMG-PCG.
    std::size_t nx = 0, ny = 0, nz = 0;
    std::size_t cpu_threads = 1;
    ThreadPool* external_pool = nullptr;
};

struct PressureResult {
    bool success = false;
    std::string method, exit, amg_exit, rebuild_reason, detail;
    std::vector<double> x;  // empty on failed solve; never a placeholder result
    std::size_t iterations = 0, rebuild_count = 0, hierarchy_bytes = 0;
    int superlu_info = 0;
    double rhs_scale = 0., relative_residual = std::numeric_limits<double>::quiet_NaN();
    double absolute_residual = std::numeric_limits<double>::quiet_NaN();
    double iterative_relative_residual = std::numeric_limits<double>::quiet_NaN();
    double pin_max_abs = std::numeric_limits<double>::quiet_NaN(), diagonal_drift = 0.;
    double build_seconds = 0., solve_seconds = 0.;
};

struct PressureState {
    // Retain the hierarchy's construction matrix, which can precede the current matrix.
    std::optional<PressureSystem> construction;
    std::size_t rebuild_count = 0;
};

// One instance owns one SIMPLE stream's cached AMG hierarchy. Every Krylov
// matvec uses the CURRENT matrix, including when the preconditioner is reused.
// The locked PyAMG 5.3 algorithm uses RS splitting, modified classical
// interpolation, symmetric pre/post GS, one V-cycle, coarse size 200, and SVD
// pseudo-inverse. SciPy 1.17.1 BiCGStab starts from zero, permits 200 iterations
// per attempt and retries a breakdown on an L2-normalized RHS, preserving the
// same hierarchy and tolerance. It is accepted only after the ORIGINAL Ax-b and
// pins pass. A failed iterative solve selects direct LU.
// From 480 to 2,000 cells, 3D uses the direct residual limit
// (1e-10). Nonfinite AMG arithmetic in this range also selects direct LU.
// Invalid inputs and unknown backend errors propagate to the caller.
class PressureCandidate {
public:
    PressureCandidate();
    ~PressureCandidate();
    PressureCandidate(const PressureCandidate&) = delete;
    PressureCandidate& operator=(const PressureCandidate&) = delete;
    PressureResult solve(const PressureSystem&, const PressureControl& = {});
    // Direct structured 3D solve bypassing CSR assembly/validation/unpack.
    // Returns success=false without throwing if GMG fails so caller can fall back to CSR.
    PressureResult solve_structured_3d(const StructuredPressure3D&, const PressureControl& = {});
    PressureState snapshot() const;
    void restore(const PressureState&);
    // Copy the live ordering, hierarchy and work arrays for an independent stream.
    void copy_live_from(const PressureCandidate&);
private:
    void solve_amg(const PressureSystem&, const PressureControl&,
                   const std::vector<double>& current_diagonal, double tolerance, PressureResult&);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace tpmshx
