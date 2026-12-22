#pragma once

#include "thermal/model_h_common.hpp"
#include "tpmshx/thread_pool.hpp"

#include <Eigen/Dense>
#include <Eigen/SparseCore>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>

namespace tpmshx::model_h_coupled {

using SparseMatrix = Eigen::SparseMatrix<double, Eigen::RowMajor, int>;

struct GmresPolicy {
    int restart = 30;
    int max_krylov = static_cast<int>(model_h_common::coupled_gmres_max_krylov);
    int mid_rebuild_krylov = static_cast<int>(model_h_common::coupled_gmres_mid_rebuild_krylov);
    int slow_invalidate_krylov = static_cast<int>(model_h_common::coupled_gmres_slow_invalidate_krylov);
    int fill_factor = 2;
    double drop_tolerance = 1e-3;
    double true_residual_limit = model_h_common::coupled_gmres_true_residual_limit;
};

GmresPolicy gmres_policy_2d();

struct GmresStepOutcome {
    Eigen::VectorXd delta;
    std::size_t krylov_steps = 0;
    bool rebuilt_in_step = false;
    std::uint8_t rebuild_reason = 0;  // 0=none, 1=initial, 2=slow_prev, 3=mid_budget, 4=stagnation
    double true_residual = 0.;
    std::size_t factor_nnz = 0;
};

struct GmresDiagnosticContext {
    std::string_view level{};
    std::size_t newton_step = 0;
};

struct CancelledSignal {};

// Reusable Arnoldi workspace to avoid reallocating/page-faulting O(n * restart)
// matrices on every Newton step for large 3D grids.
struct GmresWorkspace {
    Eigen::MatrixXd V;
    Eigen::MatrixXd Z;
    Eigen::MatrixXd H;
    Eigen::VectorXd cs, sn, g, h_tmp, h_corr, y_vec;
    Eigen::VectorXd r, z, w, trial_delta, ax, next_r;

    void ensure(Eigen::Index n, int m, bool need_z = false);
};

std::string format_gmres_error(
    const char* prefix,
    const GmresDiagnosticContext& diag,
    int krylov_steps,
    int max_krylov,
    double true_residual,
    double limit);

double fast_norm(const Eigen::VectorXd& v, ThreadPool* pool = nullptr);
double fast_norm_checked(const Eigen::VectorXd& v, bool& finite_out, ThreadPool* pool = nullptr);
bool fast_all_finite(const double* p, std::size_t n, ThreadPool* pool = nullptr);
bool fast_scale_copy_finite(double* dst, const double* src, double scale,
                            std::size_t n, ThreadPool* pool = nullptr);
void fast_sub(double* dst, const double* a, const double* b,
              std::size_t n, ThreadPool* pool = nullptr);
void fast_add(double* dst, const double* a, const double* b,
              std::size_t n, ThreadPool* pool = nullptr);
double arnoldi_project(const Eigen::MatrixXd& V, int cols, Eigen::VectorXd& w,
                       Eigen::VectorXd& h_out, ThreadPool* pool = nullptr);

using GmresApplyA = std::function<void(const Eigen::VectorXd&, Eigen::VectorXd&)>;
using GmresApplyPrecond = std::function<void(const double*, Eigen::VectorXd&)>;
using GmresRebuildPrecond = std::function<void()>;
using GmresCancelCheck = std::function<bool()>;

GmresStepOutcome solve_coupled_gmres(
    const Eigen::VectorXd& rhs,
    const GmresPolicy& policy,
    bool factor_is_reused,
    const GmresApplyA& apply_a,
    const GmresApplyPrecond& apply_precond,
    const GmresRebuildPrecond& rebuild_precond,
    const GmresCancelCheck& is_cancelled,
    const GmresDiagnosticContext& diag_ctx = {},
    ThreadPool* pool = nullptr,
    GmresWorkspace* workspace = nullptr);

}  // namespace tpmshx::model_h_coupled
