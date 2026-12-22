#include "thermal/coupled_thermal_linear.hpp"
#include "linalg/simd_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace tpmshx::model_h_coupled {

void CoupledThermalLinearSolver::invalidate(bool keep_coarse) {
    precond_valid_ = false;
    if (keep_coarse) block_gmg_.invalidate_subdomains();
    else block_gmg_.clear();
}

void CoupledThermalLinearSolver::clear() {
    precond_valid_ = false;
    use_block_gmg_ = false;
    block_gmg_.clear();
    ilut_.release_factors();
}

bool CoupledThermalLinearSolver::build_preconditioner(
    const GridView& grid, const detail::EnergyMesh& mesh,
    const CoupledSideView& sv_a, const CoupledSideView& sv_b,
    ArrayView<const double> k_ss, bool solve_b,
    const std::array<ArrayView<const double>, 3>& cur_views,
    const SparseMatrix& jacobian,
    ArrayView<const double> cp_a, ArrayView<const double> cp_b,
    ThreadPool& pool) {
    const std::size_t n = grid.nx * grid.ny * grid.nz;
    const int dof = static_cast<int>(jacobian.rows());
    use_block_gmg_ = false;
    ilut_.release_factors();
    row_scale_min_ = 1.;
    row_scale_max_ = 1.;

    if (grid.nz > 1 && n >= 2048) {
        if (block_gmg_.build_with_cp_arrays(
                grid, mesh, sv_a, sv_b, k_ss, solve_b, cur_views, jacobian,
                cp_a, cp_b, pool, row_scale_min_, row_scale_max_)) {
            use_block_gmg_ = true;
            precond_valid_ = true;
            return true;
        }
        block_gmg_.clear();
    }

    row_scale_.resize(dof);
    SparseMatrix scaled(dof, dof);
    scaled.reserve(jacobian.nonZeros());
    const int* outer = jacobian.outerIndexPtr();
    const int* inner = jacobian.innerIndexPtr();
    const double* vals = jacobian.valuePtr();
    double s_min = std::numeric_limits<double>::infinity(), s_max = 0.;
    for (int row = 0; row < dof; ++row) {
        double rmax = 0.;
        for (int k = outer[row]; k < outer[row + 1]; ++k) rmax = std::max(rmax, std::abs(vals[k]));
        scaled.startVec(row);
        if (rmax > 0.) {
            const double sc = 1. / rmax;
            row_scale_[row] = sc;
            s_min = std::min(s_min, sc);
            s_max = std::max(s_max, sc);
            for (int k = outer[row]; k < outer[row + 1]; ++k) {
                if (vals[k] != 0.) scaled.insertBackByOuterInner(row, inner[k]) = vals[k] * sc;
            }
        } else {
            row_scale_[row] = 1.;
            scaled.insertBackByOuterInner(row, row) = 1.;
        }
    }
    row_scale_min_ = std::isfinite(s_min) ? s_min : 1.;
    row_scale_max_ = s_max > 0. ? s_max : 1.;
    scaled.finalize();
    scaled.makeCompressed();
    ilut_.setDroptol(grid.nz > 1 ? 1e-3 : 1e-4);
    ilut_.setFillfactor(grid.nz > 1 ? 2 : 3);
    ilut_.set_natural_ordering(dof);
    ilut_.factorize(scaled);
    precond_valid_ = (ilut_.info() == Eigen::Success);
    return precond_valid_;
}

GmresStepOutcome CoupledThermalLinearSolver::solve(
    const SparseMatrix& jacobian, const Eigen::VectorXd& rhs,
    const GmresPolicy& policy, bool factor_reused,
    const GmresRebuildPrecond& rebuild_fn,
    const GmresCancelCheck& is_cancelled,
    const GmresDiagnosticContext& diag, ThreadPool& pool) {
    if (use_block_gmg_) {
        block_gmg_.prepare_sou_f32(jacobian, pool);
    }
    const int dof = static_cast<int>(jacobian.rows());
    scaled_buf_.resize(dof);
    auto apply_a = [&](const Eigen::VectorXd& x, Eigen::VectorXd& out) {
        if (pool.thread_count() > 1 && dof >= 16384) {
            out.resize(dof);
            const int* outer = jacobian.outerIndexPtr();
            const int* inner = jacobian.innerIndexPtr();
            const double* vals = jacobian.valuePtr();
            const double* xp = x.data();
            double* op = out.data();
            pool.parallel_for(0, static_cast<std::size_t>(dof), 2048,
                [&](std::size_t r_lo, std::size_t r_hi) {
                    simd::csr_spmv_f64_range(outer, inner, vals, xp, op, r_lo, r_hi);
                });
        } else {
            out.noalias() = jacobian * x;
        }
    };
    auto apply_precond = [&](const double* v, Eigen::VectorXd& out) {
        if (use_block_gmg_) {
            block_gmg_.apply(v, jacobian, out, pool);
            return;
        }
        const Eigen::Map<const Eigen::VectorXd> v_map(v, dof);
        scaled_buf_.noalias() = row_scale_.cwiseProduct(v_map);
        out = ilut_.solve(scaled_buf_);
        if (ilut_.info() != Eigen::Success) {
            throw std::domain_error("nonfinite coupled thermal ILUT solve");
        }
    };
    auto out = solve_coupled_gmres(
        rhs, policy, factor_reused, apply_a, apply_precond,
        rebuild_fn, is_cancelled, diag, &pool, &gmres_ws_);
    if (static_cast<int>(out.krylov_steps) > policy.slow_invalidate_krylov) {
        invalidate(true);
    }
    return out;
}

}  // namespace tpmshx::model_h_coupled
