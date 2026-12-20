#pragma once

#include "energy_fv_rows.hpp"
#include "model_h_block_gmg.hpp"
#include "model_h_common.hpp"
#include "tpmshx/conservative_energy.hpp"
#include "tpmshx/fluid_properties.hpp"
#include "tpmshx/model_h_iteration.hpp"
#include "tpmshx/thread_pool.hpp"

#include <Eigen/Dense>
#include <Eigen/IterativeLinearSolvers>
#include <Eigen/SparseCore>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace tpmshx::model_h_coupled {

using SparseMatrix = Eigen::SparseMatrix<double, Eigen::RowMajor, int>;

// Natural-ordering ILUT wrapper over locked Eigen 5.0.1 IncompleteLUT.
class NaturalIlut : public Eigen::IncompleteLUT<double, int> {
public:
    Eigen::Index factor_nnz() const { return m_lu.nonZeros(); }

    void release_factors() {
        m_lu.resize(0, 0);
        m_lu.data().squeeze();
        m_factorizationIsOk = false;
    }

    void set_natural_ordering(int size) {
        m_P.setIdentity(size);
        m_Pinv.setIdentity(size);
        m_analysisIsOk = true;
        m_factorizationIsOk = false;
        m_isInitialized = true;
    }
};

struct GmresPolicy {
    int restart = 30;
    int max_krylov = static_cast<int>(model_h_common::coupled_gmres_max_krylov);
    int mid_rebuild_krylov = static_cast<int>(model_h_common::coupled_gmres_mid_rebuild_krylov);
    int slow_invalidate_krylov = static_cast<int>(model_h_common::coupled_gmres_slow_invalidate_krylov);
    int fill_factor = 2;
    double drop_tolerance = 1e-3;
    double true_residual_limit = model_h_common::coupled_gmres_true_residual_limit;
};

inline GmresPolicy gmres_policy_2d() {
    GmresPolicy policy;
    policy.restart = 30;
    policy.max_krylov = static_cast<int>(model_h_common::coupled_gmres_limits_2d.max_krylov);
    policy.mid_rebuild_krylov = static_cast<int>(model_h_common::coupled_gmres_limits_2d.mid_rebuild_krylov);
    policy.slow_invalidate_krylov = static_cast<int>(model_h_common::coupled_gmres_limits_2d.slow_invalidate_krylov);
    policy.fill_factor = 3;
    policy.drop_tolerance = 1e-4;
    policy.true_residual_limit = model_h_common::coupled_gmres_true_residual_limit;
    return policy;
}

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

// Format linear-failure context without allocating on the normal solve path.
inline std::string format_gmres_error(
    const char* prefix,
    const GmresDiagnosticContext& diag,
    int krylov_steps,
    int max_krylov,
    double true_residual,
    double limit) {
    std::ostringstream oss;
    oss << prefix << " (";
    if (!diag.level.empty()) {
        oss << "level=" << diag.level << ", ";
    }
    if (diag.newton_step > 0) {
        oss << "newton_step=" << diag.newton_step << ", ";
    }
    oss << "krylov_steps=" << krylov_steps << '/' << max_krylov
        << ", true_residual=" << std::scientific << std::setprecision(6) << true_residual
        << ", limit=" << limit << ')';
    return oss.str();
}

struct CancelledSignal {};

inline double fast_norm(const Eigen::VectorXd& v, ThreadPool* pool = nullptr) {
    if (pool && pool->thread_count() > 1 && v.size() >= 16384) {
        const double sq = pool->parallel_reduce(
            0, static_cast<std::size_t>(v.size()), 8192, 0.,
            [&](std::size_t lo, std::size_t hi) {
                const double* vp = v.data();
                double acc = 0.;
                for (std::size_t i = lo; i < hi; ++i) acc += vp[i] * vp[i];
                return acc;
            },
            [](double a, double b) { return a + b; });
        if (std::isfinite(sq) && sq > 0.) {
            const double nrm = std::sqrt(sq);
            if (std::isfinite(nrm)) return nrm;
        }
        return v.stableNorm();
    }
    const double nrm = v.norm();
    if (std::isfinite(nrm) && nrm > 0.) return nrm;
    return v.stableNorm();
}

// Parallel Arnoldi projection: h[0..cols-1] = V(:,0..cols-1)^T * w, then w -= V(:,0..cols-1) * h.
inline void arnoldi_project(const Eigen::MatrixXd& V, int cols, Eigen::VectorXd& w,
                            Eigen::VectorXd& h_out, ThreadPool* pool) {
    const Eigen::Index n = w.size();
    if (!pool || pool->thread_count() <= 1 || n < 16384) {
        auto Vk = V.leftCols(cols);
        auto hk = h_out.head(cols);
        hk.noalias() = Vk.transpose() * w;
        if (!hk.allFinite()) {
            throw std::domain_error("nonfinite coupled model-h Arnoldi dot product");
        }
        w.noalias() -= Vk * hk;
        return;
    }
    // Single parallel pass for all cols dot products, then parallel row-chunk update.
    const std::size_t n_sz = static_cast<std::size_t>(n);
    const std::size_t threads = pool->thread_count();
    const std::size_t chunks = std::min<std::size_t>(threads, std::max<std::size_t>(1, n_sz / 4096));
    std::vector<double> partial(chunks * static_cast<std::size_t>(cols), 0.);
    pool->parallel_for_chunks(0, n_sz, 4096, [&](std::size_t lo, std::size_t hi, std::size_t cidx) {
        const Eigen::Index len = static_cast<Eigen::Index>(hi - lo);
        const Eigen::Index off = static_cast<Eigen::Index>(lo);
        Eigen::Map<Eigen::VectorXd> dst(partial.data() + cidx * static_cast<std::size_t>(cols), cols);
        dst.noalias() = V.block(off, 0, len, cols).transpose() * w.segment(off, len);
    });
    h_out.head(cols).setZero();
    for (std::size_t c = 0; c < chunks; ++c) {
        h_out.head(cols).noalias() += Eigen::Map<const Eigen::VectorXd>(
            partial.data() + c * static_cast<std::size_t>(cols), cols);
    }
    if (!h_out.head(cols).allFinite()) {
        throw std::domain_error("nonfinite coupled model-h Arnoldi dot product");
    }
    pool->parallel_for(0, n_sz, 4096, [&](std::size_t lo, std::size_t hi) {
        const Eigen::Index len = static_cast<Eigen::Index>(hi - lo);
        const Eigen::Index off = static_cast<Eigen::Index>(lo);
        w.segment(off, len).noalias() -= V.block(off, 0, len, cols) * h_out.head(cols);
    });
}

template <class ApplyA, class ApplyPrecond, class RebuildPrecond, class CancelCheck>
GmresStepOutcome solve_coupled_gmres(
    const Eigen::VectorXd& rhs,
    const GmresPolicy& policy,
    bool factor_is_reused,
    ApplyA&& apply_a,
    ApplyPrecond&& apply_precond,
    RebuildPrecond&& rebuild_precond,
    CancelCheck&& is_cancelled,
    const GmresDiagnosticContext& diag_ctx = {},
    ThreadPool* pool = nullptr) {
    const Eigen::Index n = rhs.size();
    if (!rhs.allFinite()) {
        throw std::domain_error("nonfinite coupled model-h residual vector");
    }
    const double rhs_norm = fast_norm(rhs, pool);
    if (!std::isfinite(rhs_norm)) {
        throw std::domain_error("nonfinite coupled model-h residual norm");
    }
    GmresStepOutcome out;
    out.delta = Eigen::VectorXd::Zero(n);
    if (rhs_norm == 0.) {
        return out;
    }

    const int m = std::max(1, std::min<int>(policy.restart, static_cast<int>(n)));
    Eigen::VectorXd r = rhs;
    double r_norm = rhs_norm;
    int total_steps = 0;
    bool can_rebuild = factor_is_reused;

    // Pre-allocate contiguous Arnoldi workspace once for this step.
    Eigen::MatrixXd V(n, m + 1);
    Eigen::MatrixXd H = Eigen::MatrixXd::Zero(m + 1, m);
    Eigen::VectorXd cs = Eigen::VectorXd::Zero(m);
    Eigen::VectorXd sn = Eigen::VectorXd::Zero(m);
    Eigen::VectorXd g = Eigen::VectorXd::Zero(m + 1);
    Eigen::VectorXd h_tmp(m + 1), h_corr(m + 1);
    Eigen::VectorXd z(n), w(n), y_vec(m), trial_delta(n), ax(n), next_r(n);

    auto try_rebuild = [&](std::uint8_t reason) -> bool {
        if (!can_rebuild) return false;
        can_rebuild = false;
        rebuild_precond();
        out.rebuilt_in_step = true;
        out.rebuild_reason = reason;
        // Recompute exact defect for the fresh Arnoldi cycle.
        apply_a(out.delta, ax);
        if (!ax.allFinite()) {
            throw std::domain_error("nonfinite coupled model-h operator product");
        }
        r.noalias() = rhs - ax;
        r_norm = fast_norm(r, pool);
        if (!std::isfinite(r_norm)) {
            throw std::domain_error("nonfinite coupled model-h recomputed defect");
        }
        return true;
    };

    while (total_steps < policy.max_krylov) {
        if (is_cancelled()) throw CancelledSignal{};

        const double rel_start = r_norm / rhs_norm;
        if (!std::isfinite(rel_start)) {
            throw std::domain_error("nonfinite coupled model-h relative residual");
        }
        if (rel_start <= policy.true_residual_limit) {
            out.krylov_steps = static_cast<std::size_t>(total_steps);
            out.true_residual = rel_start;
            return out;
        }

        const int remaining = policy.max_krylov - total_steps;
        int cycle_limit = std::min(m, remaining);
        if (can_rebuild && total_steps < policy.mid_rebuild_krylov) {
            cycle_limit = std::min(cycle_limit, policy.mid_rebuild_krylov - total_steps);
        }

        H.setZero();
        g.setZero();
        g[0] = r_norm;
        V.col(0).noalias() = r * (1. / r_norm);
        if (!V.col(0).allFinite()) {
            throw std::domain_error("nonfinite coupled model-h Arnoldi initial vector");
        }

        int k = 0;
        for (; k < cycle_limit; ++k) {
            apply_precond(V.col(k), z);
            if (!z.allFinite()) {
                // Non-finite preconditioner back-substitution always fails at once.
                throw std::domain_error("nonfinite coupled model-h preconditioner solve");
            }
            apply_a(z, w);
            if (!w.allFinite()) {
                throw std::domain_error("nonfinite coupled model-h matrix-vector product");
            }

            // Classical Gram-Schmidt (BLAS-2 GEMV) with conditional DGKS re-orthogonalization.
            const double w_norm_before = fast_norm(w, pool);
            if (!std::isfinite(w_norm_before)) {
                throw std::domain_error("nonfinite coupled model-h Arnoldi norm");
            }
            arnoldi_project(V, k + 1, w, h_tmp, pool);
            H.col(k).head(k + 1) = h_tmp.head(k + 1);

            double h_next = fast_norm(w, pool);
            if (!std::isfinite(h_next)) {
                throw std::domain_error("nonfinite coupled model-h Arnoldi norm");
            }
            if (h_next < 0.7 * w_norm_before) {
                arnoldi_project(V, k + 1, w, h_corr, pool);
                H.col(k).head(k + 1).noalias() += h_corr.head(k + 1);
                h_next = fast_norm(w, pool);
                if (!std::isfinite(h_next)) {
                    throw std::domain_error("nonfinite coupled model-h Arnoldi norm");
                }
            }

            H(k + 1, k) = h_next;
            if (h_next > 0.) {
                V.col(k + 1).noalias() = w * (1. / h_next);
                if (!V.col(k + 1).allFinite()) {
                    throw std::domain_error("nonfinite coupled model-h Arnoldi vector");
                }
            } else {
                V.col(k + 1).setZero();
            }

            // Apply previous Givens rotations to column k.
            for (int i = 0; i < k; ++i) {
                const double tmp = cs[i] * H(i, k) + sn[i] * H(i + 1, k);
                H(i + 1, k) = -sn[i] * H(i, k) + cs[i] * H(i + 1, k);
                H(i, k) = tmp;
                if (!std::isfinite(H(i, k)) || !std::isfinite(H(i + 1, k))) {
                    throw std::domain_error("nonfinite coupled model-h Hessenberg entry");
                }
            }

            // Compute new Givens rotation for (H(k, k), H(k + 1, k)).
            const double a = H(k, k);
            const double b = H(k + 1, k);
            const double denom = std::hypot(a, b);
            if (!std::isfinite(denom)) {
                throw std::domain_error("nonfinite coupled model-h Givens rotation");
            }
            if (denom == 0.) {
                cs[k] = 1.;
                sn[k] = 0.;
            } else {
                cs[k] = a / denom;
                sn[k] = b / denom;
            }
            H(k, k) = cs[k] * a + sn[k] * b;
            H(k + 1, k) = 0.;
            const double gk = g[k];
            g[k] = cs[k] * gk;
            g[k + 1] = -sn[k] * gk;
            if (!std::isfinite(H(k, k)) || !std::isfinite(g[k]) || !std::isfinite(g[k + 1])) {
                throw std::domain_error("nonfinite coupled model-h Givens update");
            }

            ++total_steps;
            const double est_rel = std::abs(g[k + 1]) / rhs_norm;
            if (!std::isfinite(est_rel)) {
                throw std::domain_error("nonfinite coupled model-h Arnoldi residual estimate");
            }
            if (est_rel <= policy.true_residual_limit * 0.5 || h_next == 0.) {
                ++k;
                break;
            }
        }

        // Back-substitute upper triangular H(0:k, 0:k) * y = g(0:k).
        // Non-finite Hessenberg diagonals or back-substitution values fail at once with zero rebuilds.
        bool singular_h = false;
        y_vec.head(k).setZero();
        for (int i = k - 1; i >= 0; --i) {
            double rhs_i = g[i];
            for (int j = i + 1; j < k; ++j) {
                rhs_i -= H(i, j) * y_vec[j];
            }
            if (!std::isfinite(rhs_i)) {
                throw std::domain_error("nonfinite coupled model-h GMRES back-substitution");
            }
            const double diag = H(i, i);
            if (!std::isfinite(diag)) {
                throw std::domain_error("nonfinite coupled model-h GMRES Hessenberg diagonal");
            }
            if (diag == 0.) {
                singular_h = true;
                break;
            }
            y_vec[i] = rhs_i / diag;
            if (!std::isfinite(y_vec[i])) {
                throw std::domain_error("nonfinite coupled model-h GMRES back-substitution");
            }
        }

        if (singular_h) {
            // Finite breakdown on old factor may rebuild once; on fresh factor fail.
            if (total_steps < policy.max_krylov && try_rebuild(4)) {
                continue;
            }
            throw std::domain_error(format_gmres_error(
                "coupled model-h GMRES upper Hessenberg breakdown",
                diag_ctx, total_steps, policy.max_krylov, r_norm / rhs_norm, policy.true_residual_limit));
        }

        // Accumulate V(:, 0:k) * y and apply single right preconditioner inverse per cycle.
        if (pool && pool->thread_count() > 1 && n >= 16384) {
            pool->parallel_for(0, static_cast<std::size_t>(n), 4096, [&](std::size_t lo, std::size_t hi) {
                const Eigen::Index len = static_cast<Eigen::Index>(hi - lo);
                const Eigen::Index off = static_cast<Eigen::Index>(lo);
                w.segment(off, len).noalias() = V.block(off, 0, len, k) * y_vec.head(k);
            });
        } else {
            w.noalias() = V.leftCols(k) * y_vec.head(k);
        }
        if (!w.allFinite()) {
            throw std::domain_error("nonfinite coupled model-h Krylov combination");
        }
        apply_precond(w, z);
        if (!z.allFinite()) {
            throw std::domain_error("nonfinite coupled model-h preconditioner update");
        }

        trial_delta.noalias() = out.delta + z;
        if (!trial_delta.allFinite()) {
            throw std::domain_error("nonfinite coupled model-h direction update");
        }
        apply_a(trial_delta, ax);
        if (!ax.allFinite()) {
            throw std::domain_error("nonfinite coupled model-h true residual product");
        }
        next_r.noalias() = rhs - ax;
        const double next_norm = fast_norm(next_r, pool);
        if (!std::isfinite(next_norm)) {
            throw std::domain_error("nonfinite coupled model-h true residual norm");
        }
        const double next_rel = next_norm / rhs_norm;
        if (!std::isfinite(next_rel)) {
            throw std::domain_error("nonfinite coupled model-h true residual ratio");
        }

        if (next_rel <= policy.true_residual_limit) {
            out.delta.swap(trial_delta);
            out.krylov_steps = static_cast<std::size_t>(total_steps);
            out.true_residual = next_rel;
            return out;
        }

        // Check true-residual progress (strict decrease on the original system).
        if (next_norm >= r_norm) {
            if (total_steps < policy.max_krylov && try_rebuild(4)) {
                continue;
            }
            throw std::domain_error(format_gmres_error(
                "coupled model-h linear true residual stagnated",
                diag_ctx, total_steps, policy.max_krylov, next_rel, policy.true_residual_limit));
        }

        // Accept cycle progress.
        out.delta.swap(trial_delta);
        r.swap(next_r);
        r_norm = next_norm;

        // Mid-budget slow-factor rebuild check for reused factors.
        if (can_rebuild && total_steps >= policy.mid_rebuild_krylov && total_steps < policy.max_krylov) {
            try_rebuild(3);
        }
    }

    throw std::domain_error(format_gmres_error(
        "coupled model-h linear residual exceeded its limit",
        diag_ctx, total_steps, policy.max_krylov, r_norm / rhs_norm, policy.true_residual_limit));
}

struct CoupledSideView {
    Fluid fluid = Fluid::air;
    const std::array<double, 5>* cp = nullptr;
    ArrayView<const double> conductivity{}, hv{}, source{};
    std::array<ArrayView<const double>, 3> mass{};
    TemperatureBoundary boundary{};
    bool second_order = true;
    bool strict_boundary = false;
    bool solved = true;

    double inlet(std::size_t patch) const {
        return model_h_common::optional(boundary.profile, patch, boundary.inlet_temperature);
    }
    double opening(std::size_t patch) const {
        return model_h_common::optional(boundary.opening, patch, 1.);
    }
};

struct FaceDerivative {
    double temperature = 0.;
    int count = 0;
    std::array<std::size_t, 3> cells{};
    std::array<double, 3> weights{};
    bool known_inflow = false;
    bool unknown_inflow = false;
};

inline std::size_t cell_index(const detail::EnergyMesh& mesh, const std::array<std::size_t, 3>& c) {
    return c[0] * mesh.stride[0] + c[1] * mesh.stride[1] + c[2];
}

// Reconstruct face temperature and exact active-branch partial derivatives dT_f / dT_k.
inline FaceDerivative reconstruct_face_derivative(
    const detail::EnergyMesh& mesh,
    const CoupledSideView& side,
    ArrayView<const double> t,
    std::size_t axis,
    const std::array<std::size_t, 3>& fc,
    double mass) {
    FaceDerivative out;
    const std::size_t pos = fc[axis];
    const std::size_t count = mesh.count[axis];
    const std::size_t dir = static_cast<std::size_t>(side.boundary.direction);
    const std::size_t u = mass >= 0. ? (pos == 0 ? 0 : pos - 1) : std::min(pos, count - 1);
    auto up_c = fc;
    up_c[axis] = u;
    const std::size_t up_cell = cell_index(mesh, up_c);

    // Check exterior boundary faces first for known vs unknown inflow.
    const bool at_low_boundary = (pos == 0);
    const bool at_high_boundary = (pos == count);
    if (at_low_boundary || at_high_boundary) {
        const bool inward = at_low_boundary ? (mass > 0.) : (mass < 0.);
        if (inward) {
            const std::size_t patch = mesh.patch(axis, fc);
            const bool declared_inlet = (axis == dir / 2) && (pos == (dir % 2 == 0 ? 0 : count))
                && (side.opening(patch) > 0.);
            if (declared_inlet) {
                out.temperature = side.inlet(patch);
                out.known_inflow = true;
                out.count = 0;
                return out;
            }
            // Unknown inward mass flow uses upwind cell temperature as proxy.
            out.temperature = t[up_cell];
            out.unknown_inflow = true;
            out.count = 1;
            out.cells[0] = up_cell;
            out.weights[0] = 1.;
            return out;
        }
    }

    const double t_up = t[up_cell];
    const auto width = mesh.width[axis];
    const double offset = (mass >= 0. ? 0.5 : -0.5) * width[u];

    // Interior second-order minmod reconstruction.
    if (side.second_order && pos > 0 && pos < count && u > 0 && u + 1 < count) {
        const std::size_t stride = mesh.stride[axis];
        const std::size_t cm = up_cell - stride;
        const std::size_t cp = up_cell + stride;
        const double dm = 0.5 * (width[u - 1] + width[u]);
        const double dp = 0.5 * (width[u] + width[u + 1]);
        const double a = (t_up - t[cm]) / dm;
        const double b = (t[cp] - t_up) / dp;
        if (a * b <= 0.) {
            out.temperature = t_up;
            out.count = 1;
            out.cells[0] = up_cell;
            out.weights[0] = 1.;
            return out;
        }
        // Deterministic tie-break on |a| == |b| matches std::min(|a|, |b|) selecting left slope.
        if (std::abs(a) <= std::abs(b)) {
            const double s = offset / dm;
            out.temperature = t_up + a * offset;
            out.count = 2;
            out.cells[0] = up_cell;
            out.weights[0] = 1. + s;
            out.cells[1] = cm;
            out.weights[1] = -s;
            return out;
        }
        const double s = offset / dp;
        out.temperature = t_up + b * offset;
        out.count = 2;
        out.cells[0] = up_cell;
        out.weights[0] = 1. - s;
        out.cells[1] = cp;
        out.weights[1] = s;
        return out;
    }

    // Strict boundary endpoint reconstruction (half-cell inlet minmod or one-sided outlet slope).
    if (side.strict_boundary && side.second_order && count > 1
        && !(at_low_boundary && mass > 0.) && !(at_high_boundary && mass < 0.)) {
        const bool low = (u == 0);
        const std::size_t neighbor = low ? u + 1 : u - 1;
        auto b_fc = fc;
        b_fc[axis] = low ? 0 : count;
        const std::size_t b_face = (b_fc[0] * (mesh.count[1] + (axis == 1)) + b_fc[1])
            * (mesh.count[2] + (axis == 2)) + b_fc[2];
        const double b_mass = side.mass[axis][b_face];
        const std::size_t patch = mesh.patch(axis, fc);
        const bool known = (axis == dir / 2) && (dir % 2 == (low ? 0U : 1U))
            && (side.opening(patch) > 0.) && ((low ? b_mass : -b_mass) > 0.);
        auto near_c = fc;
        near_c[axis] = neighbor;
        const std::size_t near_cell = cell_index(mesh, near_c);
        const double dist = 0.5 * (width[u] + width[neighbor]);
        if (known) {
            const double t_in = side.inlet(patch);
            const double half_w = 0.5 * width[u];
            if (low) {
                const double a = (t_up - t_in) / half_w;
                const double b = (t[near_cell] - t_up) / dist;
                if (a * b <= 0.) {
                    out.temperature = t_up;
                    out.count = 1;
                    out.cells[0] = up_cell;
                    out.weights[0] = 1.;
                    return out;
                }
                if (std::abs(a) <= std::abs(b)) {
                    const double s = offset / half_w;
                    out.temperature = t_up + a * offset;
                    out.count = 1;
                    out.cells[0] = up_cell;
                    out.weights[0] = 1. + s;
                    return out;
                }
                const double s = offset / dist;
                out.temperature = t_up + b * offset;
                out.count = 2;
                out.cells[0] = up_cell;
                out.weights[0] = 1. - s;
                out.cells[1] = near_cell;
                out.weights[1] = s;
                return out;
            }
            const double a = (t_up - t[near_cell]) / dist;
            const double b = (t_in - t_up) / half_w;
            if (a * b <= 0.) {
                out.temperature = t_up;
                out.count = 1;
                out.cells[0] = up_cell;
                out.weights[0] = 1.;
                return out;
            }
            if (std::abs(a) <= std::abs(b)) {
                const double s = offset / dist;
                out.temperature = t_up + a * offset;
                out.count = 2;
                out.cells[0] = up_cell;
                out.weights[0] = 1. + s;
                out.cells[1] = near_cell;
                out.weights[1] = -s;
                return out;
            }
            const double s = offset / half_w;
            out.temperature = t_up + b * offset;
            out.count = 1;
            out.cells[0] = up_cell;
            out.weights[0] = 1. - s;
            return out;
        }
        // Outgoing boundary: one-sided linear extrapolation.
        const double s = (low ? -1. : 1.) * offset / dist;
        out.temperature = t_up + (low ? t[near_cell] - t_up : t_up - t[near_cell]) / dist * offset;
        out.count = 2;
        out.cells[0] = up_cell;
        out.weights[0] = 1. + s;
        out.cells[1] = near_cell;
        out.weights[1] = -s;
        return out;
    }

    // First-order upwind (FOU) fallback.
    out.temperature = t_up;
    out.count = 1;
    out.cells[0] = up_cell;
    out.weights[0] = 1.;
    return out;
}

class CoupledModelHSystem {
    GridView g_;
    detail::EnergyMesh mesh_;
    std::size_t n_;
    bool solve_b_;
    int dof_;
    CoupledSideView side_a_, side_b_;
    ArrayView<const double> ks_, source_s_, prescribed_b_;
    GmresPolicy policy_;

    SparseMatrix active_sou_;
    std::vector<double> base_sou_values_;
    bool base_matrix_built_ = false;
    Eigen::VectorXd row_scale_;
    Eigen::VectorXd scaled_buf_;
    double row_scale_min_ = 1., row_scale_max_ = 1.;
    NaturalIlut ilut_;
    BlockThermalGmg block_gmg_;
    bool use_block_gmg_ = false;
    ThreadPool pool_{1};
    ModelHIlutState ilut_state_ = ModelHIlutState::unfactorized;
    bool ilut_factor_materialized_ = false;
    bool sou_precond_unstable_ = false;
    std::size_t expected_restored_factor_nnz_ = 0;
    std::array<std::vector<double>, 3> ilut_anchor_;
    bool compatibility_checked_ = false;

    std::array<std::array<std::vector<double>, 3>, 2> power_buf_;

    static std::size_t face_index(const GridView& g, std::size_t axis, const std::array<std::size_t, 3>& c) {
        return (c[0] * (g.ny + (axis == 1)) + c[1]) * (g.nz + (axis == 2)) + c[2];
    }

    static void add_entry(SparseMatrix& mat, int row, int col, double value) {
        const int* indices = mat.innerIndexPtr();
        const int begin = mat.outerIndexPtr()[row];
        const int end = mat.outerIndexPtr()[row + 1];
        const int* it = std::lower_bound(indices + begin, indices + end, col);
        if (it == indices + end || *it != col) {
            throw std::logic_error("missing coupled model-h Jacobian sparsity entry");
        }
        mat.valuePtr()[it - indices] += value;
    }

    void check_32bit_capacity(std::size_t estimated_nnz) const {
        const auto max_int = static_cast<std::size_t>(std::numeric_limits<int>::max());
        const std::size_t phases = solve_b_ ? 3U : 2U;
        if (n_ == 0 || n_ > max_int / phases) {
            throw std::overflow_error("coupled model-h DOF count exceeds 32-bit sparse index");
        }
        if (estimated_nnz > max_int / 2) {
            throw std::overflow_error("coupled model-h Jacobian nonzeros exceed 32-bit sparse index");
        }
        const std::size_t fill = static_cast<std::size_t>(std::max(1, policy_.fill_factor));
        if (estimated_nnz > max_int / (2 * fill)) {
            throw std::overflow_error("coupled model-h ILUT fill capacity exceeds 32-bit sparse index");
        }
    }

    struct RowAccum {
        std::array<std::pair<int, double>, 48> entries{};
        int count = 0;

        void clear() { count = 0; }

        void add(int col, double val) {
            for (int i = 0; i < count; ++i) {
                if (entries[static_cast<std::size_t>(i)].first == col) {
                    entries[static_cast<std::size_t>(i)].second += val;
                    return;
                }
            }
            if (count >= static_cast<int>(entries.size())) {
                throw std::logic_error("coupled model-h row accumulator overflow");
            }
            entries[static_cast<std::size_t>(count++)] = {col, val};
        }

        void sort() {
            std::sort(entries.begin(), entries.begin() + count,
                      [](const auto& a, const auto& b) { return a.first < b.first; });
        }
    };

    void ensure_base_matrix() {
        if (!base_matrix_built_) {
            build_base_matrix();
            base_matrix_built_ = true;
        }
    }

    void build_base_matrix() {
        const std::size_t est_per_cell = g_.nz > 1 ? 36U : 24U;
        const std::size_t max_size = std::numeric_limits<std::size_t>::max();
        if (n_ > max_size / est_per_cell) {
            throw std::overflow_error("coupled model-h sparse entry count overflow");
        }
        check_32bit_capacity(est_per_cell * n_);

        const EnergyPhase epa{side_a_.conductivity, side_a_.hv, side_a_.source, {}, side_a_.boundary, true, side_a_.strict_boundary};
        const EnergyPhase epb{side_b_.conductivity, side_b_.hv, side_b_.source, {}, side_b_.boundary, true, side_b_.strict_boundary};
        const CoupledSideView* sides[]{&side_a_, &side_b_};

        active_sou_.resize(dof_, dof_);
        active_sou_.reserve(static_cast<Eigen::Index>(est_per_cell * n_));
        RowAccum row_acc;

        auto emit_row = [&](int row) {
            row_acc.sort();
            active_sou_.startVec(row);
            for (int i = 0; i < row_acc.count; ++i) {
                const auto& kv = row_acc.entries[static_cast<std::size_t>(i)];
                active_sou_.insertBackByOuterInner(row, kv.first) = kv.second;
            }
        };

        auto add_diffusion = [&](std::size_t p, const std::array<std::size_t, 3>& c, int phase,
                                 const detail::EnergyDiffusion& diff) {
            const int row = dof_index(p, phase);
            double diag = 0.;
            for (std::size_t axis = 0; axis < 3; ++axis) {
                for (int sign : {-1, 1}) {
                    const double G = diff.face[2 * axis + (sign > 0)];
                    if (mesh_.inside(c, axis, sign)) {
                        if (G != 0.) {
                            diag += G;
                            row_acc.add(dof_index(mesh_.neighbor(p, axis, sign), phase), -G);
                        }
                    } else if (G != 0.) {
                        diag += G;
                    }
                }
            }
            if (diff.inlet.neighbor > 0.) {
                diag += diff.inlet.neighbor;
                row_acc.add(dof_index(diff.inlet.neighbor_cell, phase), -diff.inlet.neighbor);
            }
            row_acc.add(row, diag);
        };

        auto reserve_fluid_advection = [&](const std::array<std::size_t, 3>& c, int s) {
            const auto& side = *sides[s];
            for (std::size_t axis = 0; axis < 3; ++axis) {
                const std::size_t count = mesh_.count[axis];
                for (std::size_t side_face = 0; side_face < 2; ++side_face) {
                    auto fc = c;
                    fc[axis] = c[axis] + side_face;
                    const double mass = side.mass[axis][face_index(g_, axis, fc)];
                    if (mass == 0.) continue;
                    const std::size_t pos = fc[axis];
                    const std::size_t u = mass >= 0. ? (pos == 0 ? 0 : pos - 1) : std::min(pos, count - 1);
                    auto add_axis_col = [&](std::size_t idx_axis) {
                        auto cc = fc;
                        cc[axis] = idx_axis;
                        row_acc.add(dof_index(cell_index(mesh_, cc), s), 0.);
                    };
                    add_axis_col(u);
                    if (side.second_order && pos > 0 && pos < count && u > 0 && u + 1 < count) {
                        add_axis_col(u - 1);
                        add_axis_col(u + 1);
                    } else if (side.strict_boundary && side.second_order && count > 1
                               && !(pos == 0 && mass > 0.) && !(pos == count && mass < 0.)) {
                        const std::size_t nb = (u == 0) ? u + 1 : u - 1;
                        add_axis_col(nb);
                    }
                }
            }
        };

        // Emit rows in strictly ascending DOF order: cell p, phases (0, [1], 2).
        for (std::size_t p = 0; p < n_; ++p) {
            const auto c = mesh_.coord(p);
            const double vol = mesh_.volume(c);
            const double ha = side_a_.hv[p] * vol;
            const double hb = side_b_.hv[p] * vol;
            const int ra = dof_index(p, 0);
            const int rs = dof_index(p, 2);

            // Phase A row
            row_acc.clear();
            add_diffusion(p, c, 0, detail::energy_diffusion(mesh_, epa, p));
            if (ha != 0.) {
                row_acc.add(ra, ha);
                row_acc.add(rs, -ha);
            }
            reserve_fluid_advection(c, 0);
            emit_row(ra);

            // Phase B row (when solved)
            if (solve_b_) {
                const int rb = dof_index(p, 1);
                row_acc.clear();
                add_diffusion(p, c, 1, detail::energy_diffusion(mesh_, epb, p));
                if (hb != 0.) {
                    row_acc.add(rb, hb);
                    row_acc.add(rs, -hb);
                }
                reserve_fluid_advection(c, 1);
                emit_row(rb);
            }

            // Solid phase row
            row_acc.clear();
            add_diffusion(p, c, 2, detail::energy_diffusion(mesh_, ks_, p));
            if (ha != 0.) {
                row_acc.add(rs, ha);
                row_acc.add(ra, -ha);
            }
            if (hb != 0.) {
                row_acc.add(rs, hb);
                if (solve_b_) {
                    row_acc.add(dof_index(p, 1), -hb);
                }
            }
            emit_row(rs);
        }

        active_sou_.finalize();
        active_sou_.makeCompressed();
        check_32bit_capacity(static_cast<std::size_t>(active_sou_.nonZeros()));
        base_sou_values_.assign(active_sou_.valuePtr(), active_sou_.valuePtr() + active_sou_.nonZeros());
        row_scale_.setOnes(dof_);
    }

public:
    CoupledModelHSystem(
        const GridView& g,
        const CoupledSideView& side_a,
        const CoupledSideView& side_b,
        ArrayView<const double> ks,
        ArrayView<const double> source_s,
        ArrayView<const double> prescribed_b,
        const GmresPolicy& policy,
        std::size_t cpu_threads = 1)
        : g_(g), mesh_(g), n_(mesh_.cells()), solve_b_(prescribed_b.size == 0),
          dof_(static_cast<int>(n_ * (solve_b_ ? 3U : 2U))),
          side_a_(side_a), side_b_(side_b), ks_(ks), source_s_(source_s),
          prescribed_b_(prescribed_b), policy_(policy),
          pool_(g.nz > 1 && n_ >= 2048 ? std::max<std::size_t>(1, cpu_threads) : 1) {
        const std::array<std::size_t, 3> face_ext{
            (g_.nx + 1) * g_.ny * g_.nz,
            g_.nx * (g_.ny + 1) * g_.nz,
            g_.nx * g_.ny * (g_.nz + 1)
        };
        for (int s = 0; s < 2; ++s) {
            for (std::size_t axis = 0; axis < 3; ++axis) {
                power_buf_[s][axis].assign(face_ext[axis], 0.);
            }
        }
        const std::size_t est_per_cell = g_.nz > 1 ? 36U : 24U;
        if (n_ > std::numeric_limits<std::size_t>::max() / est_per_cell) {
            throw std::overflow_error("coupled model-h sparse entry count overflow");
        }
        check_32bit_capacity(est_per_cell * n_);
        ilut_.setDroptol(policy_.drop_tolerance);
        ilut_.setFillfactor(policy_.fill_factor);
        ilut_.set_natural_ordering(dof_);
    }

    int dof() const { return dof_; }
    std::size_t cells() const { return n_; }
    bool solve_b() const { return solve_b_; }
    ModelHIlutState ilut_state() const { return ilut_state_; }
    const std::array<std::vector<double>, 3>& ilut_anchor() const { return ilut_anchor_; }
    double row_scale_min() const { return row_scale_min_; }
    double row_scale_max() const { return row_scale_max_; }
    Eigen::Index factor_nnz() const {
        if (!ilut_factor_materialized_) return 0;
        return use_block_gmg_ ? static_cast<Eigen::Index>(block_gmg_.factor_nnz()) : ilut_.factor_nnz();
    }
    const SparseMatrix& active_jacobian() const { return active_sou_; }

    int dof_index(std::size_t cell, int phase) const {
        if (solve_b_) return static_cast<int>(3 * cell) + phase;
        return static_cast<int>(2 * cell) + (phase == 0 ? 0 : 1);
    }

    void set_ilut_state_needs_rebuild() {
        ilut_state_ = ModelHIlutState::needs_rebuild;
        ilut_factor_materialized_ = false;
        expected_restored_factor_nnz_ = 0;
        use_block_gmg_ = false;
        block_gmg_.clear();
        ilut_.release_factors();
        for (auto& v : ilut_anchor_) v.clear();
    }

    // Physical consistency gate on unanchored isolated adiabatic components.
    // Uses flat union-find to avoid per-DOF heap allocations on large 3D grids.
    // Call only before the first solve of a positive budget so native zero-budget
    // calls preserve their exact return contract.
    void check_isolated_component_compatibility() {
        if (compatibility_checked_) return;
        compatibility_checked_ = true;

        std::vector<std::uint8_t> anchored(static_cast<std::size_t>(dof_), 0);
        std::vector<int> parent(static_cast<std::size_t>(dof_));
        for (int i = 0; i < dof_; ++i) parent[static_cast<std::size_t>(i)] = i;

        auto find_root = [&](int u) -> int {
            while (parent[static_cast<std::size_t>(u)] != u) {
                int p = parent[static_cast<std::size_t>(u)];
                parent[static_cast<std::size_t>(u)] = parent[static_cast<std::size_t>(p)];
                u = p;
            }
            return u;
        };
        auto link = [&](int u, int v) {
            int ru = find_root(u);
            int rv = find_root(v);
            if (ru == rv) return;
            if (ru > rv) std::swap(ru, rv);
            parent[static_cast<std::size_t>(rv)] = ru;
            anchored[static_cast<std::size_t>(ru)] |= anchored[static_cast<std::size_t>(rv)];
        };
        auto mark_anchored = [&](int u) {
            anchored[static_cast<std::size_t>(find_root(u))] = 1;
        };

        const EnergyPhase epa{side_a_.conductivity, side_a_.hv, side_a_.source, {}, side_a_.boundary, true, side_a_.strict_boundary};
        const EnergyPhase epb{side_b_.conductivity, side_b_.hv, side_b_.source, {}, side_b_.boundary, true, side_b_.strict_boundary};

        for (std::size_t p = 0; p < n_; ++p) {
            const auto c = mesh_.coord(p);
            const int ra = dof_index(p, 0);
            const int rs = dof_index(p, 2);
            if (side_a_.hv[p] > 0.) link(ra, rs);
            if (solve_b_) {
                const int rb = dof_index(p, 1);
                if (side_b_.hv[p] > 0.) link(rb, rs);
            } else if (side_b_.hv[p] > 0.) {
                mark_anchored(rs);
            }

            auto scan_diff = [&](int phase, const detail::EnergyDiffusion& diff) {
                const int row = dof_index(p, phase);
                for (std::size_t axis = 0; axis < 3; ++axis) {
                    for (int sign : {-1, 1}) {
                        const double G = diff.face[2 * axis + (sign > 0)];
                        if (G == 0.) continue;
                        if (mesh_.inside(c, axis, sign)) {
                            if (sign > 0) link(row, dof_index(mesh_.neighbor(p, axis, sign), phase));
                        } else {
                            // Exterior inlet Fourier conductance anchors temperature.
                            mark_anchored(row);
                        }
                    }
                }
            };
            scan_diff(0, detail::energy_diffusion(mesh_, epa, p));
            scan_diff(2, detail::energy_diffusion(mesh_, ks_, p));
            if (solve_b_) scan_diff(1, detail::energy_diffusion(mesh_, epb, p));
        }

        const CoupledSideView* sides[]{&side_a_, &side_b_};
        for (int s = 0; s < 2; ++s) {
            if (s == 1 && !solve_b_) continue;
            const auto& side = *sides[s];
            for (std::size_t axis = 0; axis < 3; ++axis) {
                auto ext = mesh_.count;
                ++ext[axis];
                const std::size_t count = mesh_.count[axis];
                for (std::size_t i = 0; i < ext[0]; ++i) {
                    for (std::size_t j = 0; j < ext[1]; ++j) {
                        for (std::size_t k = 0; k < ext[2]; ++k) {
                            const std::array<std::size_t, 3> fc{i, j, k};
                            const double mass = side.mass[axis][face_index(g_, axis, fc)];
                            if (mass == 0.) continue;
                            const std::size_t pos = fc[axis];
                            if (pos > 0 && pos < count) {
                                auto lc = fc; lc[axis] = pos - 1;
                                auto rc = fc; rc[axis] = pos;
                                link(dof_index(cell_index(mesh_, lc), s), dof_index(cell_index(mesh_, rc), s));
                            } else {
                                // Any nonzero exterior mass flux couples the cell to boundary enthalpy.
                                auto bc = fc; bc[axis] = (pos == 0) ? 0 : count - 1;
                                mark_anchored(dof_index(cell_index(mesh_, bc), s));
                            }
                        }
                    }
                }
            }
        }

        // Fast check: determine whether any unanchored component exists.
        bool any_unanchored = false;
        for (int u = 0; u < dof_; ++u) {
            if (!anchored[static_cast<std::size_t>(find_root(u))]) {
                any_unanchored = true;
                break;
            }
        }
        if (!any_unanchored) return;

        std::vector<double> net_source(static_cast<std::size_t>(dof_), 0.);
        std::vector<double> abs_source(static_cast<std::size_t>(dof_), 0.);
        const int phases_per_cell = solve_b_ ? 3 : 2;
        for (int u = 0; u < dof_; ++u) {
            const int root = find_root(u);
            if (anchored[static_cast<std::size_t>(root)]) continue;
            const std::size_t cell = static_cast<std::size_t>(u / phases_per_cell);
            const int slot = u % phases_per_cell;
            const int phase = solve_b_ ? slot : (slot == 0 ? 0 : 2);
            const double vol = mesh_.volume(mesh_.coord(cell));
            const ArrayView<const double> src = (phase == 0) ? side_a_.source
                : (phase == 1 ? side_b_.source : source_s_);
            const double sp = model_h_common::optional(src, cell, 0.) * vol;
            net_source[static_cast<std::size_t>(root)] += sp;
            abs_source[static_cast<std::size_t>(root)] += std::abs(sp);
        }
        for (int u = 0; u < dof_; ++u) {
            if (parent[static_cast<std::size_t>(u)] != u || anchored[static_cast<std::size_t>(u)]) continue;
            const double net = net_source[static_cast<std::size_t>(u)];
            const double abs_s = abs_source[static_cast<std::size_t>(u)];
            if (!std::isfinite(net) || !std::isfinite(abs_s)
                || std::abs(net) > 1e-12 * std::max(abs_s, 1.)) {
                throw std::domain_error("isolated adiabatic thermal component has incompatible net source");
            }
        }
    }

    // Evaluate exact direct physical ledger (m * h(T_f)) at temperature state t.
    PhysicalHeatLedger evaluate_ledger(TemperatureStateView t) {
        const CoupledSideView* sides[]{&side_a_, &side_b_};
        const ArrayView<const double> temps[]{
            {t.a.data, t.a.size},
            {t.b.data, t.b.size}
        };
        for (int s = 0; s < 2; ++s) {
            if (s == 1 && !solve_b_) continue;
            const auto& side = *sides[s];
            const auto& coeff = *side.cp;
            for (std::size_t axis = 0; axis < 3; ++axis) {
                auto ext = mesh_.count;
                ++ext[axis];
                auto run_axis = [&](std::size_t i_lo, std::size_t i_hi) {
                    for (std::size_t i = i_lo; i < i_hi; ++i) {
                        for (std::size_t j = 0; j < ext[1]; ++j) {
                            for (std::size_t k = 0; k < ext[2]; ++k) {
                                const std::array<std::size_t, 3> fc{i, j, k};
                                const std::size_t fp = face_index(g_, axis, fc);
                                const double mass = side.mass[axis][fp];
                                if (mass == 0.) {
                                    power_buf_[s][axis][fp] = 0.;
                                    continue;
                                }
                                const auto fd = reconstruct_face_derivative(mesh_, side, temps[s], axis, fc, mass);
                                const double pf = mass * model_enthalpy(fd.temperature, coeff);
                                if (!std::isfinite(pf)) {
                                    throw std::domain_error("nonfinite coupled model-h face power");
                                }
                                power_buf_[s][axis][fp] = pf;
                            }
                        }
                    }
                };
                if (pool_.thread_count() > 1 && n_ >= 8192) {
                    pool_.parallel_for(0, ext[0], 2, run_axis);
                } else {
                    run_axis(0, ext[0]);
                }
            }
        }
        auto make_phase = [&](int s) {
            const auto& side = *sides[s];
            const std::array<ArrayView<const double>, 3> power_views{
                model_h_common::view(power_buf_[s][0]),
                model_h_common::view(power_buf_[s][1]),
                model_h_common::view(power_buf_[s][2])
            };
            // Prescribed B keeps zero inactive transport views so unused B face values are ignored.
            return PhysicalEnergyPhase{
                side.conductivity, side.hv, side.source,
                (s == 1 && !solve_b_) ? power_views : side.mass,
                power_views,
                side.boundary, true, side.strict_boundary
            };
        };
        return energy_physical_audit(g_, make_phase(0), make_phase(1), ks_, t, source_s_, prescribed_b_, &pool_);
    }

    // Pack common ledger residual r = rhs - D*T into the solved DOF vector.
    Eigen::VectorXd pack_residual(const PhysicalHeatLedger& ledger) {
        Eigen::VectorXd r(dof_);
        auto run = [&](std::size_t lo, std::size_t hi) {
            for (std::size_t p = lo; p < hi; ++p) {
                r[dof_index(p, 0)] = ledger.residual[0][p];
                if (solve_b_) r[dof_index(p, 1)] = ledger.residual[1][p];
                r[dof_index(p, 2)] = ledger.residual[2][p];
            }
        };
        if (pool_.thread_count() > 1 && n_ >= 16384) pool_.parallel_for(0, n_, 4096, run);
        else run(0, n_);
        return r;
    }

    // Assemble exact J_SOU = -dr/dT at temperature state t using cp(T_f).
    void assemble_exact_jacobian(TemperatureStateView t) {
        ensure_base_matrix();
        const std::size_t total_nnz = base_sou_values_.size();
        if (pool_.thread_count() > 1 && total_nnz >= 65536) {
            pool_.parallel_for(0, total_nnz, 16384, [&](std::size_t lo, std::size_t hi) {
                std::copy_n(base_sou_values_.data() + lo, hi - lo, active_sou_.valuePtr() + lo);
            });
        } else {
            std::copy_n(base_sou_values_.data(), total_nnz, active_sou_.valuePtr());
        }
        const CoupledSideView* sides[]{&side_a_, &side_b_};
        const ArrayView<const double> temps[]{
            {t.a.data, t.a.size},
            {t.b.data, t.b.size}
        };
        // Cell-row-owned assembly: each cell (i,j,k) updates only its own row dof_index(p, s),
        // enabling lock-free parallelization across i-slabs.
        auto assemble_cells = [&](std::size_t i_lo, std::size_t i_hi) {
            for (std::size_t i = i_lo; i < i_hi; ++i) {
                for (std::size_t j = 0; j < g_.ny; ++j) {
                    for (std::size_t k = 0; k < g_.nz; ++k) {
                        const std::array<std::size_t, 3> c{i, j, k};
                        const std::size_t p = cell_index(mesh_, c);
                        for (int s = 0; s < 2; ++s) {
                            if (s == 1 && !solve_b_) continue;
                            const auto& side = *sides[s];
                            const auto& coeff = *side.cp;
                            const int row = dof_index(p, s);
                            for (std::size_t axis = 0; axis < 3; ++axis) {
                                for (std::size_t sf = 0; sf < 2; ++sf) {
                                    auto fc = c;
                                    fc[axis] = c[axis] + sf;
                                    const double mass = side.mass[axis][face_index(g_, axis, fc)];
                                    if (mass == 0.) continue;
                                    const auto fd = reconstruct_face_derivative(mesh_, side, temps[s], axis, fc, mass);
                                    if (fd.count == 0) continue;
                                    const double cp_f = model_heat_capacity(fd.temperature, coeff);
                                    const double m_cp = mass * cp_f;
                                    if (!std::isfinite(m_cp)) {
                                        throw std::domain_error("nonfinite coupled model-h face derivative");
                                    }
                                    const double out_sign = (sf == 1) ? 1. : -1.;
                                    for (int q = 0; q < fd.count; ++q) {
                                        const int col = dof_index(fd.cells[q], s);
                                        add_entry(active_sou_, row, col, out_sign * m_cp * fd.weights[q]);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        };
        if (pool_.thread_count() > 1 && n_ >= 8192) {
            pool_.parallel_for(0, g_.nx, 2, assemble_cells);
        } else {
            assemble_cells(0, g_.nx);
        }
    }

    // Check exact J_SOU rows against RHS (independent of J_FOU preconditioner).
    void check_exact_rows(const Eigen::VectorXd& r) const {
        for (int row = 0; row < dof_; ++row) {
            double row_max = 0.;
            for (SparseMatrix::InnerIterator it(active_sou_, row); it; ++it) {
                const double v = std::abs(it.value());
                if (!std::isfinite(v)) {
                    throw std::domain_error("nonfinite coupled model-h Jacobian entry");
                }
                if (v > row_max) row_max = v;
            }
            if (row_max == 0. && r[row] != 0.) {
                throw std::domain_error("inconsistent zero row in coupled model-h Jacobian");
            }
        }
    }

    // Build preconditioner for coupled 3D/2D model-h GMRES:
    // For 3D grids with >= 2,048 cells, build the parallel 3x3-block anisotropic
    // structured geometric multigrid preconditioner with alternating-direction
    // block-line RB smoother. Falls back to Natural ILUT for 2D / small 3D grids.
    void factorize_at(const std::array<ArrayView<const double>, 3>& anchor_views, bool save_anchor) {
        ensure_base_matrix();
        use_block_gmg_ = false;
        block_gmg_.clear();
        ilut_.release_factors();

        if (g_.nz > 1 && n_ >= 2048) {
            double s_min = 1., s_max = 1.;
            if (block_gmg_.build(g_, mesh_, side_a_, side_b_, ks_, solve_b_, anchor_views,
                                 active_sou_, pool_, s_min, s_max)) {
                use_block_gmg_ = true;
                row_scale_min_ = s_min;
                row_scale_max_ = s_max;
                ilut_state_ = ModelHIlutState::valid;
                ilut_factor_materialized_ = true;
                if (save_anchor) {
                    for (std::size_t s = 0; s < 3; ++s) {
                        ilut_anchor_[s].assign(anchor_views[s].data, anchor_views[s].data + anchor_views[s].size);
                    }
                }
                return;
            }
        }

        ilut_.setDroptol(policy_.drop_tolerance);
        ilut_.setFillfactor(policy_.fill_factor);
        ilut_.set_natural_ordering(dof_);

        // Fast path: row-equilibrate the exact assembled J_SOU directly in compressed CSR.
        // Skip directly to J_FOU if J_SOU ILUT was already found unstable on this mesh.
        if (!sou_precond_unstable_) {
            row_scale_.resize(dof_);
            double s_min = std::numeric_limits<double>::infinity();
            double s_max = 0.;
            SparseMatrix scaled(dof_, dof_);
            scaled.reserve(active_sou_.nonZeros());
            const int* outer = active_sou_.outerIndexPtr();
            const int* inner = active_sou_.innerIndexPtr();
            const double* vals = active_sou_.valuePtr();
            for (int row = 0; row < dof_; ++row) {
                const int begin = outer[row];
                const int end = outer[row + 1];
                double row_max = 0.;
                for (int k = begin; k < end; ++k) {
                    const double av = std::abs(vals[k]);
                    if (!std::isfinite(av)) {
                        throw std::domain_error("nonfinite coupled model-h preconditioner entry");
                    }
                    if (av > row_max) row_max = av;
                }
                scaled.startVec(row);
                if (row_max > 0.) {
                    const double scale = 1. / row_max;
                    row_scale_[row] = scale;
                    for (int k = begin; k < end; ++k) {
                        if (vals[k] != 0.) {
                            scaled.insertBackByOuterInner(row, inner[k]) = vals[k] * scale;
                        }
                    }
                } else {
                    row_scale_[row] = 1.;
                    scaled.insertBackByOuterInner(row, row) = 1.;
                }
                s_min = std::min(s_min, row_scale_[row]);
                s_max = std::max(s_max, row_scale_[row]);
            }
            scaled.finalize();
            scaled.makeCompressed();

            ilut_.factorize(scaled);
            if (ilut_.info() == Eigen::Success) {
                // Verify ILUT(S * J_SOU) triangular factors are well-conditioned (no near-zero
                // pivots from non-M-matrix minmod weights on stretched grids).
                const Eigen::VectorXd probe = ilut_.solve(Eigen::VectorXd::Ones(dof_));
                if (ilut_.info() == Eigen::Success && probe.allFinite()
                    && probe.cwiseAbs().maxCoeff() < 1e6) {
                    row_scale_min_ = std::isfinite(s_min) ? s_min : 1.;
                    row_scale_max_ = s_max > 0. ? s_max : 1.;
                    ilut_state_ = ModelHIlutState::valid;
                    ilut_factor_materialized_ = true;
                    if (save_anchor) {
                        for (std::size_t s = 0; s < 3; ++s) {
                            ilut_anchor_[s].assign(anchor_views[s].data, anchor_views[s].data + anchor_views[s].size);
                        }
                    }
                    return;
                }
            }
            sou_precond_unstable_ = true;
            ilut_.release_factors();
            ilut_.set_natural_ordering(dof_);
        }

        // Fallback path: row-equilibrated S * J_FOU.
        const EnergyPhase epa{side_a_.conductivity, side_a_.hv, side_a_.source, {}, side_a_.boundary, true, side_a_.strict_boundary};
        const EnergyPhase epb{side_b_.conductivity, side_b_.hv, side_b_.source, {}, side_b_.boundary, true, side_b_.strict_boundary};
        const CoupledSideView* sides[]{&side_a_, &side_b_};

        const std::size_t est_fou_nnz = (g_.nz > 1 ? 24U : 18U) * n_;
        SparseMatrix fou(dof_, dof_);
        fou.reserve(static_cast<Eigen::Index>(est_fou_nnz));

        row_scale_.resize(dof_);
        double s_min = std::numeric_limits<double>::infinity();
        double s_max = 0.;
        RowAccum row_acc;

        auto add_diffusion = [&](std::size_t p, const std::array<std::size_t, 3>& c, int phase,
                                 const detail::EnergyDiffusion& diff) {
            const int row = dof_index(p, phase);
            double diag = 0.;
            for (std::size_t axis = 0; axis < 3; ++axis) {
                for (int sign : {-1, 1}) {
                    const double G = diff.face[2 * axis + (sign > 0)];
                    if (mesh_.inside(c, axis, sign)) {
                        if (G != 0.) {
                            diag += G;
                            row_acc.add(dof_index(mesh_.neighbor(p, axis, sign), phase), -G);
                        }
                    } else if (G != 0.) {
                        diag += G;
                    }
                }
            }
            if (diff.inlet.neighbor > 0.) {
                diag += diff.inlet.neighbor;
                row_acc.add(dof_index(diff.inlet.neighbor_cell, phase), -diff.inlet.neighbor);
            }
            row_acc.add(row, diag);
        };

        auto add_fou_advection = [&](const std::array<std::size_t, 3>& c, int s) {
            const auto& side = *sides[s];
            const auto& coeff = *side.cp;
            const auto temp = anchor_views[s];
            for (std::size_t axis = 0; axis < 3; ++axis) {
                const std::size_t count = mesh_.count[axis];
                for (std::size_t side_face = 0; side_face < 2; ++side_face) {
                    auto fc = c;
                    fc[axis] = c[axis] + side_face;
                    const double mass = side.mass[axis][face_index(g_, axis, fc)];
                    if (mass == 0.) continue;
                    const std::size_t pos = fc[axis];
                    const std::size_t u = mass >= 0. ? (pos == 0 ? 0 : pos - 1) : std::min(pos, count - 1);
                    auto up_c = fc;
                    up_c[axis] = u;
                    const std::size_t up_cell = cell_index(mesh_, up_c);
                    if (pos > 0 && pos < count) {
                        const double cp_u = model_heat_capacity(temp[up_cell], coeff);
                        const double m_cp = mass * cp_u;
                        if (!std::isfinite(m_cp)) {
                            throw std::domain_error("nonfinite coupled model-h preconditioner face derivative");
                        }
                        const double sign = (side_face == 1) ? 1. : -1.;
                        row_acc.add(dof_index(up_cell, s), sign * m_cp);
                    } else {
                        const double out_sign = (pos == 0) ? -1. : 1.;
                        const double outward = out_sign * mass;
                        // Omit known inflow (0 derivative) and unknown inflow negative diagonal in J_FOU only.
                        if (outward <= 0.) continue;
                        const double cp_u = model_heat_capacity(temp[up_cell], coeff);
                        const double val = outward * cp_u;
                        if (!std::isfinite(val)) {
                            throw std::domain_error("nonfinite coupled model-h preconditioner boundary derivative");
                        }
                        row_acc.add(dof_index(up_cell, s), val);
                    }
                }
            }
        };

        // Fixed positive row scaling S = diag(1 / max_j |J_FOU,ij|), with a
        // preconditioner-only unit diagonal on any zero row of J_FOU so locked
        // Eigen 5.0.1 IncompleteLUT.h:327 never rejects a zero row.
        auto emit_scaled_row = [&](int row) {
            row_acc.sort();
            double row_max = 0.;
            for (int i = 0; i < row_acc.count; ++i) {
                const double v = std::abs(row_acc.entries[static_cast<std::size_t>(i)].second);
                if (!std::isfinite(v)) {
                    throw std::domain_error("nonfinite coupled model-h preconditioner entry");
                }
                if (v > row_max) row_max = v;
            }
            fou.startVec(row);
            if (row_max > 0.) {
                const double scale = 1. / row_max;
                row_scale_[row] = scale;
                for (int i = 0; i < row_acc.count; ++i) {
                    const auto& kv = row_acc.entries[static_cast<std::size_t>(i)];
                    if (kv.second != 0.) {
                        fou.insertBackByOuterInner(row, kv.first) = kv.second * scale;
                    }
                }
            } else {
                // Fallback row scale from exact J_SOU if available; unit diagonal in S*J_FOU only.
                double exact_max = 0.;
                for (SparseMatrix::InnerIterator it(active_sou_, row); it; ++it) {
                    exact_max = std::max(exact_max, std::abs(it.value()));
                }
                row_scale_[row] = exact_max > 0. ? (1. / exact_max) : 1.;
                fou.insertBackByOuterInner(row, row) = 1.;
            }
            s_min = std::min(s_min, row_scale_[row]);
            s_max = std::max(s_max, row_scale_[row]);
        };

        for (std::size_t p = 0; p < n_; ++p) {
            const auto c = mesh_.coord(p);
            const double vol = mesh_.volume(c);
            const double ha = side_a_.hv[p] * vol;
            const double hb = side_b_.hv[p] * vol;
            const int ra = dof_index(p, 0);
            const int rs = dof_index(p, 2);

            // Phase A row
            row_acc.clear();
            add_diffusion(p, c, 0, detail::energy_diffusion(mesh_, epa, p));
            if (ha != 0.) {
                row_acc.add(ra, ha);
                row_acc.add(rs, -ha);
            }
            add_fou_advection(c, 0);
            emit_scaled_row(ra);

            // Phase B row (when solved)
            if (solve_b_) {
                const int rb = dof_index(p, 1);
                row_acc.clear();
                add_diffusion(p, c, 1, detail::energy_diffusion(mesh_, epb, p));
                if (hb != 0.) {
                    row_acc.add(rb, hb);
                    row_acc.add(rs, -hb);
                }
                add_fou_advection(c, 1);
                emit_scaled_row(rb);
            }

            // Solid phase row
            row_acc.clear();
            add_diffusion(p, c, 2, detail::energy_diffusion(mesh_, ks_, p));
            if (ha != 0.) {
                row_acc.add(rs, ha);
                row_acc.add(ra, -ha);
            }
            if (hb != 0.) {
                row_acc.add(rs, hb);
                if (solve_b_) {
                    row_acc.add(dof_index(p, 1), -hb);
                }
            }
            emit_scaled_row(rs);
        }

        row_scale_min_ = std::isfinite(s_min) ? s_min : 1.;
        row_scale_max_ = s_max > 0. ? s_max : 1.;

        fou.finalize();
        fou.makeCompressed();

        ilut_.factorize(fou);
        if (ilut_.info() != Eigen::Success) {
            ilut_state_ = ModelHIlutState::unfactorized;
            ilut_factor_materialized_ = false;
            for (auto& v : ilut_anchor_) v.clear();
            throw std::domain_error("coupled model-h ILUT factorization failed");
        }
        ilut_state_ = ModelHIlutState::valid;
        ilut_factor_materialized_ = true;
        if (save_anchor) {
            for (std::size_t s = 0; s < 3; ++s) {
                ilut_anchor_[s].assign(anchor_views[s].data, anchor_views[s].data + anchor_views[s].size);
            }
        }
    }

    // Record persisted ILUT state at restore() without allocating factors until first solve,
    // avoiding peak working-set overlap with Full3DRunState during checkpoint restore.
    void restore_ilut_state(ModelHIlutState state, const std::array<std::vector<double>, 3>& anchor,
                            std::size_t expected_factor_nnz = 0) {
        ilut_state_ = state;
        ilut_factor_materialized_ = false;
        expected_restored_factor_nnz_ = (state == ModelHIlutState::valid) ? expected_factor_nnz : 0;
        use_block_gmg_ = false;
        block_gmg_.clear();
        ilut_.release_factors();
        if (state == ModelHIlutState::valid) {
            ilut_anchor_ = anchor;
        } else {
            for (auto& v : ilut_anchor_) v.clear();
        }
    }

    // Materialize a restored ILUT anchor on demand (before either the first snapshot or the
    // first linear solve), verifying actual nonZeros() without charging logical_factorizations.
    // Returns true when materialization ran (and overwrote active_sou_ at the anchor state).
    bool materialize_restored_anchor() {
        if (ilut_state_ != ModelHIlutState::valid || ilut_factor_materialized_) return false;
        const std::array<ArrayView<const double>, 3> anchor_views{
            model_h_common::view(ilut_anchor_[0]),
            model_h_common::view(ilut_anchor_[1]),
            model_h_common::view(ilut_anchor_[2])
        };
        TemperatureStateView anchor_state{
            {ilut_anchor_[0].data(), ilut_anchor_[0].size()},
            {ilut_anchor_[1].data(), ilut_anchor_[1].size()},
            {ilut_anchor_[2].data(), ilut_anchor_[2].size()}
        };
        assemble_exact_jacobian(anchor_state);
        factorize_at(anchor_views, false);
        if (expected_restored_factor_nnz_ != 0
            && static_cast<std::size_t>(factor_nnz()) != expected_restored_factor_nnz_) {
            ilut_factor_materialized_ = false;
            ilut_.release_factors();
            throw std::invalid_argument("saved model-h ILUT anchor factor nnz disagrees with step history");
        }
        expected_restored_factor_nnz_ = 0;
        return true;
    }

    template <class CancelCheck>
    GmresStepOutcome solve_newton_direction(
        TemperatureStateView t,
        const Eigen::VectorXd& r,
        std::size_t& logical_factorizations,
        CancelCheck&& is_cancelled,
        bool exact_already_assembled = false,
        const GmresDiagnosticContext& diag = {}) {
        if (materialize_restored_anchor()) {
            exact_already_assembled = false;
        }

        if (!exact_already_assembled) {
            assemble_exact_jacobian(t);
            check_exact_rows(r);
        }

        const double rhs_norm = fast_norm(r);
        if (!std::isfinite(rhs_norm)) {
            throw std::domain_error("nonfinite coupled model-h residual norm");
        }
        if (rhs_norm == 0.) {
            GmresStepOutcome zero_out;
            zero_out.delta = Eigen::VectorXd::Zero(dof_);
            zero_out.factor_nnz = static_cast<std::size_t>(factor_nnz());
            return zero_out;
        }

        const std::array<ArrayView<const double>, 3> cur_views{
            ArrayView<const double>{t.a.data, t.a.size},
            ArrayView<const double>{t.b.data, t.b.size},
            ArrayView<const double>{t.solid.data, t.solid.size}
        };

        bool factor_reused = true;
        std::uint8_t pre_rebuild_reason = 0;
        if (ilut_state_ != ModelHIlutState::valid) {
            pre_rebuild_reason = (ilut_state_ == ModelHIlutState::needs_rebuild) ? 2 : 1;
            factorize_at(cur_views, true);
            ++logical_factorizations;
            factor_reused = false;
        }

        scaled_buf_.resize(dof_);
        auto apply_a = [&](const Eigen::VectorXd& x, Eigen::VectorXd& out) {
            if (pool_.thread_count() > 1 && dof_ >= 16384) {
                out.resize(dof_);
                const int* outer = active_sou_.outerIndexPtr();
                const int* inner = active_sou_.innerIndexPtr();
                const double* vals = active_sou_.valuePtr();
                const double* xp = x.data();
                double* op = out.data();
                pool_.parallel_for(0, static_cast<std::size_t>(dof_), 2048,
                    [&](std::size_t r_lo, std::size_t r_hi) {
                        for (std::size_t row = r_lo; row < r_hi; ++row) {
                            double acc = 0.;
                            const int begin = outer[row], end = outer[row + 1];
                            for (int idx = begin; idx < end; ++idx) {
                                acc += vals[idx] * xp[inner[idx]];
                            }
                            op[row] = acc;
                        }
                    });
            } else {
                out.noalias() = active_sou_ * x;
            }
        };
        auto apply_precond = [&](const auto& v, Eigen::VectorXd& out) {
            if (use_block_gmg_) {
                block_gmg_.apply(v, active_sou_, out, pool_);
                if (!out.allFinite()) {
                    throw std::domain_error("nonfinite coupled model-h block-GMG solve");
                }
                return;
            }
            scaled_buf_.noalias() = row_scale_.cwiseProduct(v);
            out = ilut_.solve(scaled_buf_);
            if (ilut_.info() != Eigen::Success || !out.allFinite()) {
                throw std::domain_error("nonfinite coupled model-h ILUT solve");
            }
        };
        auto rebuild_precond = [&]() {
            factorize_at(cur_views, true);
            ++logical_factorizations;
        };

        auto out = solve_coupled_gmres(
            r, policy_, factor_reused, apply_a, apply_precond, rebuild_precond,
            std::forward<CancelCheck>(is_cancelled), diag, &pool_);

        if (!factor_reused && !out.rebuilt_in_step) {
            out.rebuilt_in_step = true;
            out.rebuild_reason = pre_rebuild_reason;
        }
        out.factor_nnz = static_cast<std::size_t>(factor_nnz());

        if (static_cast<int>(out.krylov_steps) > policy_.slow_invalidate_krylov) {
            set_ilut_state_needs_rebuild();
        }
        return out;
    }
};

}  // namespace tpmshx::model_h_coupled
