#include "thermal/coupled_gmres.hpp"
#include "linalg/simd_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace tpmshx::model_h_coupled {

GmresPolicy gmres_policy_2d() {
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

std::string format_gmres_error(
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

double fast_norm(const Eigen::VectorXd& v, ThreadPool* pool) {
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
// Returns the updated Euclidean norm ||w||_2 fused into the subtraction pass.
double arnoldi_project(const Eigen::MatrixXd& V, int cols, Eigen::VectorXd& w,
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
        return fast_norm(w, nullptr);
    }
    // Single parallel pass for all cols dot products, then parallel row-chunk update fused with norm^2.
    const std::size_t n_sz = static_cast<std::size_t>(n);
    const std::size_t threads = pool->thread_count();
    const std::size_t chunks = std::min<std::size_t>(threads, std::max<std::size_t>(1, n_sz / 4096));
    std::vector<double> partial(chunks * static_cast<std::size_t>(cols), 0.);
    const double* Vp = V.data();
    const std::size_t col_stride = static_cast<std::size_t>(V.outerStride());
    const double* wp = w.data();
    pool->parallel_for_chunks(0, n_sz, 4096, [&](std::size_t lo, std::size_t hi, std::size_t cidx) {
        simd::arnoldi_dots_f64_range(Vp, col_stride, wp, cols, lo, hi,
                                     partial.data() + cidx * static_cast<std::size_t>(cols));
    });
    h_out.head(cols).setZero();
    for (std::size_t c = 0; c < chunks; ++c) {
        h_out.head(cols).noalias() += Eigen::Map<const Eigen::VectorXd>(
            partial.data() + c * static_cast<std::size_t>(cols), cols);
    }
    if (!h_out.head(cols).allFinite()) {
        throw std::domain_error("nonfinite coupled model-h Arnoldi dot product");
    }
    const double* hp = h_out.data();
    double* wm = w.data();
    const double sq = pool->parallel_reduce(
        0, n_sz, 4096, 0.,
        [&](std::size_t lo, std::size_t hi) {
            return simd::arnoldi_axpy_sqnorm_f64_range(Vp, col_stride, hp, cols, lo, hi, wm);
        },
        [](double a, double b) { return a + b; });
    if (std::isfinite(sq) && sq > 0.) {
        const double nrm = std::sqrt(sq);
        if (std::isfinite(nrm)) return nrm;
    }
    return w.stableNorm();
}

bool fast_all_finite(const double* data, std::size_t n, ThreadPool* pool) {
    if (pool && pool->thread_count() > 1 && n >= 32768) {
        return pool->parallel_reduce(
            0, n, 8192, 1,
            [&](std::size_t lo, std::size_t hi) -> int {
                for (std::size_t i = lo; i < hi; ++i) if (!std::isfinite(data[i])) return 0;
                return 1;
            },
            [](int a, int b) { return a && b ? 1 : 0; }) != 0;
    }
    for (std::size_t i = 0; i < n; ++i) if (!std::isfinite(data[i])) return false;
    return true;
}

bool fast_scale_copy_finite(double* dst, const double* src, double scale,
                                   std::size_t n, ThreadPool* pool) {
    if (pool && pool->thread_count() > 1 && n >= 32768) {
        return pool->parallel_reduce(
            0, n, 8192, 1,
            [&](std::size_t lo, std::size_t hi) -> int {
                int ok = 1;
                for (std::size_t i = lo; i < hi; ++i) {
                    const double v = src[i] * scale;
                    dst[i] = v;
                    if (!std::isfinite(v)) ok = 0;
                }
                return ok;
            },
            [](int a, int b) { return (a && b) ? 1 : 0; }) != 0;
    }
    bool ok = true;
    for (std::size_t i = 0; i < n; ++i) {
        const double v = src[i] * scale;
        dst[i] = v;
        if (!std::isfinite(v)) ok = false;
    }
    return ok;
}

double fast_norm_checked(const Eigen::VectorXd& v, bool& finite_out, ThreadPool* pool) {
    const std::size_t n = static_cast<std::size_t>(v.size());
    if (pool && pool->thread_count() > 1 && n >= 16384) {
        struct Res { double sq = 0.; int ok = 1; };
        const Res res = pool->parallel_reduce(
            0, n, 8192, Res{},
            [&](std::size_t lo, std::size_t hi) {
                const double* vp = v.data();
                double acc = 0.;
                int ok = 1;
                for (std::size_t i = lo; i < hi; ++i) {
                    const double x = vp[i];
                    if (!std::isfinite(x)) ok = 0;
                    acc += x * x;
                }
                return Res{acc, ok};
            },
            [](const Res& a, const Res& b) { return Res{a.sq + b.sq, (a.ok && b.ok) ? 1 : 0}; });
        finite_out = (res.ok != 0);
        if (!finite_out) return std::numeric_limits<double>::quiet_NaN();
        if (std::isfinite(res.sq) && res.sq > 0.) {
            const double nrm = std::sqrt(res.sq);
            if (std::isfinite(nrm)) return nrm;
        }
        return v.stableNorm();
    }
    finite_out = v.allFinite();
    if (!finite_out) return std::numeric_limits<double>::quiet_NaN();
    const double nrm = v.norm();
    if (std::isfinite(nrm) && nrm > 0.) return nrm;
    return v.stableNorm();
}

void fast_sub(double* dst, const double* a, const double* b,
                     std::size_t n, ThreadPool* pool) {
    if (pool && pool->thread_count() > 1 && n >= 32768) {
        pool->parallel_for(0, n, 8192, [&](std::size_t lo, std::size_t hi) {
            for (std::size_t i = lo; i < hi; ++i) dst[i] = a[i] - b[i];
        });
    } else {
        for (std::size_t i = 0; i < n; ++i) dst[i] = a[i] - b[i];
    }
}

void fast_add(double* dst, const double* a, const double* b,
                     std::size_t n, ThreadPool* pool) {
    if (pool && pool->thread_count() > 1 && n >= 32768) {
        pool->parallel_for(0, n, 8192, [&](std::size_t lo, std::size_t hi) {
            for (std::size_t i = lo; i < hi; ++i) dst[i] = a[i] + b[i];
        });
    } else {
        for (std::size_t i = 0; i < n; ++i) dst[i] = a[i] + b[i];
    }
}

void GmresWorkspace::ensure(Eigen::Index n, int m, bool need_z) {
    if (V.rows() != n || V.cols() != m + 1) V.resize(n, m + 1);
    if (need_z && (Z.rows() != n || Z.cols() != m)) Z.resize(n, m);
    if (H.rows() != m + 1 || H.cols() != m) H.resize(m + 1, m);
    if (cs.size() != m) cs.resize(m);
    if (sn.size() != m) sn.resize(m);
    if (g.size() != m + 1) g.resize(m + 1);
    if (h_tmp.size() != m + 1) h_tmp.resize(m + 1);
    if (h_corr.size() != m + 1) h_corr.resize(m + 1);
    if (y_vec.size() != m) y_vec.resize(m);
    if (r.size() != n) r.resize(n);
    if (z.size() != n) z.resize(n);
    if (w.size() != n) w.resize(n);
    if (trial_delta.size() != n) trial_delta.resize(n);
    if (ax.size() != n) ax.resize(n);
    if (next_r.size() != n) next_r.resize(n);
}

GmresStepOutcome solve_coupled_gmres(
    const Eigen::VectorXd& rhs,
    const GmresPolicy& policy,
    bool factor_is_reused,
    const GmresApplyA& apply_a,
    const GmresApplyPrecond& apply_precond,
    const GmresRebuildPrecond& rebuild_precond,
    const GmresCancelCheck& is_cancelled,
    const GmresDiagnosticContext& diag_ctx,
    ThreadPool* pool,
    GmresWorkspace* workspace) {
    const Eigen::Index n = rhs.size();
    const std::size_t n_sz = static_cast<std::size_t>(n);
    if (!fast_all_finite(rhs.data(), n_sz, pool)) {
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
    GmresWorkspace local_ws;
    GmresWorkspace& ws = workspace ? *workspace : local_ws;
    ws.ensure(n, m);

    Eigen::MatrixXd& V = ws.V;
    Eigen::MatrixXd& Z = ws.Z;
    Eigen::MatrixXd& H = ws.H;
    Eigen::VectorXd& cs = ws.cs;
    Eigen::VectorXd& sn = ws.sn;
    Eigen::VectorXd& g = ws.g;
    Eigen::VectorXd& h_tmp = ws.h_tmp;
    Eigen::VectorXd& h_corr = ws.h_corr;
    Eigen::VectorXd& y_vec = ws.y_vec;
    Eigen::VectorXd& r = ws.r;
    Eigen::VectorXd& z = ws.z;
    Eigen::VectorXd& w = ws.w;
    Eigen::VectorXd& trial_delta = ws.trial_delta;
    Eigen::VectorXd& ax = ws.ax;
    Eigen::VectorXd& next_r = ws.next_r;

    fast_scale_copy_finite(r.data(), rhs.data(), 1., n_sz, pool);
    double r_norm = rhs_norm;
    int total_steps = 0;
    bool can_rebuild = factor_is_reused;

    auto try_rebuild = [&](std::uint8_t reason) -> bool {
        if (!can_rebuild) return false;
        can_rebuild = false;
        rebuild_precond();
        out.rebuilt_in_step = true;
        out.rebuild_reason = reason;
        // Recompute exact defect for the fresh Arnoldi cycle.
        apply_a(out.delta, ax);
        if (!fast_all_finite(ax.data(), n_sz, pool)) {
            throw std::domain_error("nonfinite coupled model-h operator product");
        }
        fast_sub(r.data(), rhs.data(), ax.data(), n_sz, pool);
        r_norm = fast_norm(r, pool);
        if (!std::isfinite(r_norm)) {
            throw std::domain_error("nonfinite coupled model-h recomputed defect");
        }
        return true;
    };

    bool use_fgmres = false;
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
        cs.setZero();
        sn.setZero();
        g.setZero();
        g[0] = r_norm;
        if (!fast_scale_copy_finite(V.col(0).data(), r.data(), 1. / r_norm, n_sz, pool)) {
            throw std::domain_error("nonfinite coupled model-h Arnoldi initial vector");
        }

        int k = 0;
        for (; k < cycle_limit; ++k) {
            apply_precond(V.col(k).data(), z);
            if (!fast_all_finite(z.data(), n_sz, pool)) {
                // Non-finite preconditioner back-substitution always fails at once.
                throw std::domain_error("nonfinite coupled model-h preconditioner solve");
            }
            if (use_fgmres) {
                if (pool && pool->thread_count() > 1 && n >= 32768) {
                    double* zk = Z.col(k).data();
                    const double* zp = z.data();
                    pool->parallel_for(0, n_sz, 8192, [&](std::size_t lo, std::size_t hi) {
                        std::copy_n(zp + lo, hi - lo, zk + lo);
                    });
                } else {
                    Z.col(k) = z;
                }
            }
            apply_a(z, w);

            // Classical Gram-Schmidt (BLAS-2 GEMV) with conditional DGKS re-orthogonalization.
            bool w_finite = true;
            const double w_norm_before = fast_norm_checked(w, w_finite, pool);
            if (!w_finite) {
                throw std::domain_error("nonfinite coupled model-h matrix-vector product");
            }
            if (!std::isfinite(w_norm_before)) {
                throw std::domain_error("nonfinite coupled model-h Arnoldi norm");
            }
            double h_next = arnoldi_project(V, k + 1, w, h_tmp, pool);
            H.col(k).head(k + 1) = h_tmp.head(k + 1);
            if (!std::isfinite(h_next)) {
                throw std::domain_error("nonfinite coupled model-h Arnoldi norm");
            }
            if (h_next < 0.7 * w_norm_before) {
                h_next = arnoldi_project(V, k + 1, w, h_corr, pool);
                H.col(k).head(k + 1).noalias() += h_corr.head(k + 1);
                if (!std::isfinite(h_next)) {
                    throw std::domain_error("nonfinite coupled model-h Arnoldi norm");
                }
            }

            H(k + 1, k) = h_next;
            if (h_next > 0.) {
                if (!fast_scale_copy_finite(V.col(k + 1).data(), w.data(), 1. / h_next, n_sz, pool)) {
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

        // Standard right-preconditioned GMRES update (zero Z storage overhead),
        // or Flexible GMRES update z = Z(:, 0:k) * y when mixed-precision
        // preconditioner nonlinearity caused a right-GMRES stagnation retry.
        if (use_fgmres) {
            if (pool && pool->thread_count() > 1 && n >= 16384) {
                pool->parallel_for(0, static_cast<std::size_t>(n), 4096, [&](std::size_t lo, std::size_t hi) {
                    const Eigen::Index len = static_cast<Eigen::Index>(hi - lo);
                    const Eigen::Index off = static_cast<Eigen::Index>(lo);
                    z.segment(off, len).noalias() = Z.block(off, 0, len, k) * y_vec.head(k);
                });
            } else {
                z.noalias() = Z.leftCols(k) * y_vec.head(k);
            }
            if (!fast_all_finite(z.data(), n_sz, pool)) {
                throw std::domain_error("nonfinite coupled model-h Krylov combination");
            }
        } else {
            if (pool && pool->thread_count() > 1 && n >= 16384) {
                pool->parallel_for(0, static_cast<std::size_t>(n), 4096, [&](std::size_t lo, std::size_t hi) {
                    const Eigen::Index len = static_cast<Eigen::Index>(hi - lo);
                    const Eigen::Index off = static_cast<Eigen::Index>(lo);
                    w.segment(off, len).noalias() = V.block(off, 0, len, k) * y_vec.head(k);
                });
            } else {
                w.noalias() = V.leftCols(k) * y_vec.head(k);
            }
            if (!fast_all_finite(w.data(), n_sz, pool)) {
                throw std::domain_error("nonfinite coupled model-h Krylov combination");
            }
            apply_precond(w.data(), z);
            if (!fast_all_finite(z.data(), n_sz, pool)) {
                throw std::domain_error("nonfinite coupled model-h preconditioner update");
            }
        }

        fast_add(trial_delta.data(), out.delta.data(), z.data(), n_sz, pool);
        if (!fast_all_finite(trial_delta.data(), n_sz, pool)) {
            throw std::domain_error("nonfinite coupled model-h direction update");
        }
        apply_a(trial_delta, ax);
        if (!fast_all_finite(ax.data(), n_sz, pool)) {
            throw std::domain_error("nonfinite coupled model-h true residual product");
        }
        fast_sub(next_r.data(), rhs.data(), ax.data(), n_sz, pool);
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
            // If mixed-precision preconditioner broke right-GMRES linearity on a
            // high-condition-number cycle, switch lazily to exact float64 FGMRES.
            if (!use_fgmres && total_steps < policy.max_krylov) {
                use_fgmres = true;
                ws.ensure(n, m, true);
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

}  // namespace tpmshx::model_h_coupled
