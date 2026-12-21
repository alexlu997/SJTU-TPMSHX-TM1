#pragma once

#include "tpmshx/pressure_candidate.hpp"
#include "tpmshx/thread_pool.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace tpmshx::pressure_gmg {

// Parallel anisotropic semi-coarsened structured 3D Galerkin Multigrid + PCG
// for symmetric positive definite 7-point SIMPLE pressure-correction systems.
// Outer PCG and fine-level SpMV stay in exact double precision (float64) while
// the normalized GMG preconditioner hierarchy runs in single precision (float32)
// to halve DRAM bandwidth without affecting the converged float64 solution.
class StructuredPressureGmg {
public:
    struct DoubleLevel {
        std::size_t nx = 0, ny = 0, nz = 0;
        std::size_t n = 0, sx = 0, sy = 0;
        std::vector<double> diag, inv_diag;
        std::vector<double> cx, cy, cz;
        std::vector<unsigned char> pin;

        std::size_t bytes() const noexcept {
            return (diag.size() + inv_diag.size() + cx.size() + cy.size() + cz.size()) * sizeof(double)
                   + pin.size();
        }
    };

    struct FloatLevel {
        std::size_t nx = 0, ny = 0, nz = 0;
        std::size_t n = 0, sx = 0, sy = 0;
        std::array<std::size_t, 3> coarsen{1, 1, 1};
        std::vector<float> diag, inv_diag;
        std::vector<float> cx, cy, cz;
        std::vector<unsigned char> pin;
        std::vector<float> x, rhs, x2, rhs2, k_v, k_w;

        std::size_t bytes() const noexcept {
            return (diag.size() + inv_diag.size() + cx.size() + cy.size() + cz.size()
                    + x.size() + rhs.size() + x2.size() + rhs2.size()
                    + k_v.size() + k_w.size()) * sizeof(float)
                   + pin.size();
        }
    };

    bool build(const PressureSystem& a, std::size_t nx, std::size_t ny, std::size_t nz,
               ThreadPool& pool) {
        const std::size_t n = nx * ny * nz;
        if (n == 0 || a.rhs.size() != n) return false;
        levels_.clear();
        coarse_ldlt_ready_ = false;
        nx_ = nx; ny_ = ny; nz_ = nz;

        if (!extract_fine(a, nx, ny, nz, fine_build_, pool, true)) return false;
        return build_hierarchy_from_fine_build(pool);
    }

    bool build_structured(const StructuredPressure3D& s, ThreadPool& pool) {
        const std::size_t n = s.nx * s.ny * s.nz;
        if (n == 0 || s.diag.size() != n || s.rhs.size() != n || s.pin_mask.size() != n) return false;
        levels_.clear();
        coarse_ldlt_ready_ = false;
        nx_ = s.nx; ny_ = s.ny; nz_ = s.nz;
        fine_build_.nx = s.nx; fine_build_.ny = s.ny; fine_build_.nz = s.nz;
        fine_build_.n = n; fine_build_.sx = s.ny * s.nz; fine_build_.sy = s.nz;
        fine_build_.diag = s.diag;
        fine_build_.inv_diag = s.inv_diag;
        fine_build_.cx = s.cx;
        fine_build_.cy = s.cy;
        fine_build_.cz = s.cz;
        fine_build_.pin = s.pin_mask;
        return build_hierarchy_from_fine_build(pool);
    }

    PressureSystem export_fine_build_csr() const {
        PressureSystem out;
        const std::size_t nx = fine_build_.nx, ny = fine_build_.ny, nz = fine_build_.nz;
        const std::size_t n = fine_build_.n, sx = fine_build_.sx, sy = fine_build_.sy;
        out.row_offsets.resize(n + 1);
        out.rhs.assign(n, 0.);
        out.pin_mask = fine_build_.pin;
        out.columns.reserve(n * 7);
        out.values.reserve(n * 7);
        for (std::size_t i = 0; i < nx; ++i) {
            for (std::size_t j = 0; j < ny; ++j) {
                const std::size_t base = (i * ny + j) * sy;
                for (std::size_t k = 0; k < nz; ++k) {
                    const std::size_t p = base + k;
                    out.row_offsets[p] = static_cast<int>(out.columns.size());
                    if (fine_build_.pin[p]) {
                        out.columns.push_back(static_cast<int>(p));
                        out.values.push_back(1.);
                        continue;
                    }
                    if (i > 0 && !fine_build_.pin[p - sx] && fine_build_.cx[p - sx] > 0.) {
                        out.columns.push_back(static_cast<int>(p - sx));
                        out.values.push_back(-fine_build_.cx[p - sx]);
                    }
                    if (j > 0 && !fine_build_.pin[p - sy] && fine_build_.cy[p - sy] > 0.) {
                        out.columns.push_back(static_cast<int>(p - sy));
                        out.values.push_back(-fine_build_.cy[p - sy]);
                    }
                    if (k > 0 && !fine_build_.pin[p - 1] && fine_build_.cz[p - 1] > 0.) {
                        out.columns.push_back(static_cast<int>(p - 1));
                        out.values.push_back(-fine_build_.cz[p - 1]);
                    }
                    out.columns.push_back(static_cast<int>(p));
                    out.values.push_back(fine_build_.diag[p]);
                    if (k + 1 < nz && !fine_build_.pin[p + 1] && fine_build_.cz[p] > 0.) {
                        out.columns.push_back(static_cast<int>(p + 1));
                        out.values.push_back(-fine_build_.cz[p]);
                    }
                    if (j + 1 < ny && !fine_build_.pin[p + sy] && fine_build_.cy[p] > 0.) {
                        out.columns.push_back(static_cast<int>(p + sy));
                        out.values.push_back(-fine_build_.cy[p]);
                    }
                    if (i + 1 < nx && !fine_build_.pin[p + sx] && fine_build_.cx[p] > 0.) {
                        out.columns.push_back(static_cast<int>(p + sx));
                        out.values.push_back(-fine_build_.cx[p]);
                    }
                }
            }
        }
        out.row_offsets[n] = static_cast<int>(out.columns.size());
        return out;
    }

private:
    bool build_hierarchy_from_fine_build(ThreadPool& pool) {
        const std::size_t nx = nx_, ny = ny_, nz = nz_, n = nx * ny * nz;

        // Normalize fine-level operator into float32 range [O(1e-8)..1.0] so
        // physical conductances of any magnitude (1e-14..1e+12) never underflow
        // or overflow single precision inside the preconditioner.
        const double max_d = pool.parallel_reduce(
            0, n, 8192, 0.,
            [&](std::size_t lo, std::size_t hi) {
                double m = 0.;
                for (std::size_t p = lo; p < hi; ++p) {
                    if (!fine_build_.pin[p]) m = std::max(m, fine_build_.diag[p]);
                }
                return m;
            },
            [](double u, double v) { return std::max(u, v); });
        if (!(max_d > 0.) || !std::isfinite(max_d)) return false;
        gmg_scale_ = max_d;
        const double inv_scale = 1. / gmg_scale_;

        FloatLevel fine_f;
        fine_f.nx = nx; fine_f.ny = ny; fine_f.nz = nz;
        fine_f.n = n; fine_f.sx = ny * nz; fine_f.sy = nz;
        fine_f.diag.resize(n);
        fine_f.inv_diag.resize(n);
        fine_f.cx.resize(n);
        fine_f.cy.resize(n);
        fine_f.cz.resize(n);
        fine_f.pin = fine_build_.pin;
        fine_f.x.resize(n);
        fine_f.rhs.resize(n);
        pool.parallel_for(0, n, 8192, [&](std::size_t lo, std::size_t hi) {
            for (std::size_t p = lo; p < hi; ++p) {
                if (fine_build_.pin[p]) {
                    fine_f.diag[p] = 1.f;
                    fine_f.inv_diag[p] = 0.f;
                    fine_f.cx[p] = 0.f;
                    fine_f.cy[p] = 0.f;
                    fine_f.cz[p] = 0.f;
                } else {
                    const float d = static_cast<float>(fine_build_.diag[p] * inv_scale);
                    fine_f.diag[p] = d > 1e-30f ? d : 1e-30f;
                    fine_f.inv_diag[p] = 1.f / fine_f.diag[p];
                    fine_f.cx[p] = static_cast<float>(fine_build_.cx[p] * inv_scale);
                    fine_f.cy[p] = static_cast<float>(fine_build_.cy[p] * inv_scale);
                    fine_f.cz[p] = static_cast<float>(fine_build_.cz[p] * inv_scale);
                }
            }
        });
        levels_.push_back(std::move(fine_f));

        while (levels_.size() < 20 && levels_.back().n > 256) {
            FloatLevel next;
            if (!coarsen_level(levels_.back(), next, pool)) break;
            if (next.n >= levels_.back().n) break;
            next.x2.resize(next.n);
            next.rhs2.resize(next.n);
            next.k_v.resize(next.n);
            next.k_w.resize(next.n);
            levels_.push_back(std::move(next));
        }

        // Factorize coarsest level in double precision with dense LDLT.
        const auto& c = levels_.back();
        const int nc = static_cast<int>(c.n);
        Eigen::MatrixXd dense = Eigen::MatrixXd::Zero(nc, nc);
        for (std::size_t i = 0; i < c.nx; ++i) {
            for (std::size_t j = 0; j < c.ny; ++j) {
                for (std::size_t k = 0; k < c.nz; ++k) {
                    const std::size_t p = (i * c.ny + j) * c.nz + k;
                    const int pi = static_cast<int>(p);
                    if (c.pin[p]) {
                        dense(pi, pi) = 1.;
                        continue;
                    }
                    dense(pi, pi) = static_cast<double>(c.diag[p]);
                    if (i + 1 < c.nx && !c.pin[p + c.sx] && c.cx[p] > 0.f) {
                        const int q = static_cast<int>(p + c.sx);
                        const double v = -static_cast<double>(c.cx[p]);
                        dense(pi, q) = v;
                        dense(q, pi) = v;
                    }
                    if (j + 1 < c.ny && !c.pin[p + c.sy] && c.cy[p] > 0.f) {
                        const int q = static_cast<int>(p + c.sy);
                        const double v = -static_cast<double>(c.cy[p]);
                        dense(pi, q) = v;
                        dense(q, pi) = v;
                    }
                    if (k + 1 < c.nz && !c.pin[p + 1] && c.cz[p] > 0.f) {
                        const int q = static_cast<int>(p + 1);
                        const double v = -static_cast<double>(c.cz[p]);
                        dense(pi, q) = v;
                        dense(q, pi) = v;
                    }
                }
            }
        }
        coarse_ldlt_.compute(dense);
        if (coarse_ldlt_.info() != Eigen::Success) {
            levels_.clear();
            return false;
        }
        coarse_ldlt_ready_ = true;
        coarse_rhs_.resize(nc);
        coarse_sol_.resize(nc);

        r_buf_.resize(n);
        z_buf_.resize(n);
        p_buf_.resize(n);
        ap_buf_.resize(n);
        p_prev_.resize(n);
        ap_prev_.resize(n);
        return true;
    }

public:
    // Update only the double-precision fine-level operator coefficients (used when
    // reusing the coarse hierarchy across SIMPLE iterations while applying the exact
    // current fine-level matrix A in PCG SpMV).
    bool update_fine_operator(const PressureSystem& a, ThreadPool& pool) {
        if (levels_.empty() || a.rhs.size() != nx_ * ny_ * nz_) return false;
        return extract_fine(a, nx_, ny_, nz_, fine_op_, pool, false);
    }

    struct SolveOutcome {
        bool converged = false;
        std::size_t iterations = 0;
        double absolute_residual = std::numeric_limits<double>::quiet_NaN();
        double relative_residual = std::numeric_limits<double>::quiet_NaN();
        double pin_max_abs = 0.;
        std::vector<double> x;
    };

    // Solve A * x = b using Parallel float64 Flexible CG (Notay FCG(2))
    // preconditioned by float32 algebraic K-cycle Galerkin GMG.
    SolveOutcome solve_pcg(const PressureSystem& a, double tol, std::size_t max_iters,
                           ThreadPool& pool, bool use_current_fine_op) {
        const DoubleLevel& fine_a = use_current_fine_op ? fine_op_ : fine_build_;
        return solve_pcg_arrays(fine_a.nx, fine_a.ny, fine_a.nz, fine_a.diag.data(),
                                fine_a.cx.data(), fine_a.cy.data(), fine_a.cz.data(),
                                fine_a.pin.data(), a.rhs, tol, max_iters, pool);
    }

    SolveOutcome solve_pcg_structured(const StructuredPressure3D& s, double tol,
                                      std::size_t max_iters, ThreadPool& pool) {
        return solve_pcg_arrays(s.nx, s.ny, s.nz, s.diag.data(),
                                s.cx.data(), s.cy.data(), s.cz.data(),
                                s.pin_mask.data(), s.rhs, tol, max_iters, pool);
    }

private:
    SolveOutcome solve_pcg_arrays(std::size_t nx, std::size_t ny, std::size_t nz,
                                  const double* dp, const double* cx, const double* cy,
                                  const double* cz, const unsigned char* pin,
                                  const std::vector<double>& rhs, double tol,
                                  std::size_t max_iters, ThreadPool& pool) {
        SolveOutcome out;
        const std::size_t n = nx * ny * nz;
        out.x.assign(n, 0.);

        const double b_norm_sq = dot(rhs, rhs, pool);
        if (!std::isfinite(b_norm_sq)) return out;
        if (b_norm_sq == 0.) {
            out.converged = true;
            out.absolute_residual = 0.;
            out.relative_residual = 0.;
            out.pin_max_abs = 0.;
            return out;
        }
        const double b_norm = std::sqrt(b_norm_sq);
        const double atol_sq = (tol * b_norm) * (tol * b_norm);

        pool.parallel_for(0, n, 4096, [&](std::size_t lo, std::size_t hi) {
            for (std::size_t p = lo; p < hi; ++p) {
                r_buf_[p] = pin[p] ? 0. : rhs[p];
            }
        });

        apply_gmg(r_buf_, z_buf_, b_norm, pool);
        double rp_cur = dot(r_buf_, z_buf_, pool);
        if (!std::isfinite(rp_cur) || rp_cur <= 0.) return out;

        pool.parallel_for(0, n, 4096, [&](std::size_t lo, std::size_t hi) {
            std::copy_n(z_buf_.data() + lo, hi - lo, p_buf_.data() + lo);
        });

        double pAp_prev = 0.;
        bool has_prev = false;

        for (std::size_t it = 1; it <= max_iters; ++it) {
            spmv_raw(nx, ny, nz, dp, cx, cy, cz, pin, p_buf_, ap_buf_, pool);
            const double pAp = dot(p_buf_, ap_buf_, pool);
            if (!std::isfinite(pAp) || pAp <= 0.) {
                out.iterations = it;
                return out;
            }
            const double alpha = rp_cur / pAp;
            if (!std::isfinite(alpha)) {
                out.iterations = it;
                return out;
            }

            const double r_sq = pool.parallel_reduce(
                0, n, 4096, 0.,
                [&](std::size_t lo, std::size_t hi) {
                    double acc = 0.;
                    double* xp = out.x.data();
                    double* rp = r_buf_.data();
                    const double* pp = p_buf_.data();
                    const double* app = ap_buf_.data();
                    for (std::size_t p = lo; p < hi; ++p) {
                        xp[p] += alpha * pp[p];
                        const double rn = rp[p] - alpha * app[p];
                        rp[p] = rn;
                        acc += rn * rn;
                    }
                    return acc;
                },
                [](double u, double v) { return u + v; });

            out.iterations = it;
            if (!std::isfinite(r_sq)) return out;
            const double r_norm = std::sqrt(r_sq);
            if (r_sq <= atol_sq) {
                // Verify exact residual against A*x - b on the structured float64 stencil
                // (prevents any floating-point drift from recursive r updates and avoids a
                // second CSR audit pass in PressureCandidate).
                spmv_raw(nx, ny, nz, dp, cx, cy, cz, pin, out.x, ap_buf_, pool);
                struct AuditAcc { double res_sq = 0., pin_max = 0.; int bad = 0; };
                const AuditAcc aud = pool.parallel_reduce(
                    0, n, 4096, AuditAcc{},
                    [&](std::size_t lo, std::size_t hi) {
                        AuditAcc loc;
                        const double* xp = out.x.data();
                        const double* axp = ap_buf_.data();
                        const double* bp = rhs.data();
                        for (std::size_t p = lo; p < hi; ++p) {
                            const double xv = xp[p];
                            if (!std::isfinite(xv)) { loc.bad = 1; return loc; }
                            if (pin[p]) {
                                loc.pin_max = std::max(loc.pin_max, std::abs(xv));
                                const double d = xv - bp[p];
                                loc.res_sq += d * d;
                            } else {
                                const double d = axp[p] - bp[p];
                                loc.res_sq += d * d;
                            }
                        }
                        return loc;
                    },
                    [](const AuditAcc& u, const AuditAcc& v) {
                        return AuditAcc{u.res_sq + v.res_sq, std::max(u.pin_max, v.pin_max), u.bad | v.bad};
                    });
                if (aud.bad || !std::isfinite(aud.res_sq)) return out;
                out.absolute_residual = std::sqrt(aud.res_sq);
                out.relative_residual = out.absolute_residual / b_norm;
                out.pin_max_abs = aud.pin_max;
                if (out.relative_residual <= tol) {
                    out.converged = true;
                    return out;
                }
                // Rare floating-point drift: refresh exact residual and restart FCG.
                pool.parallel_for(0, n, 4096, [&](std::size_t lo, std::size_t hi) {
                    for (std::size_t p = lo; p < hi; ++p) {
                        r_buf_[p] = pin[p] ? 0. : rhs[p] - ap_buf_[p];
                    }
                });
                apply_gmg(r_buf_, z_buf_, std::max(out.absolute_residual, 1e-300), pool);
                rp_cur = dot(r_buf_, z_buf_, pool);
                if (!std::isfinite(rp_cur) || rp_cur <= 0.) return out;
                pool.parallel_for(0, n, 4096, [&](std::size_t lo, std::size_t hi) {
                    std::copy_n(z_buf_.data() + lo, hi - lo, p_buf_.data() + lo);
                });
                has_prev = false;
                continue;
            }

            apply_gmg(r_buf_, z_buf_, std::max(r_norm, 1e-300), pool);

            // FCG(2) orthogonalization of z_new against p_buf_ and p_prev_ in A-inner product.
            struct OrthoDots { double z_ap = 0., z_ap_prev = 0., r_z = 0.; };
            const OrthoDots od = pool.parallel_reduce(
                0, n, 4096, OrthoDots{},
                [&](std::size_t lo, std::size_t hi) {
                    OrthoDots loc;
                    const double* zp = z_buf_.data();
                    const double* rp = r_buf_.data();
                    const double* app = ap_buf_.data();
                    const double* app2 = has_prev ? ap_prev_.data() : nullptr;
                    for (std::size_t p = lo; p < hi; ++p) {
                        const double zv = zp[p];
                        loc.r_z += rp[p] * zv;
                        loc.z_ap += zv * app[p];
                        if (app2) loc.z_ap_prev += zv * app2[p];
                    }
                    return loc;
                },
                [](const OrthoDots& u, const OrthoDots& v) {
                    return OrthoDots{u.z_ap + v.z_ap, u.z_ap_prev + v.z_ap_prev, u.r_z + v.r_z};
                });
            if (!std::isfinite(od.r_z) || od.r_z <= 0.) return out;
            const double b1 = -od.z_ap / pAp;
            const double b2 = (has_prev && pAp_prev > 0.) ? (-od.z_ap_prev / pAp_prev) : 0.;
            if (!std::isfinite(b1) || !std::isfinite(b2)) return out;

            // Rotate p_buf_ -> p_prev_, ap_buf_ -> ap_prev_, build new p_buf_.
            p_prev_.swap(p_buf_);
            ap_prev_.swap(ap_buf_);
            pAp_prev = pAp;

            const double rp_next = pool.parallel_reduce(
                0, n, 4096, 0.,
                [&](std::size_t lo, std::size_t hi) {
                    double acc = 0.;
                    double* pp = p_buf_.data();
                    const double* zp = z_buf_.data();
                    const double* p1 = p_prev_.data();
                    const double* rp = r_buf_.data();
                    if (has_prev) {
                        for (std::size_t p = lo; p < hi; ++p) {
                            const double pn = zp[p] + b1 * p1[p] + b2 * pp[p];
                            pp[p] = pn;
                            acc += rp[p] * pn;
                        }
                    } else {
                        for (std::size_t p = lo; p < hi; ++p) {
                            const double pn = zp[p] + b1 * p1[p];
                            pp[p] = pn;
                            acc += rp[p] * pn;
                        }
                    }
                    return acc;
                },
                [](double u, double v) { return u + v; });
            has_prev = true;
            if (!std::isfinite(rp_next) || rp_next <= 0.) {
                pool.parallel_for(0, n, 4096, [&](std::size_t lo, std::size_t hi) {
                    std::copy_n(z_buf_.data() + lo, hi - lo, p_buf_.data() + lo);
                });
                rp_cur = od.r_z;
                has_prev = false;
            } else {
                rp_cur = rp_next;
            }
        }
        return out;
    }

public:

    std::size_t bytes() const noexcept {
        std::size_t total = fine_build_.bytes();
        for (const auto& lv : levels_) total += lv.bytes();
        total += (r_buf_.size() + z_buf_.size() + p_buf_.size() + ap_buf_.size()
                  + p_prev_.size() + ap_prev_.size()) * sizeof(double);
        if (coarse_ldlt_ready_) {
            total += static_cast<std::size_t>(coarse_ldlt_.matrixLDLT().size()) * sizeof(double);
        }
        return total;
    }

    bool valid() const noexcept { return coarse_ldlt_ready_ && !levels_.empty(); }

    void clear() {
        levels_.clear();
        coarse_ldlt_ready_ = false;
    }

private:
    static bool extract_fine(const PressureSystem& a, std::size_t nx, std::size_t ny,
                             std::size_t nz, DoubleLevel& lv, ThreadPool& pool,
                             bool check_sym) {
        const std::size_t n = nx * ny * nz;
        const std::size_t sx = ny * nz, sy = nz;
        lv.nx = nx; lv.ny = ny; lv.nz = nz;
        lv.n = n; lv.sx = sx; lv.sy = sy;
        if (lv.diag.size() != n) lv.diag.resize(n);
        if (lv.inv_diag.size() != n) lv.inv_diag.resize(n);
        if (lv.cx.size() != n) lv.cx.resize(n);
        if (lv.cy.size() != n) lv.cy.resize(n);
        if (lv.cz.size() != n) lv.cz.resize(n);
        if (lv.pin.size() != n) lv.pin.resize(n);

        const int* roff = a.row_offsets.data();
        const int* cols = a.columns.data();
        const double* vals = a.values.data();
        const unsigned char* pin = a.pin_mask.data();
        const int isx = static_cast<int>(sx), isy = static_cast<int>(sy);

        auto run_extract = [&](std::size_t i_lo, std::size_t i_hi) -> int {
            for (std::size_t i = i_lo; i < i_hi; ++i) {
                for (std::size_t j = 0; j < ny; ++j) {
                    const std::size_t row_base = (i * ny + j) * sy;
                    for (std::size_t k = 0; k < nz; ++k) {
                        const std::size_t p = row_base + k;
                        lv.pin[p] = pin[p];
                        if (pin[p]) {
                            lv.diag[p] = 1.;
                            lv.inv_diag[p] = 0.;
                            lv.cx[p] = 0.;
                            lv.cy[p] = 0.;
                            lv.cz[p] = 0.;
                            continue;
                        }
                        const int pi = static_cast<int>(p);
                        double d = 0., ce = 0., cn = 0., ct = 0.;
                        for (int idx = roff[p]; idx < roff[p + 1]; ++idx) {
                            const int col = cols[idx];
                            const double val = vals[idx];
                            if (col == pi) {
                                d = val;
                            } else if (col == pi + isx && i + 1 < nx) {
                                if (!pin[p + sx]) {
                                    if (val > 0.) return 0;
                                    ce = -val;
                                }
                            } else if (col == pi + isy && j + 1 < ny) {
                                if (!pin[p + sy]) {
                                    if (val > 0.) return 0;
                                    cn = -val;
                                }
                            } else if (col == pi + 1 && k + 1 < nz) {
                                if (!pin[p + 1]) {
                                    if (val > 0.) return 0;
                                    ct = -val;
                                }
                            } else if ((col == pi - isx && i > 0)
                                    || (col == pi - isy && j > 0)
                                    || (col == pi - 1 && k > 0)) {
                                if (!pin[static_cast<std::size_t>(col)] && val > 0.) return 0;
                            } else if (val != 0.) {
                                return 0;
                            }
                        }
                        if (!(d > 0.)) return 0;
                        lv.diag[p] = d;
                        lv.inv_diag[p] = 1. / d;
                        lv.cx[p] = ce;
                        lv.cy[p] = cn;
                        lv.cz[p] = ct;
                    }
                }
            }
            return 1;
        };
        const int ok_extract = (pool.thread_count() > 1 && n >= 16384)
            ? pool.parallel_reduce(0, nx, 2, 1, run_extract, [](int u, int v) { return u && v ? 1 : 0; })
            : run_extract(0, nx);

        if (!ok_extract) return false;
        if (!check_sym) return true;

        auto run_sym = [&](std::size_t i_lo, std::size_t i_hi) -> int {
            for (std::size_t i = i_lo; i < i_hi; ++i) {
                for (std::size_t j = 0; j < ny; ++j) {
                    const std::size_t row_base = (i * ny + j) * sy;
                    for (std::size_t k = 0; k < nz; ++k) {
                        const std::size_t p = row_base + k;
                        if (pin[p]) continue;
                        const int pi = static_cast<int>(p);
                        for (int idx = roff[p]; idx < roff[p + 1]; ++idx) {
                            const int col = cols[idx];
                            if (col >= pi) break;
                            if (pin[static_cast<std::size_t>(col)]) continue;
                            const double c_lo = -vals[idx];
                            double c_hi = 0.;
                            if (col == pi - isx) c_hi = lv.cx[p - sx];
                            else if (col == pi - isy) c_hi = lv.cy[p - sy];
                            else if (col == pi - 1) c_hi = lv.cz[p - 1];
                            else return 0;
                            if (std::abs(c_lo - c_hi) > 1e-12 * std::max({std::abs(c_lo), std::abs(c_hi), 1.})) {
                                return 0;
                            }
                        }
                    }
                }
            }
            return 1;
        };
        const int ok_sym = (pool.thread_count() > 1 && n >= 16384)
            ? pool.parallel_reduce(0, nx, 2, 1, run_sym, [](int u, int v) { return u && v ? 1 : 0; })
            : run_sym(0, nx);

        return ok_sym != 0;
    }

    static bool coarsen_level(FloatLevel& fine, FloatLevel& coarse, ThreadPool& pool) {
        struct Means { double sx = 0., sy = 0., sz = 0.; std::size_t nx = 0, ny = 0, nz = 0; };
        const Means m = pool.parallel_reduce(
            0, fine.nx, 4, Means{},
            [&](std::size_t i_lo, std::size_t i_hi) {
                Means loc;
                for (std::size_t i = i_lo; i < i_hi; ++i) {
                    for (std::size_t j = 0; j < fine.ny; ++j) {
                        const std::size_t base = (i * fine.ny + j) * fine.sy;
                        for (std::size_t k = 0; k < fine.nz; ++k) {
                            const std::size_t p = base + k;
                            if (fine.pin[p]) continue;
                            if (i + 1 < fine.nx && !fine.pin[p + fine.sx]) { loc.sx += static_cast<double>(fine.cx[p]); ++loc.nx; }
                            if (j + 1 < fine.ny && !fine.pin[p + fine.sy]) { loc.sy += static_cast<double>(fine.cy[p]); ++loc.ny; }
                            if (k + 1 < fine.nz && !fine.pin[p + 1]) { loc.sz += static_cast<double>(fine.cz[p]); ++loc.nz; }
                        }
                    }
                }
                return loc;
            },
            [](const Means& a, const Means& b) {
                return Means{a.sx + b.sx, a.sy + b.sy, a.sz + b.sz, a.nx + b.nx, a.ny + b.ny, a.nz + b.nz};
            });

        const double mx = (fine.nx >= 2 && m.nx > 0) ? m.sx / static_cast<double>(m.nx) : 0.;
        const double my = (fine.ny >= 2 && m.ny > 0) ? m.sy / static_cast<double>(m.ny) : 0.;
        const double mz = (fine.nz >= 2 && m.nz > 0) ? m.sz / static_cast<double>(m.nz) : 0.;
        const double mmax = std::max({mx, my, mz});
        if (!(mmax > 0.)) return false;

        std::array<std::size_t, 3> cf{
            (fine.nx >= 2 && mx >= 0.12 * mmax) ? 2U : 1U,
            (fine.ny >= 2 && my >= 0.12 * mmax) ? 2U : 1U,
            (fine.nz >= 2 && mz >= 0.12 * mmax) ? 2U : 1U
        };
        if (cf[0] == 1 && cf[1] == 1 && cf[2] == 1) {
            if (mx >= my && mx >= mz && fine.nx >= 2) cf[0] = 2;
            else if (my >= mz && fine.ny >= 2) cf[1] = 2;
            else if (fine.nz >= 2) cf[2] = 2;
            else return false;
        }
        fine.coarsen = cf;

        const std::size_t cnx = (fine.nx + cf[0] - 1) / cf[0];
        const std::size_t cny = (fine.ny + cf[1] - 1) / cf[1];
        const std::size_t cnz = (fine.nz + cf[2] - 1) / cf[2];
        const std::size_t cn = cnx * cny * cnz;

        coarse.nx = cnx; coarse.ny = cny; coarse.nz = cnz;
        coarse.n = cn; coarse.sx = cny * cnz; coarse.sy = cnz;
        coarse.diag.assign(cn, 0.f);
        coarse.inv_diag.assign(cn, 0.f);
        coarse.cx.assign(cn, 0.f);
        coarse.cy.assign(cn, 0.f);
        coarse.cz.assign(cn, 0.f);
        coarse.pin.assign(cn, 0);
        coarse.x.resize(cn);
        coarse.rhs.resize(cn);

        std::vector<double> excess(cn, 0.);

        pool.parallel_for(0, cnx, 2, [&](std::size_t I_lo, std::size_t I_hi) {
            for (std::size_t I = I_lo; I < I_hi; ++I) {
                const std::size_t i0 = I * cf[0];
                const std::size_t i1 = std::min(i0 + cf[0], fine.nx);
                for (std::size_t J = 0; J < cny; ++J) {
                    const std::size_t j0 = J * cf[1];
                    const std::size_t j1 = std::min(j0 + cf[1], fine.ny);
                    const std::size_t c_base = (I * cny + J) * cnz;
                    for (std::size_t K = 0; K < cnz; ++K) {
                        const std::size_t k0 = K * cf[2];
                        const std::size_t k1 = std::min(k0 + cf[2], fine.nz);
                        const std::size_t P = c_base + K;

                        bool any_active = false;
                        double ex = 0., c_e = 0., c_n = 0., c_t = 0.;
                        for (std::size_t i = i0; i < i1; ++i) {
                            for (std::size_t j = j0; j < j1; ++j) {
                                const std::size_t f_base = (i * fine.ny + j) * fine.sy;
                                for (std::size_t k = k0; k < k1; ++k) {
                                    const std::size_t p = f_base + k;
                                    if (fine.pin[p]) continue;
                                    any_active = true;
                                    double sum_nb = 0.;
                                    if (i > 0) sum_nb += static_cast<double>(fine.cx[p - fine.sx]);
                                    if (i + 1 < fine.nx) sum_nb += static_cast<double>(fine.cx[p]);
                                    if (j > 0) sum_nb += static_cast<double>(fine.cy[p - fine.sy]);
                                    if (j + 1 < fine.ny) sum_nb += static_cast<double>(fine.cy[p]);
                                    if (k > 0) sum_nb += static_cast<double>(fine.cz[p - 1]);
                                    if (k + 1 < fine.nz) sum_nb += static_cast<double>(fine.cz[p]);
                                    ex += std::max(0., static_cast<double>(fine.diag[p]) - sum_nb);
                                    if (i + 1 == i1 && i + 1 < fine.nx) c_e += static_cast<double>(fine.cx[p]);
                                    if (j + 1 == j1 && j + 1 < fine.ny) c_n += static_cast<double>(fine.cy[p]);
                                    if (k + 1 == k1 && k + 1 < fine.nz) c_t += static_cast<double>(fine.cz[p]);
                                }
                            }
                        }
                        if (!any_active) {
                            coarse.pin[P] = 1;
                            coarse.diag[P] = 1.f;
                            coarse.inv_diag[P] = 0.f;
                        } else {
                            excess[P] = ex;
                            coarse.cx[P] = static_cast<float>(c_e);
                            coarse.cy[P] = static_cast<float>(c_n);
                            coarse.cz[P] = static_cast<float>(c_t);
                        }
                    }
                }
            }
        });

        pool.parallel_for(0, cnx, 2, [&](std::size_t I_lo, std::size_t I_hi) {
            for (std::size_t I = I_lo; I < I_hi; ++I) {
                for (std::size_t J = 0; J < cny; ++J) {
                    const std::size_t c_base = (I * cny + J) * cnz;
                    for (std::size_t K = 0; K < cnz; ++K) {
                        const std::size_t P = c_base + K;
                        if (coarse.pin[P]) continue;
                        if (I + 1 < cnx && coarse.pin[P + coarse.sx]) coarse.cx[P] = 0.f;
                        if (J + 1 < cny && coarse.pin[P + coarse.sy]) coarse.cy[P] = 0.f;
                        if (K + 1 < cnz && coarse.pin[P + 1]) coarse.cz[P] = 0.f;
                        const double w = (I > 0 && !coarse.pin[P - coarse.sx]) ? static_cast<double>(coarse.cx[P - coarse.sx]) : 0.;
                        const double e = (I + 1 < cnx) ? static_cast<double>(coarse.cx[P]) : 0.;
                        const double s = (J > 0 && !coarse.pin[P - coarse.sy]) ? static_cast<double>(coarse.cy[P - coarse.sy]) : 0.;
                        const double n = (J + 1 < cny) ? static_cast<double>(coarse.cy[P]) : 0.;
                        const double b = (K > 0 && !coarse.pin[P - 1]) ? static_cast<double>(coarse.cz[P - 1]) : 0.;
                        const double t = (K + 1 < cnz) ? static_cast<double>(coarse.cz[P]) : 0.;
                        const double d = excess[P] + (w + e) + (s + n) + (b + t);
                        if (d > 1e-30) {
                            coarse.diag[P] = static_cast<float>(d);
                            coarse.inv_diag[P] = static_cast<float>(1. / d);
                        } else {
                            coarse.pin[P] = 1;
                            coarse.diag[P] = 1.f;
                            coarse.inv_diag[P] = 0.f;
                        }
                    }
                }
            }
        });
        return true;
    }

    static double dot(const std::vector<double>& a, const std::vector<double>& b, ThreadPool& pool) {
        const std::size_t n = a.size();
        return pool.parallel_reduce(
            0, n, 8192, 0.,
            [&](std::size_t lo, std::size_t hi) {
                double acc = 0.;
                const double* ap = a.data();
                const double* bp = b.data();
                for (std::size_t p = lo; p < hi; ++p) acc += ap[p] * bp[p];
                return acc;
            },
            [](double u, double v) { return u + v; });
    }

    static void spmv_raw(std::size_t nx, std::size_t ny, std::size_t nz,
                         const double* dp, const double* cx, const double* cy,
                         const double* cz, const unsigned char* pin,
                         const std::vector<double>& x, std::vector<double>& out,
                         ThreadPool& pool) {
        const std::size_t n = nx * ny * nz, sx = ny * nz, sy = nz;
        const double* xp = x.data();
        double* op = out.data();

        auto run_spmv = [&](std::size_t i_lo, std::size_t i_hi) {
            for (std::size_t i = i_lo; i < i_hi; ++i) {
                const bool has_w = i > 0, has_e = i + 1 < nx;
                for (std::size_t j = 0; j < ny; ++j) {
                    const bool has_s = j > 0, has_n = j + 1 < ny;
                    const std::size_t base = (i * ny + j) * sy;
                    // Fast interior k-line when not on the pinned outlet plane (j < ny - 1).
                    if (j + 1 < ny && has_w && has_e && has_s && nz >= 3) {
                        {
                            const std::size_t p = base;
                            op[p] = dp[p] * xp[p] - cx[p - sx] * xp[p - sx] - cx[p] * xp[p + sx]
                                  - cy[p - sy] * xp[p - sy] - cy[p] * xp[p + sy] - cz[p] * xp[p + 1];
                        }
                        for (std::size_t k = 1; k + 1 < nz; ++k) {
                            const std::size_t p = base + k;
                            op[p] = dp[p] * xp[p] - cx[p - sx] * xp[p - sx] - cx[p] * xp[p + sx]
                                  - cy[p - sy] * xp[p - sy] - cy[p] * xp[p + sy]
                                  - cz[p - 1] * xp[p - 1] - cz[p] * xp[p + 1];
                        }
                        {
                            const std::size_t p = base + nz - 1;
                            op[p] = dp[p] * xp[p] - cx[p - sx] * xp[p - sx] - cx[p] * xp[p + sx]
                                  - cy[p - sy] * xp[p - sy] - cy[p] * xp[p + sy] - cz[p - 1] * xp[p - 1];
                        }
                        continue;
                    }
                    for (std::size_t k = 0; k < nz; ++k) {
                        const std::size_t p = base + k;
                        if (pin[p]) { op[p] = 0.; continue; }
                        double sum = dp[p] * xp[p];
                        if (has_w) sum -= cx[p - sx] * xp[p - sx];
                        if (has_e) sum -= cx[p] * xp[p + sx];
                        if (has_s) sum -= cy[p - sy] * xp[p - sy];
                        if (has_n) sum -= cy[p] * xp[p + sy];
                        if (k > 0) sum -= cz[p - 1] * xp[p - 1];
                        if (k + 1 < nz) sum -= cz[p] * xp[p + 1];
                        op[p] = sum;
                    }
                }
            }
        };
        if (pool.thread_count() > 1 && n >= 16384) pool.parallel_for(0, nx, 2, run_spmv);
        else run_spmv(0, nx);
    }

    static void spmv_float(const FloatLevel& lv, const std::vector<float>& x, std::vector<float>& out,
                           ThreadPool& pool) {
        const std::size_t nx = lv.nx, ny = lv.ny, nz = lv.nz, sx = lv.sx, sy = lv.sy;
        const float* xp = x.data();
        float* op = out.data();
        const float* dp = lv.diag.data();
        const float* cx = lv.cx.data();
        const float* cy = lv.cy.data();
        const float* cz = lv.cz.data();
        const unsigned char* pin = lv.pin.data();

        auto run_spmv = [&](std::size_t i_lo, std::size_t i_hi) {
            for (std::size_t i = i_lo; i < i_hi; ++i) {
                const bool has_w = i > 0, has_e = i + 1 < nx;
                for (std::size_t j = 0; j < ny; ++j) {
                    const bool has_s = j > 0, has_n = j + 1 < ny;
                    const std::size_t base = (i * ny + j) * sy;
                    for (std::size_t k = 0; k < nz; ++k) {
                        const std::size_t p = base + k;
                        if (pin[p]) { op[p] = 0.f; continue; }
                        float sum = dp[p] * xp[p];
                        if (has_w) sum -= cx[p - sx] * xp[p - sx];
                        if (has_e) sum -= cx[p] * xp[p + sx];
                        if (has_s) sum -= cy[p - sy] * xp[p - sy];
                        if (has_n) sum -= cy[p] * xp[p + sy];
                        if (k > 0) sum -= cz[p - 1] * xp[p - 1];
                        if (k + 1 < nz) sum -= cz[p] * xp[p + 1];
                        op[p] = sum;
                    }
                }
            }
        };
        if (pool.thread_count() > 1 && lv.n >= 32768) pool.parallel_for(0, nx, 2, run_spmv);
        else run_spmv(0, nx);
    }

    static void smooth_rb_color(const FloatLevel& lv, const std::vector<float>& rhs,
                                std::vector<float>& x, int color, bool zero_x_first,
                                ThreadPool& pool) {
        const std::size_t nx = lv.nx, ny = lv.ny, nz = lv.nz, sx = lv.sx, sy = lv.sy;
        float* xp = x.data();
        const float* bp = rhs.data();
        const float* idp = lv.inv_diag.data();
        const float* cx = lv.cx.data();
        const float* cy = lv.cy.data();
        const float* cz = lv.cz.data();
        const unsigned char* pin = lv.pin.data();
        const bool par = pool.thread_count() > 1 && lv.n >= 32768;

        if (zero_x_first) {
            auto run_z = [&](std::size_t i_lo, std::size_t i_hi) {
                for (std::size_t i = i_lo; i < i_hi; ++i) {
                    for (std::size_t j = 0; j < ny; ++j) {
                        const std::size_t base = (i * ny + j) * sy;
                        const std::size_t k_start = ((i + j) & 1U) == static_cast<std::size_t>(color) ? 0U : 1U;
                        for (std::size_t k = k_start; k < nz; k += 2) {
                            const std::size_t p = base + k;
                            xp[p] = pin[p] ? 0.f : bp[p] * idp[p];
                        }
                    }
                }
            };
            if (par) pool.parallel_for(0, nx, 2, run_z);
            else run_z(0, nx);
            return;
        }

        auto run_gs = [&](std::size_t i_lo, std::size_t i_hi) {
            for (std::size_t i = i_lo; i < i_hi; ++i) {
                const bool has_w = i > 0, has_e = i + 1 < nx;
                for (std::size_t j = 0; j < ny; ++j) {
                    const bool has_s = j > 0, has_n = j + 1 < ny;
                    const std::size_t base = (i * ny + j) * sy;
                    const std::size_t k_start = ((i + j) & 1U) == static_cast<std::size_t>(color) ? 0U : 1U;
                    // Branch-free interior sweep for non-boundary (i, j) lines.
                    if (has_w && has_e && has_s && has_n && nz >= 3) {
                        std::size_t k = k_start;
                        if (k == 0) {
                            const std::size_t p = base;
                            xp[p] = (bp[p] + cx[p - sx] * xp[p - sx] + cx[p] * xp[p + sx]
                                     + cy[p - sy] * xp[p - sy] + cy[p] * xp[p + sy]
                                     + cz[p] * xp[p + 1]) * idp[p];
                            k = 2;
                        }
                        for (; k + 1 < nz; k += 2) {
                            const std::size_t p = base + k;
                            xp[p] = (bp[p] + cx[p - sx] * xp[p - sx] + cx[p] * xp[p + sx]
                                     + cy[p - sy] * xp[p - sy] + cy[p] * xp[p + sy]
                                     + cz[p - 1] * xp[p - 1] + cz[p] * xp[p + 1]) * idp[p];
                        }
                        if (k == nz - 1) {
                            const std::size_t p = base + k;
                            xp[p] = (bp[p] + cx[p - sx] * xp[p - sx] + cx[p] * xp[p + sx]
                                     + cy[p - sy] * xp[p - sy] + cy[p] * xp[p + sy]
                                     + cz[p - 1] * xp[p - 1]) * idp[p];
                        }
                        continue;
                    }
                    for (std::size_t k = k_start; k < nz; k += 2) {
                        const std::size_t p = base + k;
                        if (pin[p]) { xp[p] = 0.f; continue; }
                        float sum = bp[p];
                        if (has_w) sum += cx[p - sx] * xp[p - sx];
                        if (has_e) sum += cx[p] * xp[p + sx];
                        if (has_s) sum += cy[p - sy] * xp[p - sy];
                        if (has_n) sum += cy[p] * xp[p + sy];
                        if (k > 0) sum += cz[p - 1] * xp[p - 1];
                        if (k + 1 < nz) sum += cz[p] * xp[p + 1];
                        xp[p] = sum * idp[p];
                    }
                }
            }
        };
        if (par) pool.parallel_for(0, nx, 2, run_gs);
        else run_gs(0, nx);
    }

    void v_cycle_level(std::size_t idx, const std::vector<float>& rhs, std::vector<float>& x,
                       ThreadPool& pool) {
        auto& lv = levels_[idx];
        if (idx + 1 == levels_.size()) {
            const int nc = static_cast<int>(lv.n);
            for (int i = 0; i < nc; ++i) {
                coarse_rhs_[i] = lv.pin[static_cast<std::size_t>(i)] ? 0. : static_cast<double>(rhs[static_cast<std::size_t>(i)]);
            }
            coarse_sol_.noalias() = coarse_ldlt_.solve(coarse_rhs_);
            for (int i = 0; i < nc; ++i) {
                x[static_cast<std::size_t>(i)] = lv.pin[static_cast<std::size_t>(i)] ? 0.f : static_cast<float>(coarse_sol_[i]);
            }
            return;
        }

        // Pre-smooth (1 RB-GS sweep on every level; K-cycle handles coarse accuracy).
        // On level 0, apply_gmg already fused pack + color-0 zero-start Jacobi into lv.x.
        if (idx > 0) {
            smooth_rb_color(lv, rhs, x, 0, true, pool);
        }
        smooth_rb_color(lv, rhs, x, 1, false, pool);

        auto& coarse = levels_[idx + 1];
        const auto cf = lv.coarsen;
        const std::size_t nx = lv.nx, ny = lv.ny, nz = lv.nz, sx = lv.sx, sy = lv.sy;
        const float* xp = x.data();
        const float* bp = rhs.data();
        const float* dp = lv.diag.data();
        const float* cx = lv.cx.data();
        const float* cy = lv.cy.data();
        const float* cz = lv.cz.data();
        const unsigned char* pin = lv.pin.data();
        const bool par = pool.thread_count() > 1 && lv.n >= 32768;

        // Right after sweeping color 1, every color-1 cell has identically zero
        // residual (b - A*x == 0), so only color-0 cells contribute to restriction.
        auto run_restrict = [&](std::size_t I_lo, std::size_t I_hi) {
            for (std::size_t I = I_lo; I < I_hi; ++I) {
                const std::size_t i0 = I * cf[0];
                const std::size_t i1 = std::min(i0 + cf[0], nx);
                for (std::size_t J = 0; J < coarse.ny; ++J) {
                    const std::size_t j0 = J * cf[1];
                    const std::size_t j1 = std::min(j0 + cf[1], ny);
                    const std::size_t c_base = (I * coarse.ny + J) * coarse.nz;
                    for (std::size_t K = 0; K < coarse.nz; ++K) {
                        const std::size_t P = c_base + K;
                        if (coarse.pin[P]) { coarse.rhs[P] = 0.f; continue; }
                        const std::size_t k0 = K * cf[2];
                        const std::size_t k1 = std::min(k0 + cf[2], nz);
                        float r_sum = 0.f;
                        for (std::size_t i = i0; i < i1; ++i) {
                            const bool has_w = i > 0, has_e = i + 1 < nx;
                            for (std::size_t j = j0; j < j1; ++j) {
                                const bool has_s = j > 0, has_n = j + 1 < ny;
                                const std::size_t base = (i * ny + j) * sy;
                                std::size_t k = k0;
                                if (((i + j + k) & 1U) != 0U) ++k;
                                for (; k < k1; k += 2) {
                                    const std::size_t p = base + k;
                                    if (pin[p]) continue;
                                    float ax = dp[p] * xp[p];
                                    if (has_w) ax -= cx[p - sx] * xp[p - sx];
                                    if (has_e) ax -= cx[p] * xp[p + sx];
                                    if (has_s) ax -= cy[p - sy] * xp[p - sy];
                                    if (has_n) ax -= cy[p] * xp[p + sy];
                                    if (k > 0) ax -= cz[p - 1] * xp[p - 1];
                                    if (k + 1 < nz) ax -= cz[p] * xp[p + 1];
                                    r_sum += bp[p] - ax;
                                }
                            }
                        }
                        coarse.rhs[P] = r_sum;
                    }
                }
            }
        };
        if (par) pool.parallel_for(0, coarse.nx, 2, run_restrict);
        else run_restrict(0, coarse.nx);

        // Notay's Algebraic Aggregation K-cycle (2-step Krylov acceleration on
        // every non-coarsest coarse level) automatically compensates for the ~2x
        // piecewise-constant Galerkin stiffness factor at O(1.33x) V-cycle cost.
        if (idx + 2 == levels_.size()) {
            v_cycle_level(idx + 1, coarse.rhs, coarse.x, pool);
        } else {
            const std::size_t cn = coarse.n;
            const bool cpar = pool.thread_count() > 1 && cn >= 32768;
            v_cycle_level(idx + 1, coarse.rhs, coarse.x, pool);
            spmv_float(coarse, coarse.x, coarse.k_v, pool);
            struct K1 { double rho1 = 0., alpha1 = 0., nr0 = 0.; };
            auto scan_k1 = [&](std::size_t lo, std::size_t hi) {
                K1 loc;
                const float* c = coarse.x.data();
                const float* v = coarse.k_v.data();
                const float* r = coarse.rhs.data();
                for (std::size_t p = lo; p < hi; ++p) {
                    const double cp = static_cast<double>(c[p]);
                    const double vp = static_cast<double>(v[p]);
                    const double rp = static_cast<double>(r[p]);
                    loc.rho1 += cp * vp;
                    loc.alpha1 += cp * rp;
                    loc.nr0 += rp * rp;
                }
                return loc;
            };
            const K1 k1 = cpar
                ? pool.parallel_reduce(0, cn, 8192, K1{}, scan_k1,
                    [](const K1& a, const K1& b) { return K1{a.rho1 + b.rho1, a.alpha1 + b.alpha1, a.nr0 + b.nr0}; })
                : scan_k1(0, cn);
            if (k1.rho1 > 0. && std::isfinite(k1.rho1) && std::isfinite(k1.alpha1)) {
                const double t1 = k1.alpha1 / k1.rho1;
                const float t1f = static_cast<float>(t1);
                auto build_r2 = [&](std::size_t lo, std::size_t hi) {
                    double nr2 = 0.;
                    const float* r = coarse.rhs.data();
                    const float* v = coarse.k_v.data();
                    float* r2 = coarse.rhs2.data();
                    for (std::size_t p = lo; p < hi; ++p) {
                        const float rv = r[p] - t1f * v[p];
                        r2[p] = rv;
                        nr2 += static_cast<double>(rv) * static_cast<double>(rv);
                    }
                    return nr2;
                };
                const double nr2 = cpar
                    ? pool.parallel_reduce(0, cn, 8192, 0., build_r2, [](double u, double v) { return u + v; })
                    : build_r2(0, cn);
                if (nr2 <= 0.0625 * k1.nr0) {
                    auto scale_c = [&](std::size_t lo, std::size_t hi) {
                        float* c = coarse.x.data();
                        for (std::size_t p = lo; p < hi; ++p) c[p] *= t1f;
                    };
                    if (cpar) pool.parallel_for(0, cn, 8192, scale_c);
                    else scale_c(0, cn);
                } else {
                    v_cycle_level(idx + 1, coarse.rhs2, coarse.x2, pool);
                    spmv_float(coarse, coarse.x2, coarse.k_w, pool);
                    struct K2 { double gamma = 0., beta = 0., alpha2 = 0.; };
                    auto scan_k2 = [&](std::size_t lo, std::size_t hi) {
                        K2 loc;
                        const float* d = coarse.x2.data();
                        const float* v = coarse.k_v.data();
                        const float* w = coarse.k_w.data();
                        const float* r2 = coarse.rhs2.data();
                        for (std::size_t p = lo; p < hi; ++p) {
                            const double dp_v = static_cast<double>(d[p]);
                            loc.gamma += dp_v * static_cast<double>(v[p]);
                            loc.beta += dp_v * static_cast<double>(w[p]);
                            loc.alpha2 += dp_v * static_cast<double>(r2[p]);
                        }
                        return loc;
                    };
                    const K2 k2 = cpar
                        ? pool.parallel_reduce(0, cn, 8192, K2{}, scan_k2,
                            [](const K2& a, const K2& b) { return K2{a.gamma + b.gamma, a.beta + b.beta, a.alpha2 + b.alpha2}; })
                        : scan_k2(0, cn);
                    const double rho2 = k2.beta - (k2.gamma * k2.gamma) / k1.rho1;
                    if (rho2 > 1e-12 * std::abs(k2.beta) && std::isfinite(rho2)) {
                        const double t2 = k2.alpha2 / rho2;
                        const float c1 = static_cast<float>(t1 - t2 * (k2.gamma / k1.rho1));
                        const float c2 = static_cast<float>(t2);
                        auto combine = [&](std::size_t lo, std::size_t hi) {
                            float* c = coarse.x.data();
                            const float* d = coarse.x2.data();
                            for (std::size_t p = lo; p < hi; ++p) c[p] = c1 * c[p] + c2 * d[p];
                        };
                        if (cpar) pool.parallel_for(0, cn, 8192, combine);
                        else combine(0, cn);
                    } else {
                        auto scale_c = [&](std::size_t lo, std::size_t hi) {
                            float* c = coarse.x.data();
                            for (std::size_t p = lo; p < hi; ++p) c[p] *= t1f;
                        };
                        if (cpar) pool.parallel_for(0, cn, 8192, scale_c);
                        else scale_c(0, cn);
                    }
                }
            }
        }

        const float* ec = coarse.x.data();
        float* x_out = x.data();
        auto run_prolong = [&](std::size_t I_lo, std::size_t I_hi) {
            for (std::size_t I = I_lo; I < I_hi; ++I) {
                const std::size_t i0 = I * cf[0];
                const std::size_t i1 = std::min(i0 + cf[0], nx);
                for (std::size_t J = 0; J < coarse.ny; ++J) {
                    const std::size_t j0 = J * cf[1];
                    const std::size_t j1 = std::min(j0 + cf[1], ny);
                    const std::size_t c_base = (I * coarse.ny + J) * coarse.nz;
                    for (std::size_t K = 0; K < coarse.nz; ++K) {
                        const std::size_t P = c_base + K;
                        if (coarse.pin[P]) continue;
                        const float val = ec[P];
                        const std::size_t k0 = K * cf[2];
                        const std::size_t k1 = std::min(k0 + cf[2], nz);
                        for (std::size_t i = i0; i < i1; ++i) {
                            for (std::size_t j = j0; j < j1; ++j) {
                                const std::size_t base = (i * ny + j) * sy;
                                for (std::size_t k = k0; k < k1; ++k) {
                                    const std::size_t p = base + k;
                                    if (!pin[p]) x_out[p] += val;
                                }
                            }
                        }
                    }
                }
            }
        };
        if (par) pool.parallel_for(0, coarse.nx, 2, run_prolong);
        else run_prolong(0, coarse.nx);

        // Post-smooth in reverse color order (color 1 -> color 0).
        // On level 0, apply_gmg fuses the final color-0 sweep directly with float->double unpack.
        smooth_rb_color(lv, rhs, x, 1, false, pool);
        if (idx > 0) {
            smooth_rb_color(lv, rhs, x, 0, false, pool);
        }
    }

    void apply_gmg(const std::vector<double>& rhs_d, std::vector<double>& x_d,
                   double r_scale, ThreadPool& pool) {
        auto& lv0 = levels_.front();
        const std::size_t nx = lv0.nx, ny = lv0.ny, nz = lv0.nz, sx = lv0.sx, sy = lv0.sy;
        const std::size_t n = lv0.n;
        const double inv_r = 1. / r_scale;
        const double out_scale = r_scale / gmg_scale_;
        const bool par = pool.thread_count() > 1 && n >= 32768;

        // If single-level (coarsest == finest), just pack -> solve -> unpack.
        if (levels_.size() == 1) {
            for (std::size_t p = 0; p < n; ++p) lv0.rhs[p] = static_cast<float>(rhs_d[p] * inv_r);
            v_cycle_level(0, lv0.rhs, lv0.x, pool);
            for (std::size_t p = 0; p < n; ++p) x_d[p] = static_cast<double>(lv0.x[p]) * out_scale;
            return;
        }

        // Fused pack (double -> float) + Level-0 pre-smooth color-0 Jacobi from x=0.
        auto pack_and_c0 = [&](std::size_t i_lo, std::size_t i_hi) {
            const double* rp = rhs_d.data();
            float* bp = lv0.rhs.data();
            float* xp = lv0.x.data();
            const float* idp = lv0.inv_diag.data();
            const unsigned char* pin = lv0.pin.data();
            for (std::size_t i = i_lo; i < i_hi; ++i) {
                for (std::size_t j = 0; j < ny; ++j) {
                    const std::size_t base = (i * ny + j) * sy;
                    const std::size_t c0_parity = (i + j) & 1U;
                    for (std::size_t k = 0; k < nz; ++k) {
                        const std::size_t p = base + k;
                        const float b = static_cast<float>(rp[p] * inv_r);
                        bp[p] = b;
                        if ((k & 1U) == c0_parity) {
                            xp[p] = pin[p] ? 0.f : b * idp[p];
                        }
                    }
                }
            }
        };
        if (par) pool.parallel_for(0, nx, 2, pack_and_c0);
        else pack_and_c0(0, nx);

        v_cycle_level(0, lv0.rhs, lv0.x, pool);

        // Fused Level-0 final post-smooth color-0 sweep + unpack (float -> double) into x_d.
        auto c0_and_unpack = [&](std::size_t i_lo, std::size_t i_hi) {
            const float* bp = lv0.rhs.data();
            const float* xp = lv0.x.data();
            const float* idp = lv0.inv_diag.data();
            const float* cx = lv0.cx.data();
            const float* cy = lv0.cy.data();
            const float* cz = lv0.cz.data();
            const unsigned char* pin = lv0.pin.data();
            double* dst = x_d.data();
            for (std::size_t i = i_lo; i < i_hi; ++i) {
                const bool has_w = i > 0, has_e = i + 1 < nx;
                for (std::size_t j = 0; j < ny; ++j) {
                    const bool has_s = j > 0, has_n = j + 1 < ny;
                    const std::size_t base = (i * ny + j) * sy;
                    const std::size_t c0_parity = (i + j) & 1U;
                    if (has_w && has_e && has_s && has_n && nz >= 3) {
                        // Color-1 cells keep their current lv0.x value; color-0 cells update from color-1 neighbors.
                        for (std::size_t k = 1 - c0_parity; k < nz; k += 2) {
                            const std::size_t p = base + k;
                            dst[p] = static_cast<double>(xp[p]) * out_scale;
                        }
                        std::size_t k = c0_parity;
                        if (k == 0) {
                            const std::size_t p = base;
                            const float xv = (bp[p] + cx[p - sx] * xp[p - sx] + cx[p] * xp[p + sx]
                                              + cy[p - sy] * xp[p - sy] + cy[p] * xp[p + sy]
                                              + cz[p] * xp[p + 1]) * idp[p];
                            dst[p] = static_cast<double>(xv) * out_scale;
                            k = 2;
                        }
                        for (; k + 1 < nz; k += 2) {
                            const std::size_t p = base + k;
                            const float xv = (bp[p] + cx[p - sx] * xp[p - sx] + cx[p] * xp[p + sx]
                                              + cy[p - sy] * xp[p - sy] + cy[p] * xp[p + sy]
                                              + cz[p - 1] * xp[p - 1] + cz[p] * xp[p + 1]) * idp[p];
                            dst[p] = static_cast<double>(xv) * out_scale;
                        }
                        if (k == nz - 1) {
                            const std::size_t p = base + k;
                            const float xv = (bp[p] + cx[p - sx] * xp[p - sx] + cx[p] * xp[p + sx]
                                              + cy[p - sy] * xp[p - sy] + cy[p] * xp[p + sy]
                                              + cz[p - 1] * xp[p - 1]) * idp[p];
                            dst[p] = static_cast<double>(xv) * out_scale;
                        }
                        continue;
                    }
                    for (std::size_t k = 0; k < nz; ++k) {
                        const std::size_t p = base + k;
                        if ((k & 1U) != c0_parity) {
                            dst[p] = static_cast<double>(xp[p]) * out_scale;
                        } else if (pin[p]) {
                            dst[p] = 0.;
                        } else {
                            float sum = bp[p];
                            if (has_w) sum += cx[p - sx] * xp[p - sx];
                            if (has_e) sum += cx[p] * xp[p + sx];
                            if (has_s) sum += cy[p - sy] * xp[p - sy];
                            if (has_n) sum += cy[p] * xp[p + sy];
                            if (k > 0) sum += cz[p - 1] * xp[p - 1];
                            if (k + 1 < nz) sum += cz[p] * xp[p + 1];
                            dst[p] = static_cast<double>(sum * idp[p]) * out_scale;
                        }
                    }
                }
            }
        };
        if (par) pool.parallel_for(0, nx, 2, c0_and_unpack);
        else c0_and_unpack(0, nx);
    }

    std::size_t nx_ = 0, ny_ = 0, nz_ = 0;
    double gmg_scale_ = 1.;
    DoubleLevel fine_build_;
    DoubleLevel fine_op_;
    std::vector<FloatLevel> levels_;
    Eigen::LDLT<Eigen::MatrixXd> coarse_ldlt_;
    Eigen::VectorXd coarse_rhs_, coarse_sol_;
    bool coarse_ldlt_ready_ = false;
    std::vector<double> r_buf_, z_buf_, p_buf_, ap_buf_, p_prev_, ap_prev_;
};

}  // namespace tpmshx::pressure_gmg
