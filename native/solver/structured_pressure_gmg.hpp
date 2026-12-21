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
// Every level keeps a strict 7-point structured stencil with exact piecewise-
// constant Galerkin coarse conductances (P^T A P), automatically capturing
// arbitrary Dirichlet pin masks (partial ports) and high-aspect-ratio grids.
class StructuredPressureGmg {
public:
    struct Level {
        std::size_t nx = 0, ny = 0, nz = 0;
        std::size_t n = 0, sx = 0, sy = 0;
        std::array<std::size_t, 3> coarsen{1, 1, 1};
        std::vector<double> diag, inv_diag;
        // Positive face conductances: cx(i,j,k) links (i,j,k) <-> (i+1,j,k), etc.
        std::vector<double> cx, cy, cz;
        std::vector<unsigned char> pin;
        // Work vectors for symmetric W-cycle.
        std::vector<double> x, rhs, x2, rhs2;

        std::size_t bytes() const noexcept {
            return (diag.size() + inv_diag.size() + cx.size() + cy.size() + cz.size()
                    + x.size() + rhs.size() + x2.size() + rhs2.size()) * sizeof(double) + pin.size();
        }
    };

    bool build(const PressureSystem& a, std::size_t nx, std::size_t ny, std::size_t nz,
               ThreadPool& pool) {
        const std::size_t n = nx * ny * nz;
        if (n == 0 || a.rhs.size() != n) return false;
        levels_.clear();
        coarse_ldlt_ready_ = false;
        nx_ = nx; ny_ = ny; nz_ = nz;

        Level fine;
        if (!extract_fine(a, nx, ny, nz, fine, pool, true, true)) return false;
        levels_.push_back(std::move(fine));

        while (levels_.size() < 20 && levels_.back().n > 256) {
            Level next;
            if (!coarsen_level(levels_.back(), next, pool)) break;
            if (next.n >= levels_.back().n) break;
            next.x2.resize(next.n);
            next.rhs2.resize(next.n);
            levels_.push_back(std::move(next));
        }

        // Factorize coarsest level with dense LDLT.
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
                    dense(pi, pi) = c.diag[p];
                    if (i + 1 < c.nx && !c.pin[p + c.sx] && c.cx[p] > 0.) {
                        const int q = static_cast<int>(p + c.sx);
                        dense(pi, q) = -c.cx[p];
                        dense(q, pi) = -c.cx[p];
                    }
                    if (j + 1 < c.ny && !c.pin[p + c.sy] && c.cy[p] > 0.) {
                        const int q = static_cast<int>(p + c.sy);
                        dense(pi, q) = -c.cy[p];
                        dense(q, pi) = -c.cy[p];
                    }
                    if (k + 1 < c.nz && !c.pin[p + 1] && c.cz[p] > 0.) {
                        const int q = static_cast<int>(p + 1);
                        dense(pi, q) = -c.cz[p];
                        dense(q, pi) = -c.cz[p];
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

        // Pre-allocate PCG work buffers.
        r_buf_.resize(n);
        z_buf_.resize(n);
        p_buf_.resize(n);
        ap_buf_.resize(n);
        return true;
    }

    // Update only the fine-level operator coefficients (used when reusing
    // the coarse hierarchy across SIMPLE iterations while applying the exact
    // current fine-level matrix A in PCG SpMV).
    bool update_fine_operator(const PressureSystem& a, ThreadPool& pool) {
        if (levels_.empty() || a.rhs.size() != nx_ * ny_ * nz_) return false;
        return extract_fine(a, nx_, ny_, nz_, fine_op_, pool, false, false);
    }

    struct SolveOutcome {
        bool converged = false;
        std::size_t iterations = 0;
        std::vector<double> x;
    };

    // Solve A * x = b using Parallel PCG preconditioned by symmetric V-cycle GMG.
    SolveOutcome solve_pcg(const PressureSystem& a, double tol, std::size_t max_iters,
                           ThreadPool& pool, bool use_current_fine_op) {
        SolveOutcome out;
        const std::size_t n = levels_.front().n;
        const Level& fine_a = use_current_fine_op ? fine_op_ : levels_.front();
        out.x.assign(n, 0.);

        const double b_norm_sq = dot(a.rhs, a.rhs, pool);
        if (!std::isfinite(b_norm_sq)) return out;
        if (b_norm_sq == 0.) {
            out.converged = true;
            return out;
        }
        const double b_norm = std::sqrt(b_norm_sq);
        const double atol_sq = (tol * b_norm) * (tol * b_norm);

        // r = b (masked on pins where b = 0).
        const auto* pin = fine_a.pin.data();
        pool.parallel_for(0, n, 4096, [&](std::size_t lo, std::size_t hi) {
            for (std::size_t p = lo; p < hi; ++p) {
                r_buf_[p] = pin[p] ? 0. : a.rhs[p];
            }
        });

        apply_v_cycle(r_buf_, z_buf_, pool);
        double rz = dot(r_buf_, z_buf_, pool);
        if (!std::isfinite(rz) || rz <= 0.) return out;

        pool.parallel_for(0, n, 4096, [&](std::size_t lo, std::size_t hi) {
            std::copy_n(z_buf_.data() + lo, hi - lo, p_buf_.data() + lo);
        });

        for (std::size_t it = 1; it <= max_iters; ++it) {
            spmv(fine_a, p_buf_, ap_buf_, pool);
            const double pAp = dot(p_buf_, ap_buf_, pool);
            if (!std::isfinite(pAp) || pAp <= 0.) {
                out.iterations = it;
                return out;
            }
            const double alpha = rz / pAp;
            if (!std::isfinite(alpha)) {
                out.iterations = it;
                return out;
            }

            // Fused x += alpha*p, r -= alpha*Ap, and ||r||^2.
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
            if (r_sq <= atol_sq) {
                out.converged = true;
                return out;
            }

            apply_v_cycle(r_buf_, z_buf_, pool);
            const double rz_new = dot(r_buf_, z_buf_, pool);
            if (!std::isfinite(rz_new) || rz_new <= 0.) return out;
            const double beta = rz_new / rz;
            if (!std::isfinite(beta)) return out;
            rz = rz_new;

            pool.parallel_for(0, n, 4096, [&](std::size_t lo, std::size_t hi) {
                double* pp = p_buf_.data();
                const double* zp = z_buf_.data();
                for (std::size_t p = lo; p < hi; ++p) {
                    pp[p] = zp[p] + beta * pp[p];
                }
            });
        }
        return out;
    }

    std::size_t bytes() const noexcept {
        std::size_t total = 0;
        for (const auto& lv : levels_) total += lv.bytes();
        total += (r_buf_.size() + z_buf_.size() + p_buf_.size() + ap_buf_.size()) * sizeof(double);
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
                             std::size_t nz, Level& lv, ThreadPool& pool,
                             bool need_work, bool check_sym) {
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
        if (need_work) {
            if (lv.x.size() != n) lv.x.resize(n);
            if (lv.rhs.size() != n) lv.rhs.resize(n);
        }

        const int* roff = a.row_offsets.data();
        const int* cols = a.columns.data();
        const double* vals = a.values.data();
        const unsigned char* pin = a.pin_mask.data();
        const int isx = static_cast<int>(sx), isy = static_cast<int>(sy);

        // Extract stencil and check structure/positivity in parallel.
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
                                return 0;  // Non-7-point entry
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

        // Verify numerical symmetry on lower links (W, S, B) against stored (E, N, T).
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

    static bool coarsen_level(Level& fine, Level& coarse, ThreadPool& pool) {
        // Compute mean active conductance along each axis to drive anisotropic semi-coarsening.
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
                            if (i + 1 < fine.nx && !fine.pin[p + fine.sx]) { loc.sx += fine.cx[p]; ++loc.nx; }
                            if (j + 1 < fine.ny && !fine.pin[p + fine.sy]) { loc.sy += fine.cy[p]; ++loc.ny; }
                            if (k + 1 < fine.nz && !fine.pin[p + 1]) { loc.sz += fine.cz[p]; ++loc.nz; }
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
        coarse.diag.assign(cn, 0.);
        coarse.inv_diag.assign(cn, 0.);
        coarse.cx.assign(cn, 0.);
        coarse.cy.assign(cn, 0.);
        coarse.cz.assign(cn, 0.);
        coarse.pin.assign(cn, 0);
        coarse.x.resize(cn);
        coarse.rhs.resize(cn);

        std::vector<double> excess(cn, 0.);

        // Pass 1: accumulate face conductances and boundary/pin diagonal excess per coarse box.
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
                                    if (i > 0) sum_nb += fine.cx[p - fine.sx];
                                    if (i + 1 < fine.nx) sum_nb += fine.cx[p];
                                    if (j > 0) sum_nb += fine.cy[p - fine.sy];
                                    if (j + 1 < fine.ny) sum_nb += fine.cy[p];
                                    if (k > 0) sum_nb += fine.cz[p - 1];
                                    if (k + 1 < fine.nz) sum_nb += fine.cz[p];
                                    ex += std::max(0., fine.diag[p] - sum_nb);
                                    if (i + 1 == i1 && i + 1 < fine.nx) c_e += fine.cx[p];
                                    if (j + 1 == j1 && j + 1 < fine.ny) c_n += fine.cy[p];
                                    if (k + 1 == k1 && k + 1 < fine.nz) c_t += fine.cz[p];
                                }
                            }
                        }
                        if (!any_active) {
                            coarse.pin[P] = 1;
                            coarse.diag[P] = 1.;
                            coarse.inv_diag[P] = 0.;
                        } else {
                            excess[P] = ex;
                            coarse.cx[P] = c_e;
                            coarse.cy[P] = c_n;
                            coarse.cz[P] = c_t;
                        }
                    }
                }
            }
        });

        // Pass 2: finalize coarse diagonals (summing all 6 incident coarse links + excess)
        // and zero links touching pinned coarse boxes.
        pool.parallel_for(0, cnx, 2, [&](std::size_t I_lo, std::size_t I_hi) {
            for (std::size_t I = I_lo; I < I_hi; ++I) {
                for (std::size_t J = 0; J < cny; ++J) {
                    const std::size_t c_base = (I * cny + J) * cnz;
                    for (std::size_t K = 0; K < cnz; ++K) {
                        const std::size_t P = c_base + K;
                        if (coarse.pin[P]) continue;
                        if (I + 1 < cnx && coarse.pin[P + coarse.sx]) coarse.cx[P] = 0.;
                        if (J + 1 < cny && coarse.pin[P + coarse.sy]) coarse.cy[P] = 0.;
                        if (K + 1 < cnz && coarse.pin[P + 1]) coarse.cz[P] = 0.;
                        const double w = (I > 0 && !coarse.pin[P - coarse.sx]) ? coarse.cx[P - coarse.sx] : 0.;
                        const double e = (I + 1 < cnx) ? coarse.cx[P] : 0.;
                        const double s = (J > 0 && !coarse.pin[P - coarse.sy]) ? coarse.cy[P - coarse.sy] : 0.;
                        const double n = (J + 1 < cny) ? coarse.cy[P] : 0.;
                        const double b = (K > 0 && !coarse.pin[P - 1]) ? coarse.cz[P - 1] : 0.;
                        const double t = (K + 1 < cnz) ? coarse.cz[P] : 0.;
                        const double d = excess[P] + (w + e) + (s + n) + (b + t);
                        if (d > 1e-30) {
                            coarse.diag[P] = d;
                            coarse.inv_diag[P] = 1. / d;
                        } else {
                            coarse.pin[P] = 1;
                            coarse.diag[P] = 1.;
                            coarse.inv_diag[P] = 0.;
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

    static void spmv(const Level& lv, const std::vector<double>& x, std::vector<double>& out,
                     ThreadPool& pool) {
        const std::size_t nx = lv.nx, ny = lv.ny, nz = lv.nz, sx = lv.sx, sy = lv.sy;
        const double* xp = x.data();
        double* op = out.data();
        const double* dp = lv.diag.data();
        const double* cx = lv.cx.data();
        const double* cy = lv.cy.data();
        const double* cz = lv.cz.data();
        const unsigned char* pin = lv.pin.data();

        auto run_spmv = [&](std::size_t i_lo, std::size_t i_hi) {
            for (std::size_t i = i_lo; i < i_hi; ++i) {
                const bool has_w = i > 0, has_e = i + 1 < nx;
                for (std::size_t j = 0; j < ny; ++j) {
                    const bool has_s = j > 0, has_n = j + 1 < ny;
                    const std::size_t base = (i * ny + j) * sy;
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
        if (pool.thread_count() > 1 && lv.n >= 16384) pool.parallel_for(0, nx, 2, run_spmv);
        else run_spmv(0, nx);
    }

    static void smooth_rb_color(const Level& lv, const std::vector<double>& rhs,
                                std::vector<double>& x, int color, bool zero_x_first,
                                ThreadPool& pool) {
        const std::size_t nx = lv.nx, ny = lv.ny, nz = lv.nz, sx = lv.sx, sy = lv.sy;
        double* xp = x.data();
        const double* bp = rhs.data();
        const double* idp = lv.inv_diag.data();
        const double* cx = lv.cx.data();
        const double* cy = lv.cy.data();
        const double* cz = lv.cz.data();
        const unsigned char* pin = lv.pin.data();
        const bool par = pool.thread_count() > 1 && lv.n >= 16384;

        if (zero_x_first) {
            auto run_z = [&](std::size_t i_lo, std::size_t i_hi) {
                for (std::size_t i = i_lo; i < i_hi; ++i) {
                    for (std::size_t j = 0; j < ny; ++j) {
                        const std::size_t base = (i * ny + j) * sy;
                        const std::size_t k_start = ((i + j) & 1U) == static_cast<std::size_t>(color) ? 0U : 1U;
                        for (std::size_t k = k_start; k < nz; k += 2) {
                            const std::size_t p = base + k;
                            xp[p] = pin[p] ? 0. : bp[p] * idp[p];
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
                    for (std::size_t k = k_start; k < nz; k += 2) {
                        const std::size_t p = base + k;
                        if (pin[p]) { xp[p] = 0.; continue; }
                        double sum = bp[p];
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

    void v_cycle_level(std::size_t idx, const std::vector<double>& rhs, std::vector<double>& x,
                       ThreadPool& pool) {
        auto& lv = levels_[idx];
        if (idx + 1 == levels_.size()) {
            const int nc = static_cast<int>(lv.n);
            for (int i = 0; i < nc; ++i) {
                coarse_rhs_[i] = lv.pin[static_cast<std::size_t>(i)] ? 0. : rhs[static_cast<std::size_t>(i)];
            }
            coarse_sol_.noalias() = coarse_ldlt_.solve(coarse_rhs_);
            for (int i = 0; i < nc; ++i) {
                x[static_cast<std::size_t>(i)] = lv.pin[static_cast<std::size_t>(i)] ? 0. : coarse_sol_[i];
            }
            return;
        }

        // Pre-smooth (1 sweep on fine level, 2 sweeps on coarse levels; color 0 -> color 1).
        smooth_rb_color(lv, rhs, x, 0, true, pool);
        smooth_rb_color(lv, rhs, x, 1, false, pool);
        if (idx > 0) {
            smooth_rb_color(lv, rhs, x, 0, false, pool);
            smooth_rb_color(lv, rhs, x, 1, false, pool);
        }

        // Fused residual computation and Galerkin restriction into coarse.rhs.
        auto& coarse = levels_[idx + 1];
        const auto cf = lv.coarsen;
        const std::size_t nx = lv.nx, ny = lv.ny, nz = lv.nz, sx = lv.sx, sy = lv.sy;
        const double* xp = x.data();
        const double* bp = rhs.data();
        const double* dp = lv.diag.data();
        const double* cx = lv.cx.data();
        const double* cy = lv.cy.data();
        const double* cz = lv.cz.data();
        const unsigned char* pin = lv.pin.data();
        const bool par = pool.thread_count() > 1 && lv.n >= 16384;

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
                        if (coarse.pin[P]) { coarse.rhs[P] = 0.; continue; }
                        const std::size_t k0 = K * cf[2];
                        const std::size_t k1 = std::min(k0 + cf[2], nz);
                        double r_sum = 0.;
                        for (std::size_t i = i0; i < i1; ++i) {
                            const bool has_w = i > 0, has_e = i + 1 < nx;
                            for (std::size_t j = j0; j < j1; ++j) {
                                const bool has_s = j > 0, has_n = j + 1 < ny;
                                const std::size_t base = (i * ny + j) * sy;
                                for (std::size_t k = k0; k < k1; ++k) {
                                    const std::size_t p = base + k;
                                    if (pin[p]) continue;
                                    double ax = dp[p] * xp[p];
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

        // Symmetric W-cycle: two coarse solves at every non-coarsest coarse level
        // keep piecewise-constant aggregation condition number O(1) independent of depth.
        v_cycle_level(idx + 1, coarse.rhs, coarse.x, pool);
        if (idx + 2 < levels_.size()) {
            spmv(coarse, coarse.x, coarse.rhs2, pool);
            const std::size_t cn = coarse.n;
            auto run_sub = [&](std::size_t lo, std::size_t hi) {
                for (std::size_t p = lo; p < hi; ++p) {
                    coarse.rhs2[p] = coarse.rhs[p] - coarse.rhs2[p];
                }
            };
            if (pool.thread_count() > 1 && cn >= 16384) pool.parallel_for(0, cn, 4096, run_sub);
            else run_sub(0, cn);
            v_cycle_level(idx + 1, coarse.rhs2, coarse.x2, pool);
            auto run_add = [&](std::size_t lo, std::size_t hi) {
                for (std::size_t p = lo; p < hi; ++p) coarse.x[p] += coarse.x2[p];
            };
            if (pool.thread_count() > 1 && cn >= 16384) pool.parallel_for(0, cn, 4096, run_add);
            else run_add(0, cn);
        }

        // Prolongate piecewise-constant coarse correction into fine x.
        const double* ec = coarse.x.data();
        double* x_out = x.data();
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
                        const double val = ec[P];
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

        // Post-smooth in exact reverse color order (color 1 -> color 0) to preserve M = M^T.
        if (idx > 0) {
            smooth_rb_color(lv, rhs, x, 1, false, pool);
            smooth_rb_color(lv, rhs, x, 0, false, pool);
        }
        smooth_rb_color(lv, rhs, x, 1, false, pool);
        smooth_rb_color(lv, rhs, x, 0, false, pool);
    }

    void apply_v_cycle(const std::vector<double>& rhs, std::vector<double>& x, ThreadPool& pool) {
        v_cycle_level(0, rhs, x, pool);
    }

    std::size_t nx_ = 0, ny_ = 0, nz_ = 0;
    std::vector<Level> levels_;
    Level fine_op_;
    Eigen::LDLT<Eigen::MatrixXd> coarse_ldlt_;
    Eigen::VectorXd coarse_rhs_, coarse_sol_;
    bool coarse_ldlt_ready_ = false;
    std::vector<double> r_buf_, z_buf_, p_buf_, ap_buf_;
};

}  // namespace tpmshx::pressure_gmg
