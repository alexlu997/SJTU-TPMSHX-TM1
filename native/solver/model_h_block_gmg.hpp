#pragma once

#include "energy_fv_rows.hpp"
#include "model_h_common.hpp"
#include "simd_kernels.hpp"
#include "tpmshx/fluid_properties.hpp"
#include "tpmshx/thread_pool.hpp"

#include <Eigen/Dense>
#include <Eigen/SparseCore>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace tpmshx::model_h_coupled {

// 2-level hybrid parallel preconditioner for 3D coupled thermal GMRES:
// - Fine level: parallel flux-aware Restricted Additive Schwarz (RAS) ILU(0)
//   in exact float64 with per-subdomain independent 4-tier cascade (exact SOU,
//   per-row adaptive SOU, blended SOU/FOU, pure FOU).
// - Coarse hierarchy (Level 1..L-1): anisotropic semi-coarsened 3x3/2x2-block
//   Galerkin geometric multigrid on J_FOU in exact float64 with dense LU at
//   the coarsest grid, reusable across Newton steps.
class BlockThermalGmg {
public:
    using SparseMatrix = Eigen::SparseMatrix<double, Eigen::RowMajor, int>;

    struct Level {
        std::size_t nx = 0, ny = 0, nz = 0;
        std::size_t n = 0, sx = 0, sy = 0;
        int phases = 3;
        std::array<std::size_t, 3> coarsen{1, 1, 1};
        std::vector<double> d0, d1, d2, ha, hb;
        std::vector<double> inv_blk;
        std::array<std::vector<double>, 3> xm, xp, ym, yp, zm, zp;
        std::vector<double> x, rhs, x2, rhs2;

        std::size_t stencil_nnz() const noexcept {
            return n * static_cast<std::size_t>(phases == 3 ? 25 : 16);
        }
    };

    struct SubdomainIlu0 {
        int cut_axis = 0;
        int tier = 0;
        double omega = 1.;
        std::size_t nx = 0, ny = 0, nz = 0;
        int phases = 3;
        std::size_t own_c0 = 0, own_c1 = 0;
        std::size_t ext_c0 = 0, ext_c1 = 0;
        int m = 0;
        std::vector<int> row_ptr;
        std::vector<int> col_idx;
        std::vector<int> diag_pos;
        std::vector<float> row_scale;
        std::vector<float> lu_val;
        std::vector<float> inv_diag;
        mutable std::vector<float> loc_buf;
    };

    template <class SideView, class HeatCapacityFn>
    bool build_with_cp(const GridView& g, const detail::EnergyMesh& mesh,
                       const SideView& side_a, const SideView& side_b,
                       ArrayView<const double> ks, bool solve_b,
                       const std::array<ArrayView<const double>, 3>& anchor_views,
                       const SparseMatrix& active_sou,
                       HeatCapacityFn&& cell_cp,
                       ThreadPool& pool, double& row_scale_min, double& row_scale_max) {
        const std::size_t n = g.nx * g.ny * g.nz;
        if (n == 0 || g.nz <= 1) return false;
        const int P = solve_b ? 3 : 2;

        // 1. Assemble fine-level FOU block representation.
        Level fine;
        std::array<double, 3> flux_a{0., 0., 0.}, flux_b{0., 0., 0.};
        double max_diag = 0.;
        if (!assemble_fine_fou(g, mesh, side_a, side_b, ks, solve_b, anchor_views,
                               cell_cp, pool, fine, row_scale_min, row_scale_max,
                               flux_a, flux_b, max_diag)) {
            clear();
            return false;
        }
        if (!(max_diag > 0.) || !std::isfinite(max_diag)) {
            clear();
            return false;
        }

        // Check whether existing coarse hierarchy can be reused across Newton steps.
        bool reuse_coarse = coarse_ready_
            && coarse_nx_ == g.nx && coarse_ny_ == g.ny && coarse_nz_ == g.nz
            && solve_b_ == solve_b && !coarse_levels_.empty()
            && coarse_ref_max_diag_ > 0.
            && std::abs(max_diag - coarse_ref_max_diag_) <= 0.25 * coarse_ref_max_diag_
            && coarse_ref_d0_.size() == n;
        if (reuse_coarse) {
            const double max_rel = pool.parallel_reduce(
                0, n, 8192, 0.,
                [&](std::size_t lo, std::size_t hi) {
                    double mr = 0.;
                    for (std::size_t p = lo; p < hi; ++p) {
                        const double ref = static_cast<double>(coarse_ref_d0_[p]);
                        if (ref > 0.) mr = std::max(mr, std::abs(fine.d0[p] - ref) / ref);
                    }
                    return mr;
                },
                [](double a, double b) { return std::max(a, b); });
            if (max_rel > 0.25) reuse_coarse = false;
        }

        solve_b_ = solve_b;
        phases_ = P;
        dof_ = static_cast<int>(n) * P;

        if (!reuse_coarse) {
            coarse_levels_.clear();
            coarse_ready_ = false;
            coarse_nx_ = g.nx; coarse_ny_ = g.ny; coarse_nz_ = g.nz;
            coarse_ref_max_diag_ = max_diag;

            // Build exact float64 Galerkin coarse hierarchy from Level 0 (<= 1/8th mesh
            // so it fits in L3 cache while avoiding float32 cancellation on 2000x ratios).
            coarse_levels_.reserve(12);
            Level* prev_ptr = &fine;
            while (coarse_levels_.size() < 15 && prev_ptr->n > 144) {
                Level next;
                if (!coarsen_level(*prev_ptr, next, pool)) break;
                if (next.n >= prev_ptr->n) break;
                coarse_levels_.push_back(std::move(next));
                prev_ptr = &coarse_levels_.back();
            }
            if (coarse_levels_.empty()) {
                clear();
                return false;
            }
            lv0_coarsen_ = fine.coarsen;

            // Factorize coarsest level in double precision with dense PartialPivLU.
            {
                const auto& c = coarse_levels_.back();
                const int cdof = static_cast<int>(c.n) * P;
                Eigen::MatrixXd dense = Eigen::MatrixXd::Zero(cdof, cdof);
                for (std::size_t i = 0; i < c.nx; ++i) {
                    for (std::size_t j = 0; j < c.ny; ++j) {
                        for (std::size_t k = 0; k < c.nz; ++k) {
                            const std::size_t p = (i * c.ny + j) * c.nz + k;
                            const int base = static_cast<int>(p) * P;
                            if (P == 3) {
                                dense(base + 0, base + 0) = c.d0[p];
                                dense(base + 0, base + 2) = -c.ha[p];
                                dense(base + 1, base + 1) = c.d1[p];
                                dense(base + 1, base + 2) = -c.hb[p];
                                dense(base + 2, base + 0) = -c.ha[p];
                                dense(base + 2, base + 1) = -c.hb[p];
                                dense(base + 2, base + 2) = c.d2[p];
                            } else {
                                dense(base + 0, base + 0) = c.d0[p];
                                dense(base + 0, base + 1) = -c.ha[p];
                                dense(base + 1, base + 0) = -c.ha[p];
                                dense(base + 1, base + 1) = c.d2[p];
                            }
                            for (int s = 0; s < P; ++s) {
                                const int row = base + s;
                                if (i > 0 && c.xm[s][p] != 0.)
                                    dense(row, static_cast<int>(p - c.sx) * P + s) = c.xm[s][p];
                                if (i + 1 < c.nx && c.xp[s][p] != 0.)
                                    dense(row, static_cast<int>(p + c.sx) * P + s) = c.xp[s][p];
                                if (j > 0 && c.ym[s][p] != 0.)
                                    dense(row, static_cast<int>(p - c.sy) * P + s) = c.ym[s][p];
                                if (j + 1 < c.ny && c.yp[s][p] != 0.)
                                    dense(row, static_cast<int>(p + c.sy) * P + s) = c.yp[s][p];
                                if (k > 0 && c.zm[s][p] != 0.)
                                    dense(row, static_cast<int>(p - 1) * P + s) = c.zm[s][p];
                                if (k + 1 < c.nz && c.zp[s][p] != 0.)
                                    dense(row, static_cast<int>(p + 1) * P + s) = c.zp[s][p];
                            }
                        }
                    }
                }
                coarse_lu_.compute(dense);
                if (coarse_lu_.rcond() <= 1e-14 || !std::isfinite(coarse_lu_.rcond())) {
                    clear();
                    return false;
                }
                coarse_rhs_.resize(cdof);
                coarse_sol_.resize(cdof);
            }

            for (auto& lv : coarse_levels_) {
                prepare_coarse_level(lv, pool);
            }

            // Snapshot fine diagonal reference for reuse checks.
            coarse_ref_d0_.resize(n);
            pool.parallel_for(0, n, 8192, [&](std::size_t lo, std::size_t hi) {
                for (std::size_t p = lo; p < hi; ++p) coarse_ref_d0_[p] = static_cast<float>(fine.d0[p]);
            });
            coarse_ready_ = true;
        }

        // 2. Build flux-aware parallel RAS subdomain partition (keep partition when reusing coarse).
        const std::array<std::size_t, 3> dims{g.nx, g.ny, g.nz};
        const std::array<ArrayView<const double>, 3> widths{g.dx, g.dy, g.dz};
        const double max_fa = std::max({flux_a[0], flux_a[1], flux_a[2]});
        const double max_fb = std::max({flux_b[0], flux_b[1], flux_b[2]});
        std::array<double, 3> axis_flux{0., 0., 0.};
        for (std::size_t ax = 0; ax < 3; ++ax) {
            if (max_fa > 0.) axis_flux[ax] += flux_a[ax] / max_fa;
            if (max_fb > 0.) axis_flux[ax] += flux_b[ax] / max_fb;
        }
        const double max_flux = std::max({axis_flux[0], axis_flux[1], axis_flux[2]});
        int cut_axis = 0;
        {
            int best_low = -1;
            std::size_t best_low_dim = 0;
            for (int ax = 0; ax < 3; ++ax) {
                if (dims[static_cast<std::size_t>(ax)] < 4) continue;
                if (max_flux == 0. || axis_flux[static_cast<std::size_t>(ax)] <= 0.02 * max_flux) {
                    if (dims[static_cast<std::size_t>(ax)] > best_low_dim) {
                        best_low_dim = dims[static_cast<std::size_t>(ax)];
                        best_low = ax;
                    }
                }
            }
            if (best_low >= 0) {
                cut_axis = best_low;
            } else {
                double best_f = std::numeric_limits<double>::infinity();
                for (int ax = 0; ax < 3; ++ax) {
                    if (dims[static_cast<std::size_t>(ax)] < 4) continue;
                    if (axis_flux[static_cast<std::size_t>(ax)] < best_f) {
                        best_f = axis_flux[static_cast<std::size_t>(ax)];
                        cut_axis = ax;
                    }
                }
            }
        }
        const std::size_t cut_dim = dims[static_cast<std::size_t>(cut_axis)];
        const auto cut_w = widths[static_cast<std::size_t>(cut_axis)];
        const bool cross_flow_cut = max_flux > 0. && axis_flux[static_cast<std::size_t>(cut_axis)] > 0.02 * max_flux;
        const std::size_t min_planes = cross_flow_cut ? 6 : 2;
        const std::size_t n_sub = std::min<std::size_t>(
            std::max<std::size_t>(1, pool.thread_count()),
            std::max<std::size_t>(1, cut_dim / min_planes));
        const std::size_t overlap = (cross_flow_cut || (cut_dim / n_sub >= 6)) ? 2 : 1;

        subdomains_.resize(n_sub);
        std::vector<std::size_t> cuts(n_sub + 1, 0);
        cuts[0] = 0;
        cuts[n_sub] = cut_dim;
        const std::size_t half_win = std::max<std::size_t>(1, cut_dim / (4 * n_sub));
        const std::size_t min_step = std::max<std::size_t>(1, min_planes / 2);
        for (std::size_t t = 1; t < n_sub; ++t) {
            const std::size_t ideal = (cut_dim * t) / n_sub;
            const std::size_t min_lo = cuts[t - 1] + min_step;
            const std::size_t max_hi = cut_dim - min_step * (n_sub - t);
            const std::size_t lo = std::max<std::size_t>(min_lo, ideal > half_win ? ideal - half_win : min_lo);
            const std::size_t hi = std::min<std::size_t>(max_hi, ideal + half_win);
            std::size_t best_c = std::clamp(ideal, min_lo, max_hi);
            if (lo <= hi) {
                double best_w = -1.;
                for (std::size_t c = lo; c <= hi; ++c) {
                    const double w = cut_w[c - 1] + cut_w[c];
                    if (w > best_w) { best_w = w; best_c = c; }
                }
            }
            cuts[t] = best_c;
        }
        const std::size_t other_cells = n / cut_dim;
        for (std::size_t t = 0; t < n_sub; ++t) {
            const std::size_t c0 = cuts[t];
            const std::size_t c1 = cuts[t + 1];
            const std::size_t ec0 = (c0 > overlap) ? c0 - overlap : 0;
            const std::size_t ec1 = std::min(cut_dim, c1 + overlap);
            auto& sd = subdomains_[t];
            sd.cut_axis = cut_axis;
            sd.nx = g.nx; sd.ny = g.ny; sd.nz = g.nz;
            sd.phases = P;
            sd.own_c0 = c0; sd.own_c1 = c1;
            sd.ext_c0 = ec0; sd.ext_c1 = ec1;
            sd.m = static_cast<int>((ec1 - ec0) * other_cells) * P;
        }

        // Per-subdomain independent 4-tier cascade:
        // Tier 0: exact SOU (beta=1.0, no damping),
        // Tier 1: per-row adaptive SOU damping only on extreme non-M-matrix rows (pos_off > 0.55*diag),
        // Tier 2: blended SOU/FOU (beta=0.70),
        // Tier 3: pure FOU.
        constexpr double kTierBeta[3]{1.0, 1.0, 0.70};
        constexpr bool kTierAdaptive[3]{false, true, true};
        constexpr double kTierOmega[4]{1.0, 0.96, 0.85, 2. / 3.};
        const int ilu_ok = pool.parallel_reduce(
            0, n_sub, 1, 1,
            [&](std::size_t t_lo, std::size_t t_hi) -> int {
                for (std::size_t t = t_lo; t < t_hi; ++t) {
                    auto& sd = subdomains_[t];
                    bool ok = false;
                    for (int tier = 0; tier < 3 && !ok; ++tier) {
                        if (factorize_subdomain_sou(active_sou, fine, sd, kTierBeta[tier], kTierAdaptive[tier])) {
                            sd.tier = tier;
                            sd.omega = kTierOmega[tier];
                            ok = true;
                        }
                    }
                    if (!ok) {
                        if (factorize_subdomain_fou(fine, sd)) {
                            sd.tier = 3;
                            sd.omega = kTierOmega[3];
                            ok = true;
                        }
                    }
                    if (!ok) return 0;
                }
                return 1;
            },
            [](int u, int v) { return u && v ? 1 : 0; });

        if (!ilu_ok) {
            clear();
            return false;
        }

        std::size_t damped_count = 0;
        bool any_fou = false;
        for (const auto& sd : subdomains_) {
            if (sd.tier >= 2) ++damped_count;
            if (sd.tier >= 3) any_fou = true;
        }
        need_post_smooth_ = any_fou || (damped_count * 4 >= n_sub);

        res_buf_.resize(static_cast<std::size_t>(dof_));
        subdomains_ready_ = true;

        total_nnz_ = 0;
        for (const auto& sd : subdomains_) total_nnz_ += sd.lu_val.size();
        for (const auto& clv : coarse_levels_) total_nnz_ += clv.stencil_nnz();
        return true;
    }

    template <class SideView>
    bool build(const GridView& g, const detail::EnergyMesh& mesh,
               const SideView& side_a, const SideView& side_b,
               ArrayView<const double> ks, bool solve_b,
               const std::array<ArrayView<const double>, 3>& anchor_views,
               const SparseMatrix& active_sou,
               ThreadPool& pool, double& row_scale_min, double& row_scale_max) {
        const SideView* sides[]{&side_a, &side_b};
        return build_with_cp(
            g, mesh, side_a, side_b, ks, solve_b, anchor_views, active_sou,
            [&](int s, std::size_t cell) -> double {
                return model_heat_capacity(anchor_views[static_cast<std::size_t>(s)][cell], *sides[s]->cp);
            },
            pool, row_scale_min, row_scale_max);
    }

    // Pack float32 copy of active_sou values once per Newton step to cut DRAM
    // traffic inside preconditioner residual evaluations by ~35%.
    void prepare_sou_f32(const SparseMatrix& active_sou, ThreadPool& pool) {
        const std::size_t nnz = static_cast<std::size_t>(active_sou.nonZeros());
        sou_vals_f32_.resize(nnz);
        const double* src = active_sou.valuePtr();
        float* dst = sou_vals_f32_.data();
        if (pool.thread_count() > 1 && nnz >= 65536) {
            pool.parallel_for(0, nnz, 16384, [&](std::size_t lo, std::size_t hi) {
                simd::f64_to_f32_range(src, dst, lo, hi);
            });
        } else {
            simd::f64_to_f32_range(src, dst, 0, nnz);
        }
        sou_vals_f32_ready_ = true;
    }

    // Apply 2-level multiplicative RAS-ILU(0) + Coarse Block-GMG preconditioner.
    template <class VecIn>
    void apply(const VecIn& rhs_in, const SparseMatrix& active_sou,
               Eigen::VectorXd& out, ThreadPool& pool) {
        const std::size_t dof = static_cast<std::size_t>(dof_);
        out.resize(dof_);

        // 1. Pre-smooth: parallel float32 RAS-ILU(0) directly from rhs_in into owned slice of out.
        const std::size_t n_sub = subdomains_.size();
        pool.parallel_for(0, n_sub, 1, [&](std::size_t t_lo, std::size_t t_hi) {
            for (std::size_t t = t_lo; t < t_hi; ++t) {
                solve_ras_from_expr(subdomains_[t], rhs_in, out.data(), subdomains_[t].loc_buf, false);
            }
        });

        // 2. Fine residual r = b - A_sou * x using float32 cached values + AVX2/FMA
        // (float64 accumulation) and normalized restriction into float32 coarse_levels_[0].
        const int* outer = active_sou.outerIndexPtr();
        const int* inner = active_sou.innerIndexPtr();
        const double* vals = active_sou.valuePtr();
        const float* vals_f32 = (sou_vals_f32_ready_ && sou_vals_f32_.size() == static_cast<std::size_t>(active_sou.nonZeros()))
            ? sou_vals_f32_.data() : nullptr;
        const double* xp = out.data();
        double* rp = res_buf_.data();
        rhs_buf_.resize(dof);
        double* bp_full = rhs_buf_.data();
        if (pool.thread_count() > 1 && dof >= 32768) {
            pool.parallel_for(0, dof, 8192, [&](std::size_t lo, std::size_t hi) {
                for (std::size_t row = lo; row < hi; ++row) bp_full[row] = rhs_in[static_cast<Eigen::Index>(row)];
            });
        } else {
            for (std::size_t row = 0; row < dof; ++row) bp_full[row] = rhs_in[static_cast<Eigen::Index>(row)];
        }

        auto compute_residual = [&]() {
            pool.parallel_for(0, dof, 4096, [&](std::size_t r_lo, std::size_t r_hi) {
                if (vals_f32) {
                    simd::csr_residual_f32_range(outer, inner, vals_f32, xp, bp_full, rp, r_lo, r_hi);
                } else {
                    for (std::size_t row = r_lo; row < r_hi; ++row) {
                        double ax = 0.;
                        const int b = outer[row], e = outer[row + 1];
                        for (int k = b; k < e; ++k) ax += vals[k] * xp[inner[k]];
                        rp[row] = bp_full[row] - ax;
                    }
                }
            });
        };
        compute_residual();
        {
            auto& lv1 = coarse_levels_[0];
            const auto cf = lv0_coarsen_;
            const int P = phases_;
            const std::size_t nx = coarse_nx_, ny = coarse_ny_, nz = coarse_nz_, sy = coarse_nz_;
            double* c_rhs = lv1.rhs.data();

            pool.parallel_for(0, lv1.nx, 2, [&](std::size_t I_lo, std::size_t I_hi) {
                for (std::size_t I = I_lo; I < I_hi; ++I) {
                    const std::size_t i0 = I * cf[0], i1 = std::min(i0 + cf[0], nx);
                    for (std::size_t J = 0; J < lv1.ny; ++J) {
                        const std::size_t j0 = J * cf[1], j1 = std::min(j0 + cf[1], ny);
                        const std::size_t c_base = (I * lv1.ny + J) * lv1.nz;
                        for (std::size_t K = 0; K < lv1.nz; ++K) {
                            const std::size_t co = (c_base + K) * static_cast<std::size_t>(P);
                            const std::size_t k0 = K * cf[2], k1 = std::min(k0 + cf[2], nz);
                            double acc0 = 0., acc1 = 0., acc2 = 0.;
                            for (std::size_t i = i0; i < i1; ++i) {
                                for (std::size_t j = j0; j < j1; ++j) {
                                    const std::size_t f_base = (i * ny + j) * sy;
                                    for (std::size_t k = k0; k < k1; ++k) {
                                        const std::size_t o = (f_base + k) * static_cast<std::size_t>(P);
                                        acc0 += rp[o + 0];
                                        acc1 += rp[o + 1];
                                        if (P == 3) acc2 += rp[o + 2];
                                    }
                                }
                            }
                            c_rhs[co + 0] = acc0;
                            c_rhs[co + 1] = acc1;
                            if (P == 3) c_rhs[co + 2] = acc2;
                        }
                    }
                }
            });

            // 3. Coarse W-cycle in exact float64 from coarse_levels_[0] down to dense LU.
            v_cycle(0, lv1.rhs, lv1.x, pool);
            if (coarse_levels_.size() >= 2) {
                compute_coarse_residual(lv1, lv1.rhs, lv1.x, lv1.rhs2, pool);
                v_cycle(0, lv1.rhs2, lv1.x2, pool);
                const std::size_t cn_dof = lv1.x.size();
                auto add_corr = [&](std::size_t lo, std::size_t hi) {
                    double* cx = lv1.x.data();
                    const double* dx = lv1.x2.data();
                    for (std::size_t q = lo; q < hi; ++q) cx[q] += dx[q];
                };
                if (pool.thread_count() > 1 && cn_dof >= 65536) pool.parallel_for(0, cn_dof, 16384, add_corr);
                else add_corr(0, cn_dof);
            }

            // 4. Prolongate coarse correction back into out.
            const double* ec = lv1.x.data();
            double* x_out = out.data();
            pool.parallel_for(0, lv1.nx, 2, [&](std::size_t I_lo, std::size_t I_hi) {
                for (std::size_t I = I_lo; I < I_hi; ++I) {
                    const std::size_t i0 = I * cf[0], i1 = std::min(i0 + cf[0], nx);
                    for (std::size_t J = 0; J < lv1.ny; ++J) {
                        const std::size_t j0 = J * cf[1], j1 = std::min(j0 + cf[1], ny);
                        const std::size_t c_base = (I * lv1.ny + J) * lv1.nz;
                        for (std::size_t K = 0; K < lv1.nz; ++K) {
                            const std::size_t co = (c_base + K) * static_cast<std::size_t>(P);
                            const double e0 = ec[co + 0];
                            const double e1 = ec[co + 1];
                            const double e2 = (P == 3) ? ec[co + 2] : 0.;
                            const std::size_t k0 = K * cf[2], k1 = std::min(k0 + cf[2], nz);
                            for (std::size_t i = i0; i < i1; ++i) {
                                for (std::size_t j = j0; j < j1; ++j) {
                                    const std::size_t f_base = (i * ny + j) * sy;
                                    for (std::size_t k = k0; k < k1; ++k) {
                                        const std::size_t o = (f_base + k) * static_cast<std::size_t>(P);
                                        x_out[o + 0] += e0;
                                        x_out[o + 1] += e1;
                                        if (P == 3) x_out[o + 2] += e2;
                                    }
                                }
                            }
                        }
                    }
                }
            });
        }

        // 5. Post-smooth when subdomains dropped to damped/pure FOU.
        if (need_post_smooth_) {
            compute_residual();
            const Eigen::Map<const Eigen::VectorXd> res_map(rp, dof_);
            pool.parallel_for(0, n_sub, 1, [&](std::size_t t_lo, std::size_t t_hi) {
                for (std::size_t t = t_lo; t < t_hi; ++t) {
                    solve_ras_from_expr(subdomains_[t], res_map, out.data(), subdomains_[t].loc_buf, true);
                }
            });
        }
    }

    bool valid() const noexcept { return coarse_ready_ && subdomains_ready_ && !coarse_levels_.empty() && !subdomains_.empty(); }
    std::size_t factor_nnz() const noexcept { return valid() ? total_nnz_ : 0; }

    // Keep coarse Galerkin levels + dense LU alive across Newton rebuilds on the same mesh.
    void invalidate_subdomains() {
        subdomains_.clear();
        subdomains_ready_ = false;
        total_nnz_ = 0;
    }

    void clear() {
        coarse_levels_.clear();
        coarse_ref_d0_.clear();
        subdomains_.clear();
        sou_vals_f32_.clear();
        sou_vals_f32_ready_ = false;
        coarse_ready_ = false;
        subdomains_ready_ = false;
        total_nnz_ = 0;
        coarse_nx_ = coarse_ny_ = coarse_nz_ = 0;
        coarse_ref_max_diag_ = 0.;
    }

private:
    static std::size_t face_idx(const GridView& g, std::size_t axis,
                                std::size_t i, std::size_t j, std::size_t k) noexcept {
        return (i * (g.ny + (axis == 1)) + j) * (g.nz + (axis == 2)) + k;
    }

    static bool invert_3x3(const double m[9], double inv[9]) noexcept {
        const double c00 = m[4] * m[8] - m[5] * m[7];
        const double c01 = m[5] * m[6] - m[3] * m[8];
        const double c02 = m[3] * m[7] - m[4] * m[6];
        const double det = m[0] * c00 + m[1] * c01 + m[2] * c02;
        if (!std::isfinite(det) || std::abs(det) <= 1e-300) return false;
        const double idet = 1. / det;
        inv[0] = c00 * idet;
        inv[1] = (m[2] * m[7] - m[1] * m[8]) * idet;
        inv[2] = (m[1] * m[5] - m[2] * m[4]) * idet;
        inv[3] = c01 * idet;
        inv[4] = (m[0] * m[8] - m[2] * m[6]) * idet;
        inv[5] = (m[2] * m[3] - m[0] * m[5]) * idet;
        inv[6] = c02 * idet;
        inv[7] = (m[1] * m[6] - m[0] * m[7]) * idet;
        inv[8] = (m[0] * m[4] - m[1] * m[3]) * idet;
        return true;
    }

    static bool invert_2x2(const double m[4], double inv[4]) noexcept {
        const double det = m[0] * m[3] - m[1] * m[2];
        if (!std::isfinite(det) || std::abs(det) <= 1e-300) return false;
        const double idet = 1. / det;
        inv[0] = m[3] * idet;
        inv[1] = -m[1] * idet;
        inv[2] = -m[2] * idet;
        inv[3] = m[0] * idet;
        return true;
    }

    // Complete in-place IKJ ILU(0) in float64 + conditioning probe, then pack
    // well-conditioned row-equilibrated factors into float32 inside sd.
    static bool finish_ilu0_and_probe(SubdomainIlu0& sd, std::vector<double>& lu_d,
                                      double pivot_rel_floor, double max_probe,
                                      bool stabilize_pivots = false) {
        const int m = sd.m;
        const int* rp = sd.row_ptr.data();
        const int* ci = sd.col_idx.data();
        const int* dp = sd.diag_pos.data();
        double* lv = lu_d.data();
        std::vector<double> id_d(static_cast<std::size_t>(m));
        double* id = id_d.data();

        for (int i = 0; i < m; ++i) {
            const int row_beg = rp[i];
            const int row_diag = dp[i];
            const int row_end = rp[i + 1];
            const double orig_d = lv[row_diag];
            for (int ki = row_beg; ki < row_diag; ++ki) {
                const int k = ci[ki];
                const double lik = lv[ki] * id[k];
                if (!std::isfinite(lik)) return false;
                lv[ki] = lik;
                int jk = dp[k] + 1;
                const int k_end = rp[k + 1];
                int ji = ki + 1;
                while (jk < k_end && ji < row_end) {
                    const int ck = ci[jk], cj = ci[ji];
                    if (ck == cj) {
                        lv[ji] -= lik * lv[jk];
                        ++jk; ++ji;
                    } else if (ck < cj) {
                        ++jk;
                    } else {
                        ++ji;
                    }
                }
            }
            double uii = lv[row_diag];
            const double min_piv = pivot_rel_floor * std::abs(orig_d);
            if (!std::isfinite(uii)) return false;
            if (std::abs(uii) < min_piv || (stabilize_pivots && uii * orig_d <= 0.)) {
                if (!stabilize_pivots) return false;
                uii = std::copysign(min_piv, orig_d);
                lv[row_diag] = uii;
            }
            id[i] = 1. / uii;
            if (!std::isfinite(id[i])) return false;
        }

        // Dimensionless conditioning probe on row-equilibrated L U probe = 1.
        std::vector<double> probe(static_cast<std::size_t>(m), 1.);
        for (int i = 0; i < m; ++i) {
            double s = probe[static_cast<std::size_t>(i)];
            for (int k = rp[i]; k < dp[i]; ++k) s -= lv[k] * probe[static_cast<std::size_t>(ci[k])];
            probe[static_cast<std::size_t>(i)] = s;
        }
        double max_p = 0.;
        for (int i = m - 1; i >= 0; --i) {
            double s = probe[static_cast<std::size_t>(i)];
            for (int k = dp[i] + 1; k < rp[i + 1]; ++k) s -= lv[k] * probe[static_cast<std::size_t>(ci[k])];
            const double val = s * id[i];
            if (!std::isfinite(val)) return false;
            probe[static_cast<std::size_t>(i)] = val;
            max_p = std::max(max_p, std::abs(val));
        }
        if (!(max_p < max_probe)) return false;

        sd.lu_val.resize(lu_d.size());
        for (std::size_t k = 0; k < lu_d.size(); ++k) sd.lu_val[k] = static_cast<float>(lu_d[k]);
        sd.inv_diag.resize(static_cast<std::size_t>(m));
        for (int i = 0; i < m; ++i) sd.inv_diag[static_cast<std::size_t>(i)] = static_cast<float>(id_d[static_cast<std::size_t>(i)]);
        return true;
    }

    static double fou_entry(const Level& lv0, std::size_t p, int s, int gcell, int gs) noexcept {
        const int P = lv0.phases;
        const std::size_t q = static_cast<std::size_t>(gcell);
        if (q == p) {
            if (gs == s) {
                if (s == 0) return lv0.d0[p];
                if (P == 3 && s == 1) return lv0.d1[p];
                return lv0.d2[p];
            }
            if (P == 3) {
                if ((s == 0 && gs == 2) || (s == 2 && gs == 0)) return -lv0.ha[p];
                if ((s == 1 && gs == 2) || (s == 2 && gs == 1)) return -lv0.hb[p];
                return 0.;
            }
            return -lv0.ha[p];
        }
        if (gs != s) return 0.;
        if (q + lv0.sx == p) return lv0.xm[s][p];
        if (q == p + lv0.sx) return lv0.xp[s][p];
        if (q + lv0.sy == p) return lv0.ym[s][p];
        if (q == p + lv0.sy) return lv0.yp[s][p];
        if (q + 1 == p) return lv0.zm[s][p];
        if (q == p + 1) return lv0.zp[s][p];
        return 0.;
    }

    // Per-row adaptive SOU/FOU blending for fallback tiers: keeps beta_base on
    // normal SOU convection rows (where pos_off / diag ~ 1/3) and damps only
    // extreme non-M-matrix rows exceeding 0.45 * diag.
    static double row_adaptive_beta(int gr, int s, int solid_slot, double beta_base,
                                    const int* outer, const int* inner, const double* vals) noexcept {
        if (s == solid_slot) return 1.0;
        double diag = 0., pos_off = 0.;
        for (int k = outer[gr]; k < outer[gr + 1]; ++k) {
            const double v = vals[k];
            if (inner[k] == gr) diag = v;
            else if (v > 0.) pos_off += v;
        }
        if (!(diag > 0.)) return 0.;
        if (pos_off <= 0.45 * diag) return beta_base;
        return std::min(beta_base, 0.45 * diag / pos_off);
    }

    static bool factorize_subdomain_sou(const SparseMatrix& a, const Level& lv0,
                                        SubdomainIlu0& sd, double beta_base, bool adaptive) {
        const int m = sd.m;
        if (m <= 0) return true;
        const int P = sd.phases;
        const int solid_slot = (P == 3) ? 2 : 1;
        const std::size_t nx = sd.nx, ny = sd.ny, nz = sd.nz;
        const std::size_t sx = ny * nz;
        const int ax = sd.cut_axis;
        const std::size_t ec0 = sd.ext_c0, ec1 = sd.ext_c1, d_ext = ec1 - ec0;
        const int* outer = a.outerIndexPtr();
        const int* inner = a.innerIndexPtr();
        const double* vals = a.valuePtr();

        sd.row_ptr.resize(static_cast<std::size_t>(m) + 1);
        sd.diag_pos.resize(static_cast<std::size_t>(m));
        sd.row_scale.resize(static_cast<std::size_t>(m));
        sd.col_idx.clear();
        sd.col_idx.reserve(static_cast<std::size_t>(m) * 10);
        std::vector<double> lu_d;
        lu_d.reserve(static_cast<std::size_t>(m) * 10);

        auto entry_val = [&](std::size_t p, int s, int gc, double v_sou, double b_row) noexcept -> double {
            if (b_row >= 1.) return v_sou;
            const int gcell = gc / P;
            const int gs = gc - gcell * P;
            return b_row * v_sou + (1. - b_row) * fou_entry(lv0, p, s, gcell, gs);
        };

        if (ax == 0) {
            const int r0 = static_cast<int>(ec0 * sx) * P;
            const int r1 = r0 + m;
            for (int i = 0; i < m; ++i) {
                const int gr = r0 + i;
                const std::size_t p = static_cast<std::size_t>(gr / P);
                const int s = gr - static_cast<int>(p) * P;
                const double b_row = adaptive
                    ? row_adaptive_beta(gr, s, solid_slot, beta_base, outer, inner, vals)
                    : beta_base;
                double row_max = 0.;
                for (int k = outer[gr]; k < outer[gr + 1]; ++k) {
                    const double av = std::abs(entry_val(p, s, inner[k], vals[k], b_row));
                    if (!std::isfinite(av)) return false;
                    if (av > row_max) row_max = av;
                }
                if (!(row_max > 0.)) return false;
                const double sc = 1. / row_max;
                sd.row_scale[static_cast<std::size_t>(i)] = static_cast<float>(sc);
                sd.row_ptr[static_cast<std::size_t>(i)] = static_cast<int>(sd.col_idx.size());
                int dpos = -1;
                for (int k = outer[gr]; k < outer[gr + 1]; ++k) {
                    const int gc = inner[k];
                    if (gc < r0 || gc >= r1) continue;
                    const int lc = gc - r0;
                    if (lc == i) dpos = static_cast<int>(sd.col_idx.size());
                    sd.col_idx.push_back(lc);
                    lu_d.push_back(entry_val(p, s, gc, vals[k], b_row) * sc);
                }
                if (dpos < 0 || lu_d[static_cast<std::size_t>(dpos)] == 0.) return false;
                sd.diag_pos[static_cast<std::size_t>(i)] = dpos;
            }
        } else {
            const std::size_t j0 = (ax == 1) ? ec0 : 0, j1 = (ax == 1) ? ec1 : ny;
            const std::size_t k0 = (ax == 2) ? ec0 : 0, k1 = (ax == 2) ? ec1 : nz;
            int lr = 0;
            for (std::size_t i = 0; i < nx; ++i) {
                for (std::size_t j = j0; j < j1; ++j) {
                    for (std::size_t k = k0; k < k1; ++k) {
                        const std::size_t p = (i * ny + j) * nz + k;
                        const int gbase = static_cast<int>(p) * P;
                        for (int s = 0; s < P; ++s, ++lr) {
                            const int gr = gbase + s;
                            const double b_row = adaptive
                                ? row_adaptive_beta(gr, s, solid_slot, beta_base, outer, inner, vals)
                                : beta_base;
                            double row_max = 0.;
                            for (int idx = outer[gr]; idx < outer[gr + 1]; ++idx) {
                                const double av = std::abs(entry_val(p, s, inner[idx], vals[idx], b_row));
                                if (!std::isfinite(av)) return false;
                                if (av > row_max) row_max = av;
                            }
                            if (!(row_max > 0.)) return false;
                            const double sc = 1. / row_max;
                            sd.row_scale[static_cast<std::size_t>(lr)] = static_cast<float>(sc);
                            sd.row_ptr[static_cast<std::size_t>(lr)] = static_cast<int>(sd.col_idx.size());
                            int dpos = -1;
                            for (int idx = outer[gr]; idx < outer[gr + 1]; ++idx) {
                                const int gc = inner[idx];
                                const int gcell = gc / P;
                                const int gs = gc - gcell * P;
                                const std::size_t gi = static_cast<std::size_t>(gcell) / sx;
                                const std::size_t rem = static_cast<std::size_t>(gcell) - gi * sx;
                                const std::size_t gj = rem / nz;
                                const std::size_t gk = rem - gj * nz;
                                int lc = -1;
                                if (ax == 1) {
                                    if (gj < ec0 || gj >= ec1) continue;
                                    lc = static_cast<int>((gi * d_ext + (gj - ec0)) * nz + gk) * P + gs;
                                } else {
                                    if (gk < ec0 || gk >= ec1) continue;
                                    lc = static_cast<int>((gi * ny + gj) * d_ext + (gk - ec0)) * P + gs;
                                }
                                if (lc == lr) dpos = static_cast<int>(sd.col_idx.size());
                                sd.col_idx.push_back(lc);
                                lu_d.push_back(entry_val(p, s, gc, vals[idx], b_row) * sc);
                            }
                            if (dpos < 0 || lu_d[static_cast<std::size_t>(dpos)] == 0.) return false;
                            sd.diag_pos[static_cast<std::size_t>(lr)] = dpos;
                        }
                    }
                }
            }
        }
        sd.row_ptr[static_cast<std::size_t>(m)] = static_cast<int>(sd.col_idx.size());

        const bool blended = adaptive || beta_base < 1.;
        // Keep a tighter conditioning probe on <=100-span grids so unstable
        // non-M-matrix SOU factors drop cleanly to blended/FOU, while allowing
        // longer-chain (e.g. nx=200) healthy Tier 0 SOU factors to remain intact.
        const std::size_t n_span = std::max({sd.nx, sd.ny, sd.nz});
        const double probe_cap = (n_span <= 100U) ? (blended ? 5e4 : 2e4) : (blended ? 2e5 : 1e5);
        return finish_ilu0_and_probe(sd, lu_d, blended ? 0.05 : 0.12, probe_cap, true);
    }

    static bool factorize_subdomain_fou(const Level& lv0, SubdomainIlu0& sd) {
        const int P = lv0.phases;
        const int m = sd.m;
        if (m <= 0) return true;
        const int ax = sd.cut_axis;
        const std::size_t ec0 = sd.ext_c0, ec1 = sd.ext_c1, d_ext = ec1 - ec0;
        const std::size_t i0 = (ax == 0) ? ec0 : 0, i1 = (ax == 0) ? ec1 : lv0.nx;
        const std::size_t j0 = (ax == 1) ? ec0 : 0, j1 = (ax == 1) ? ec1 : lv0.ny;
        const std::size_t k0 = (ax == 2) ? ec0 : 0, k1 = (ax == 2) ? ec1 : lv0.nz;
        const std::size_t lny = (ax == 1) ? d_ext : lv0.ny;
        const std::size_t lnz = (ax == 2) ? d_ext : lv0.nz;
        const int lsx_dof = static_cast<int>(lny * lnz) * P;
        const int lsy_dof = static_cast<int>(lnz) * P;

        sd.row_ptr.resize(static_cast<std::size_t>(m) + 1);
        sd.diag_pos.resize(static_cast<std::size_t>(m));
        sd.row_scale.resize(static_cast<std::size_t>(m));
        sd.col_idx.clear();
        sd.col_idx.reserve(static_cast<std::size_t>(m) * 9);
        std::vector<double> lu_d;
        lu_d.reserve(static_cast<std::size_t>(m) * 9);

        std::array<std::pair<int, double>, 12> row_buf{};
        int base_l = 0;
        for (std::size_t i = i0; i < i1; ++i) {
            for (std::size_t j = j0; j < j1; ++j) {
                for (std::size_t k = k0; k < k1; ++k, base_l += P) {
                    const std::size_t p = (i * lv0.ny + j) * lv0.nz + k;
                    for (int s = 0; s < P; ++s) {
                        const int lr = base_l + s;
                        int cnt = 0;
                        auto add = [&](int lc, double v) {
                            if (lc < 0 || lc >= m || v == 0.) return;
                            row_buf[static_cast<std::size_t>(cnt++)] = {lc, v};
                        };
                        if (i > i0) add(lr - lsx_dof, lv0.xm[s][p]);
                        if (j > j0) add(lr - lsy_dof, lv0.ym[s][p]);
                        if (k > k0) add(lr - P, lv0.zm[s][p]);

                        if (P == 3) {
                            if (s == 0) {
                                add(lr, lv0.d0[p]);
                                if (lv0.ha[p] != 0.) add(base_l + 2, -lv0.ha[p]);
                            } else if (s == 1) {
                                add(lr, lv0.d1[p]);
                                if (lv0.hb[p] != 0.) add(base_l + 2, -lv0.hb[p]);
                            } else {
                                if (lv0.ha[p] != 0.) add(base_l + 0, -lv0.ha[p]);
                                if (lv0.hb[p] != 0.) add(base_l + 1, -lv0.hb[p]);
                                add(lr, lv0.d2[p]);
                            }
                        } else {
                            if (s == 0) {
                                add(lr, lv0.d0[p]);
                                if (lv0.ha[p] != 0.) add(base_l + 1, -lv0.ha[p]);
                            } else {
                                if (lv0.ha[p] != 0.) add(base_l + 0, -lv0.ha[p]);
                                add(lr, lv0.d2[p]);
                            }
                        }

                        if (k + 1 < k1) add(lr + P, lv0.zp[s][p]);
                        if (j + 1 < j1) add(lr + lsy_dof, lv0.yp[s][p]);
                        if (i + 1 < i1) add(lr + lsx_dof, lv0.xp[s][p]);

                        std::sort(row_buf.begin(), row_buf.begin() + cnt,
                                  [](const auto& u, const auto& v) { return u.first < v.first; });
                        double rmax = 0.;
                        for (int q = 0; q < cnt; ++q) rmax = std::max(rmax, std::abs(row_buf[static_cast<std::size_t>(q)].second));
                        if (!(rmax > 0.)) return false;
                        const double sc = 1. / rmax;
                        sd.row_scale[static_cast<std::size_t>(lr)] = static_cast<float>(sc);
                        sd.row_ptr[static_cast<std::size_t>(lr)] = static_cast<int>(sd.col_idx.size());
                        int dpos = -1;
                        for (int q = 0; q < cnt; ++q) {
                            const int lc = row_buf[static_cast<std::size_t>(q)].first;
                            if (lc == lr) dpos = static_cast<int>(sd.col_idx.size());
                            sd.col_idx.push_back(lc);
                            lu_d.push_back(row_buf[static_cast<std::size_t>(q)].second * sc);
                        }
                        if (dpos < 0) return false;
                        sd.diag_pos[static_cast<std::size_t>(lr)] = dpos;
                    }
                }
            }
        }
        sd.row_ptr[static_cast<std::size_t>(m)] = static_cast<int>(sd.col_idx.size());

        return finish_ilu0_and_probe(sd, lu_d, 1e-10, 1e8, false);
    }

    template <class VecIn>
    static void solve_ras_from_expr(const SubdomainIlu0& sd, const VecIn& rhs_in,
                                    double* dst, std::vector<float>& loc,
                                    bool accumulate) {
        const int m = sd.m;
        const int P = sd.phases;
        const int ax = sd.cut_axis;
        const std::size_t nx = sd.nx, ny = sd.ny, nz = sd.nz;
        const std::size_t ec0 = sd.ext_c0, ec1 = sd.ext_c1, d_ext = ec1 - ec0;
        const int* rp = sd.row_ptr.data();
        const int* ci = sd.col_idx.data();
        const int* dp = sd.diag_pos.data();
        const float* rs = sd.row_scale.data();
        const float* lv = sd.lu_val.data();
        const float* id = sd.inv_diag.data();
        const double omega = sd.omega;
        loc.resize(static_cast<std::size_t>(m));
        float* x = loc.data();

        // Single-pass gather into local contiguous float32 buffer; only run a rescaled
        // fallback pass if extreme magnitudes risk float32 underflow/overflow.
        double rhs_max = 0.;
        if (ax == 0) {
            const int r0 = static_cast<int>(ec0 * ny * nz) * P;
            for (int i = 0; i < m; ++i) {
                const double v = rhs_in[static_cast<Eigen::Index>(r0 + i)] * static_cast<double>(rs[i]);
                rhs_max = std::max(rhs_max, std::abs(v));
                x[i] = static_cast<float>(v);
            }
        } else if (ax == 1) {
            const std::size_t line_len = nz * static_cast<std::size_t>(P);
            int lr = 0;
            for (std::size_t i = 0; i < nx; ++i) {
                for (std::size_t j = ec0; j < ec1; ++j) {
                    const std::size_t g0 = (i * ny + j) * line_len;
                    for (std::size_t q = 0; q < line_len; ++q, ++lr) {
                        const double v = rhs_in[static_cast<Eigen::Index>(g0 + q)] * static_cast<double>(rs[lr]);
                        rhs_max = std::max(rhs_max, std::abs(v));
                        x[lr] = static_cast<float>(v);
                    }
                }
            }
        } else {
            const std::size_t seg_len = d_ext * static_cast<std::size_t>(P);
            const std::size_t z_stride = nz * static_cast<std::size_t>(P);
            const std::size_t k_off = ec0 * static_cast<std::size_t>(P);
            int lr = 0;
            for (std::size_t i = 0; i < nx; ++i) {
                for (std::size_t j = 0; j < ny; ++j) {
                    const std::size_t g0 = (i * ny + j) * z_stride + k_off;
                    for (std::size_t q = 0; q < seg_len; ++q, ++lr) {
                        const double v = rhs_in[static_cast<Eigen::Index>(g0 + q)] * static_cast<double>(rs[lr]);
                        rhs_max = std::max(rhs_max, std::abs(v));
                        x[lr] = static_cast<float>(v);
                    }
                }
            }
        }
        double out_scale = omega;
        if (!std::isfinite(rhs_max) || rhs_max == 0.) {
            out_scale = 0.;
            std::fill_n(x, m, 0.f);
        } else if (rhs_max > 1e15 || rhs_max < 1e-15) {
            const double inv_s = 1. / rhs_max;
            out_scale = rhs_max * omega;
            if (ax == 0) {
                const int r0 = static_cast<int>(ec0 * ny * nz) * P;
                for (int i = 0; i < m; ++i) {
                    x[i] = static_cast<float>(rhs_in[static_cast<Eigen::Index>(r0 + i)] * static_cast<double>(rs[i]) * inv_s);
                }
            } else if (ax == 1) {
                const std::size_t line_len = nz * static_cast<std::size_t>(P);
                int lr = 0;
                for (std::size_t i = 0; i < nx; ++i) {
                    for (std::size_t j = ec0; j < ec1; ++j) {
                        const std::size_t g0 = (i * ny + j) * line_len;
                        for (std::size_t q = 0; q < line_len; ++q, ++lr) {
                            x[lr] = static_cast<float>(rhs_in[static_cast<Eigen::Index>(g0 + q)] * static_cast<double>(rs[lr]) * inv_s);
                        }
                    }
                }
            } else {
                const std::size_t seg_len = d_ext * static_cast<std::size_t>(P);
                const std::size_t z_stride = nz * static_cast<std::size_t>(P);
                const std::size_t k_off = ec0 * static_cast<std::size_t>(P);
                int lr = 0;
                for (std::size_t i = 0; i < nx; ++i) {
                    for (std::size_t j = 0; j < ny; ++j) {
                        const std::size_t g0 = (i * ny + j) * z_stride + k_off;
                        for (std::size_t q = 0; q < seg_len; ++q, ++lr) {
                            x[lr] = static_cast<float>(rhs_in[static_cast<Eigen::Index>(g0 + q)] * static_cast<double>(rs[lr]) * inv_s);
                        }
                    }
                }
            }
        }

        simd::ras_ilu0_trisolve_f32(m, rp, ci, dp, lv, id, x);

        auto write_seg = [&](const float* src_seg, double* dst_seg, std::size_t len) {
            if (accumulate) {
                for (std::size_t q = 0; q < len; ++q) dst_seg[q] += static_cast<double>(src_seg[q]) * out_scale;
            } else {
                for (std::size_t q = 0; q < len; ++q) dst_seg[q] = static_cast<double>(src_seg[q]) * out_scale;
            }
        };

        if (ax == 0) {
            const std::size_t plane_dof = ny * nz * static_cast<std::size_t>(P);
            const std::size_t off = (sd.own_c0 - ec0) * plane_dof;
            const std::size_t len = (sd.own_c1 - sd.own_c0) * plane_dof;
            write_seg(x + off, dst + sd.own_c0 * plane_dof, len);
        } else if (ax == 1) {
            const std::size_t line_len = nz * static_cast<std::size_t>(P);
            const std::size_t own_len = (sd.own_c1 - sd.own_c0) * line_len;
            const std::size_t loc_off = (sd.own_c0 - ec0) * line_len;
            const std::size_t loc_slab = d_ext * line_len;
            for (std::size_t i = 0; i < nx; ++i) {
                const std::size_t g0 = (i * ny + sd.own_c0) * line_len;
                const std::size_t l0 = i * loc_slab + loc_off;
                write_seg(x + l0, dst + g0, own_len);
            }
        } else {
            const std::size_t own_len = (sd.own_c1 - sd.own_c0) * static_cast<std::size_t>(P);
            const std::size_t z_stride = nz * static_cast<std::size_t>(P);
            const std::size_t loc_stride = d_ext * static_cast<std::size_t>(P);
            const std::size_t g_koff = sd.own_c0 * static_cast<std::size_t>(P);
            const std::size_t l_koff = (sd.own_c0 - ec0) * static_cast<std::size_t>(P);
            for (std::size_t i = 0; i < nx; ++i) {
                for (std::size_t j = 0; j < ny; ++j) {
                    const std::size_t ij = i * ny + j;
                    write_seg(x + ij * loc_stride + l_koff, dst + ij * z_stride + g_koff, own_len);
                }
            }
        }
    }

    static void prepare_coarse_level(Level& lv, ThreadPool& pool) {
        const int P = lv.phases;
        const std::size_t n = lv.n;
        const std::size_t bsz = static_cast<std::size_t>(P * P);
        lv.inv_blk.assign(n * bsz, 0.);
        lv.x.assign(n * static_cast<std::size_t>(P), 0.);
        lv.rhs.assign(n * static_cast<std::size_t>(P), 0.);
        lv.x2.assign(n * static_cast<std::size_t>(P), 0.);
        lv.rhs2.assign(n * static_cast<std::size_t>(P), 0.);

        auto run = [&](std::size_t lo, std::size_t hi) {
            for (std::size_t p = lo; p < hi; ++p) {
                double* inv_d = &lv.inv_blk[p * bsz];
                if (P == 3) {
                    const double m[9]{lv.d0[p], 0., -lv.ha[p], 0., lv.d1[p], -lv.hb[p],
                                      -lv.ha[p], -lv.hb[p], lv.d2[p]};
                    if (!invert_3x3(m, inv_d)) {
                        std::fill_n(inv_d, 9, 0.);
                        inv_d[0] = lv.d0[p] > 0. ? 1. / lv.d0[p] : 0.;
                        inv_d[4] = lv.d1[p] > 0. ? 1. / lv.d1[p] : 0.;
                        inv_d[8] = lv.d2[p] > 0. ? 1. / lv.d2[p] : 0.;
                    }
                } else {
                    const double m[4]{lv.d0[p], -lv.ha[p], -lv.ha[p], lv.d2[p]};
                    if (!invert_2x2(m, inv_d)) {
                        std::fill_n(inv_d, 4, 0.);
                        inv_d[0] = lv.d0[p] > 0. ? 1. / lv.d0[p] : 0.;
                        inv_d[3] = lv.d2[p] > 0. ? 1. / lv.d2[p] : 0.;
                    }
                }
            }
        };
        if (pool.thread_count() > 1 && n >= 16384) pool.parallel_for(0, n, 4096, run);
        else run(0, n);
    }

    template <class SideView, class HeatCapacityFn>
    static bool assemble_fine_fou(const GridView& g, const detail::EnergyMesh& mesh,
                                  const SideView& side_a, const SideView& side_b,
                                  ArrayView<const double> ks, bool solve_b,
                                  const std::array<ArrayView<const double>, 3>& anchor_views,
                                  HeatCapacityFn&& cell_cp,
                                  ThreadPool& pool, Level& lv,
                                  double& row_scale_min, double& row_scale_max,
                                  std::array<double, 3>& flux_a,
                                  std::array<double, 3>& flux_b,
                                  double& max_diag_out) {
        (void)anchor_views;
        const std::size_t nx = g.nx, ny = g.ny, nz = g.nz;
        const std::size_t n = nx * ny * nz;
        const int P = solve_b ? 3 : 2;
        const int solid_slot = solve_b ? 2 : 1;

        lv.nx = nx; lv.ny = ny; lv.nz = nz;
        lv.n = n; lv.sx = ny * nz; lv.sy = nz;
        lv.phases = P;
        lv.d0.assign(n, 0.);
        lv.d1.assign(solve_b ? n : 0, 0.);
        lv.d2.assign(n, 0.);
        lv.ha.assign(n, 0.);
        lv.hb.assign(solve_b ? n : 0, 0.);
        for (int s = 0; s < P; ++s) {
            lv.xm[s].assign(n, 0.); lv.xp[s].assign(n, 0.);
            lv.ym[s].assign(n, 0.); lv.yp[s].assign(n, 0.);
            lv.zm[s].assign(n, 0.); lv.zp[s].assign(n, 0.);
        }

        const EnergyPhase epa{side_a.conductivity, side_a.hv, side_a.source, {},
                              side_a.boundary, true, side_a.strict_boundary};
        const EnergyPhase epb{side_b.conductivity, side_b.hv, side_b.source, {},
                              side_b.boundary, true, side_b.strict_boundary};
        const SideView* sides[]{&side_a, &side_b};

        struct ScaleBounds {
            double s_min = std::numeric_limits<double>::infinity(), s_max = 0., d_max = 0.;
            std::array<double, 3> fa{0., 0., 0.}, fb{0., 0., 0.};
            int ok = 1;
        };
        const ScaleBounds bounds = pool.parallel_reduce(
            0, nx, 2, ScaleBounds{},
            [&](std::size_t i_lo, std::size_t i_hi) {
                ScaleBounds loc;
                auto fill_phase_diff = [&](std::size_t p, const std::array<std::size_t, 3>& c,
                                           int slot, const detail::EnergyDiffusion& diff, double& diag_out) {
                    double diag = 0.;
                    for (std::size_t axis = 0; axis < 3; ++axis) {
                        for (int sign : {-1, 1}) {
                            const double G = diff.face[2 * axis + (sign > 0)];
                            if (mesh.inside(c, axis, sign)) {
                                if (G != 0.) {
                                    diag += G;
                                    if (axis == 0) (sign < 0 ? lv.xm[slot][p] : lv.xp[slot][p]) -= G;
                                    else if (axis == 1) (sign < 0 ? lv.ym[slot][p] : lv.yp[slot][p]) -= G;
                                    else (sign < 0 ? lv.zm[slot][p] : lv.zp[slot][p]) -= G;
                                }
                            } else if (G != 0.) {
                                diag += G;
                            }
                        }
                    }
                    if (diff.inlet.neighbor > 0.) {
                        diag += diff.inlet.neighbor;
                        const std::size_t nb = diff.inlet.neighbor_cell;
                        if (nb + lv.sx == p) lv.xm[slot][p] -= diff.inlet.neighbor;
                        else if (nb == p + lv.sx) lv.xp[slot][p] -= diff.inlet.neighbor;
                        else if (nb + lv.sy == p) lv.ym[slot][p] -= diff.inlet.neighbor;
                        else if (nb == p + lv.sy) lv.yp[slot][p] -= diff.inlet.neighbor;
                        else if (nb + 1 == p) lv.zm[slot][p] -= diff.inlet.neighbor;
                        else if (nb == p + 1) lv.zp[slot][p] -= diff.inlet.neighbor;
                    }
                    diag_out += diag;
                };

                auto fill_fluid_adv = [&](std::size_t p, const std::array<std::size_t, 3>& c,
                                          int side_idx, int slot, double& diag_out) -> bool {
                    const auto& side = *sides[side_idx];
                    const std::size_t dims[3]{nx, ny, nz};
                    for (std::size_t axis = 0; axis < 3; ++axis) {
                        const std::size_t count = dims[axis];
                        for (std::size_t sf = 0; sf < 2; ++sf) {
                            const std::size_t fi = c[0] + (axis == 0 ? sf : 0);
                            const std::size_t fj = c[1] + (axis == 1 ? sf : 0);
                            const std::size_t fk = c[2] + (axis == 2 ? sf : 0);
                            const double mass = side.mass[axis][face_idx(g, axis, fi, fj, fk)];
                            if (mass == 0.) continue;
                            const std::size_t pos = c[axis] + sf;
                            if (pos > 0 && pos < count) {
                                const std::size_t u = mass >= 0. ? pos - 1 : pos;
                                const std::size_t ui = axis == 0 ? u : c[0];
                                const std::size_t uj = axis == 1 ? u : c[1];
                                const std::size_t uk = axis == 2 ? u : c[2];
                                const std::size_t up_cell = (ui * ny + uj) * nz + uk;
                                const double m_cp = mass * cell_cp(side_idx, up_cell);
                                if (!std::isfinite(m_cp)) return false;
                                (side_idx == 0 ? loc.fa : loc.fb)[axis] += std::abs(m_cp);
                                const double val = (sf == 1 ? 1. : -1.) * m_cp;
                                if (up_cell == p) {
                                    diag_out += val;
                                } else {
                                    if (axis == 0) (sf == 0 ? lv.xm[slot][p] : lv.xp[slot][p]) += val;
                                    else if (axis == 1) (sf == 0 ? lv.ym[slot][p] : lv.yp[slot][p]) += val;
                                    else (sf == 0 ? lv.zm[slot][p] : lv.zp[slot][p]) += val;
                                }
                            } else {
                                const double outward = (pos == 0 ? -1. : 1.) * mass;
                                if (outward <= 0.) continue;
                                const double val = outward * cell_cp(side_idx, p);
                                if (!std::isfinite(val)) return false;
                                diag_out += val;
                            }
                        }
                    }
                    return true;
                };

                for (std::size_t i = i_lo; i < i_hi && loc.ok; ++i) {
                    for (std::size_t j = 0; j < ny && loc.ok; ++j) {
                        const std::size_t row_base = (i * ny + j) * nz;
                        for (std::size_t k = 0; k < nz; ++k) {
                            const std::size_t p = row_base + k;
                            const std::array<std::size_t, 3> c{i, j, k};
                            const double vol = g.dx[i] * g.dy[j] * g.dz[k];
                            const double ha = side_a.hv[p] * vol;
                            const double hb = side_b.hv[p] * vol;
                            lv.ha[p] = ha;
                            if (solve_b) lv.hb[p] = hb;

                            double da = ha;
                            fill_phase_diff(p, c, 0, detail::energy_diffusion(mesh, epa, p), da);
                            if (!fill_fluid_adv(p, c, 0, 0, da)) { loc.ok = 0; break; }
                            if (!(da > 0.)) { loc.ok = 0; break; }
                            lv.d0[p] = da;

                            double db = 0.;
                            if (solve_b) {
                                db = hb;
                                fill_phase_diff(p, c, 1, detail::energy_diffusion(mesh, epb, p), db);
                                if (!fill_fluid_adv(p, c, 1, 1, db)) { loc.ok = 0; break; }
                                if (!(db > 0.)) { loc.ok = 0; break; }
                                lv.d1[p] = db;
                            }

                            double ds = ha + hb;
                            fill_phase_diff(p, c, solid_slot, detail::energy_diffusion(mesh, ks, p), ds);
                            if (!(ds > 0.)) { loc.ok = 0; break; }
                            lv.d2[p] = ds;

                            for (double dval : {da, solve_b ? db : da, ds}) {
                                loc.d_max = std::max(loc.d_max, dval);
                                const double sc = 1. / dval;
                                loc.s_min = std::min(loc.s_min, sc);
                                loc.s_max = std::max(loc.s_max, sc);
                            }
                        }
                    }
                }
                return loc;
            },
            [](const ScaleBounds& a, const ScaleBounds& b) {
                return ScaleBounds{
                    std::min(a.s_min, b.s_min),
                    std::max(a.s_max, b.s_max),
                    std::max(a.d_max, b.d_max),
                    {a.fa[0] + b.fa[0], a.fa[1] + b.fa[1], a.fa[2] + b.fa[2]},
                    {a.fb[0] + b.fb[0], a.fb[1] + b.fb[1], a.fb[2] + b.fb[2]},
                    a.ok && b.ok ? 1 : 0};
            });

        if (!bounds.ok) return false;
        row_scale_min = std::isfinite(bounds.s_min) ? bounds.s_min : 1.;
        row_scale_max = bounds.s_max > 0. ? bounds.s_max : 1.;
        max_diag_out = bounds.d_max;
        flux_a = bounds.fa;
        flux_b = bounds.fb;
        return true;
    }

    static bool coarsen_level(Level& fine, Level& coarse, ThreadPool& pool) {
        const int P = fine.phases;
        // Measure per-phase directional coupling so a heavy phase (e.g. sCO2 or Water
        // with 200-2000x larger mdot*cp) cannot drown out the lighter phase's flow axis
        // and force 1D-only coarsening ({2,1,1}) with huge coarse grids.
        struct Means {
            std::array<double, 3> sx{}, sy{}, sz{};
            std::size_t cx = 0, cy = 0, cz = 0;
        };
        auto scan_means = [&](std::size_t i_lo, std::size_t i_hi) {
            Means loc;
            for (std::size_t i = i_lo; i < i_hi; ++i) {
                for (std::size_t j = 0; j < fine.ny; ++j) {
                    const std::size_t base = (i * fine.ny + j) * fine.sy;
                    for (std::size_t k = 0; k < fine.nz; ++k) {
                        const std::size_t p = base + k;
                        if (i + 1 < fine.nx) {
                            for (int s = 0; s < P; ++s)
                                loc.sx[static_cast<std::size_t>(s)] += std::abs(fine.xp[s][p]) + std::abs(fine.xm[s][p + fine.sx]);
                            ++loc.cx;
                        }
                        if (j + 1 < fine.ny) {
                            for (int s = 0; s < P; ++s)
                                loc.sy[static_cast<std::size_t>(s)] += std::abs(fine.yp[s][p]) + std::abs(fine.ym[s][p + fine.sy]);
                            ++loc.cy;
                        }
                        if (k + 1 < fine.nz) {
                            for (int s = 0; s < P; ++s)
                                loc.sz[static_cast<std::size_t>(s)] += std::abs(fine.zp[s][p]) + std::abs(fine.zm[s][p + 1]);
                            ++loc.cz;
                        }
                    }
                }
            }
            return loc;
        };
        const Means m = (pool.thread_count() > 1 && fine.n >= 16384)
            ? pool.parallel_reduce(0, fine.nx, 4, Means{}, scan_means,
                [](const Means& a, const Means& b) {
                    Means out;
                    for (std::size_t s = 0; s < 3; ++s) {
                        out.sx[s] = a.sx[s] + b.sx[s];
                        out.sy[s] = a.sy[s] + b.sy[s];
                        out.sz[s] = a.sz[s] + b.sz[s];
                    }
                    out.cx = a.cx + b.cx; out.cy = a.cy + b.cy; out.cz = a.cz + b.cz;
                    return out;
                })
            : scan_means(0, fine.nx);

        double mx = 0., my = 0., mz = 0.;
        for (int s = 0; s < P; ++s) {
            const std::size_t idx = static_cast<std::size_t>(s);
            const double ax = (fine.nx >= 2 && m.cx > 0) ? m.sx[idx] / static_cast<double>(m.cx) : 0.;
            const double ay = (fine.ny >= 2 && m.cy > 0) ? m.sy[idx] / static_cast<double>(m.cy) : 0.;
            const double az = (fine.nz >= 2 && m.cz > 0) ? m.sz[idx] / static_cast<double>(m.cz) : 0.;
            const double smax = std::max({ax, ay, az});
            if (smax > 0.) {
                mx = std::max(mx, ax / smax);
                my = std::max(my, ay / smax);
                mz = std::max(mz, az / smax);
            }
        }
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
        coarse.phases = P;
        coarse.d0.assign(cn, 0.);
        coarse.d1.assign(P == 3 ? cn : 0, 0.);
        coarse.d2.assign(cn, 0.);
        coarse.ha.assign(cn, 0.);
        coarse.hb.assign(P == 3 ? cn : 0, 0.);
        for (int s = 0; s < P; ++s) {
            coarse.xm[s].assign(cn, 0.); coarse.xp[s].assign(cn, 0.);
            coarse.ym[s].assign(cn, 0.); coarse.yp[s].assign(cn, 0.);
            coarse.zm[s].assign(cn, 0.); coarse.zp[s].assign(cn, 0.);
        }

        const int solid_slot = P == 3 ? 2 : 1;
        auto run_coarsen = [&](std::size_t I_lo, std::size_t I_hi) {
            for (std::size_t I = I_lo; I < I_hi; ++I) {
                const std::size_t i0 = I * cf[0], i1 = std::min(i0 + cf[0], fine.nx);
                for (std::size_t J = 0; J < cny; ++J) {
                    const std::size_t j0 = J * cf[1], j1 = std::min(j0 + cf[1], fine.ny);
                    const std::size_t c_base = (I * cny + J) * cnz;
                    for (std::size_t K = 0; K < cnz; ++K) {
                        const std::size_t k0 = K * cf[2], k1 = std::min(k0 + cf[2], fine.nz);
                        const std::size_t C = c_base + K;

                        double d_acc[3]{0., 0., 0.};
                        double ha_acc = 0., hb_acc = 0.;
                        double cxm[3]{0., 0., 0.}, cxp[3]{0., 0., 0.};
                        double cym[3]{0., 0., 0.}, cyp[3]{0., 0., 0.};
                        double czm[3]{0., 0., 0.}, czp[3]{0., 0., 0.};

                        for (std::size_t i = i0; i < i1; ++i) {
                            for (std::size_t j = j0; j < j1; ++j) {
                                const std::size_t f_base = (i * fine.ny + j) * fine.sy;
                                for (std::size_t k = k0; k < k1; ++k) {
                                    const std::size_t p = f_base + k;
                                    d_acc[0] += fine.d0[p];
                                    if (P == 3) d_acc[1] += fine.d1[p];
                                    d_acc[solid_slot] += fine.d2[p];
                                    ha_acc += fine.ha[p];
                                    if (P == 3) hb_acc += fine.hb[p];

                                    for (int s = 0; s < P; ++s) {
                                        if (i > i0) d_acc[s] += fine.xm[s][p];
                                        else if (I > 0) cxm[s] += fine.xm[s][p];
                                        if (i + 1 < i1) d_acc[s] += fine.xp[s][p];
                                        else if (I + 1 < cnx) cxp[s] += fine.xp[s][p];

                                        if (j > j0) d_acc[s] += fine.ym[s][p];
                                        else if (J > 0) cym[s] += fine.ym[s][p];
                                        if (j + 1 < j1) d_acc[s] += fine.yp[s][p];
                                        else if (J + 1 < cny) cyp[s] += fine.yp[s][p];

                                        if (k > k0) d_acc[s] += fine.zm[s][p];
                                        else if (K > 0) czm[s] += fine.zm[s][p];
                                        if (k + 1 < k1) d_acc[s] += fine.zp[s][p];
                                        else if (K + 1 < cnz) czp[s] += fine.zp[s][p];
                                    }
                                }
                            }
                        }

                        coarse.d0[C] = d_acc[0];
                        if (P == 3) coarse.d1[C] = d_acc[1];
                        coarse.d2[C] = d_acc[solid_slot];
                        coarse.ha[C] = ha_acc;
                        if (P == 3) coarse.hb[C] = hb_acc;
                        for (int s = 0; s < P; ++s) {
                            coarse.xm[s][C] = cxm[s]; coarse.xp[s][C] = cxp[s];
                            coarse.ym[s][C] = cym[s]; coarse.yp[s][C] = cyp[s];
                            coarse.zm[s][C] = czm[s]; coarse.zp[s][C] = czp[s];
                        }
                    }
                }
            }
        };
        if (pool.thread_count() > 1 && fine.n >= 16384) pool.parallel_for(0, cnx, 2, run_coarsen);
        else run_coarsen(0, cnx);
        return true;
    }

    static void smooth_point_rb(const Level& lv, const std::vector<double>& rhs,
                                std::vector<double>& x, int color, bool zero_x_first,
                                ThreadPool& pool) {
        const int P = lv.phases;
        const std::size_t nx = lv.nx, ny = lv.ny, nz = lv.nz, sx = lv.sx, sy = lv.sy;
        const std::size_t bsz = static_cast<std::size_t>(P * P);
        const double* bp = rhs.data();
        const double* inv = lv.inv_blk.data();
        double* xp = x.data();

        auto run_range = [&](std::size_t i_lo, std::size_t i_hi) {
            for (std::size_t i = i_lo; i < i_hi; ++i) {
                const bool has_w = i > 0, has_e = i + 1 < nx;
                for (std::size_t j = 0; j < ny; ++j) {
                    const bool has_s = j > 0, has_n = j + 1 < ny;
                    const std::size_t base = (i * ny + j) * sy;
                    const std::size_t k_start = ((i + j) & 1U) == static_cast<std::size_t>(color) ? 0U : 1U;
                    for (std::size_t k = k_start; k < nz; k += 2) {
                        const std::size_t p = base + k;
                        const std::size_t o = p * static_cast<std::size_t>(P);
                        const double* im = inv + p * bsz;
                        if (P == 3) {
                            double r0 = bp[o + 0], r1 = bp[o + 1], r2 = bp[o + 2];
                            if (!zero_x_first) {
                                if (has_w) { const std::size_t q = (p - sx) * 3; r0 -= lv.xm[0][p] * xp[q]; r1 -= lv.xm[1][p] * xp[q + 1]; r2 -= lv.xm[2][p] * xp[q + 2]; }
                                if (has_e) { const std::size_t q = (p + sx) * 3; r0 -= lv.xp[0][p] * xp[q]; r1 -= lv.xp[1][p] * xp[q + 1]; r2 -= lv.xp[2][p] * xp[q + 2]; }
                                if (has_s) { const std::size_t q = (p - sy) * 3; r0 -= lv.ym[0][p] * xp[q]; r1 -= lv.ym[1][p] * xp[q + 1]; r2 -= lv.ym[2][p] * xp[q + 2]; }
                                if (has_n) { const std::size_t q = (p + sy) * 3; r0 -= lv.yp[0][p] * xp[q]; r1 -= lv.yp[1][p] * xp[q + 1]; r2 -= lv.yp[2][p] * xp[q + 2]; }
                                if (k > 0) { const std::size_t q = (p - 1) * 3; r0 -= lv.zm[0][p] * xp[q]; r1 -= lv.zm[1][p] * xp[q + 1]; r2 -= lv.zm[2][p] * xp[q + 2]; }
                                if (k + 1 < nz) { const std::size_t q = (p + 1) * 3; r0 -= lv.zp[0][p] * xp[q]; r1 -= lv.zp[1][p] * xp[q + 1]; r2 -= lv.zp[2][p] * xp[q + 2]; }
                            }
                            xp[o + 0] = im[0] * r0 + im[1] * r1 + im[2] * r2;
                            xp[o + 1] = im[3] * r0 + im[4] * r1 + im[5] * r2;
                            xp[o + 2] = im[6] * r0 + im[7] * r1 + im[8] * r2;
                        } else {
                            double r0 = bp[o + 0], r1 = bp[o + 1];
                            if (!zero_x_first) {
                                if (has_w) { const std::size_t q = (p - sx) * 2; r0 -= lv.xm[0][p] * xp[q]; r1 -= lv.xm[1][p] * xp[q + 1]; }
                                if (has_e) { const std::size_t q = (p + sx) * 2; r0 -= lv.xp[0][p] * xp[q]; r1 -= lv.xp[1][p] * xp[q + 1]; }
                                if (has_s) { const std::size_t q = (p - sy) * 2; r0 -= lv.ym[0][p] * xp[q]; r1 -= lv.ym[1][p] * xp[q + 1]; }
                                if (has_n) { const std::size_t q = (p + sy) * 2; r0 -= lv.yp[0][p] * xp[q]; r1 -= lv.yp[1][p] * xp[q + 1]; }
                                if (k > 0) { const std::size_t q = (p - 1) * 2; r0 -= lv.zm[0][p] * xp[q]; r1 -= lv.zm[1][p] * xp[q + 1]; }
                                if (k + 1 < nz) { const std::size_t q = (p + 1) * 2; r0 -= lv.zp[0][p] * xp[q]; r1 -= lv.zp[1][p] * xp[q + 1]; }
                            }
                            xp[o + 0] = im[0] * r0 + im[1] * r1;
                            xp[o + 1] = im[2] * r0 + im[3] * r1;
                        }
                    }
                }
            }
        };
        if (pool.thread_count() > 1 && lv.n >= 32768) pool.parallel_for(0, nx, 2, run_range);
        else run_range(0, nx);
    }

    static void compute_coarse_residual(const Level& lv, const std::vector<double>& rhs,
                                        const std::vector<double>& x, std::vector<double>& res_out,
                                        ThreadPool& pool) {
        const int P = lv.phases;
        const std::size_t nx = lv.nx, ny = lv.ny, nz = lv.nz, sx = lv.sx, sy = lv.sy;
        const double* xp = x.data();
        const double* bp = rhs.data();
        double* rp = res_out.data();

        auto run = [&](std::size_t i_lo, std::size_t i_hi) {
            for (std::size_t i = i_lo; i < i_hi; ++i) {
                const bool has_w = i > 0, has_e = i + 1 < nx;
                for (std::size_t j = 0; j < ny; ++j) {
                    const bool has_s = j > 0, has_n = j + 1 < ny;
                    const std::size_t f_base = (i * ny + j) * sy;
                    for (std::size_t k = 0; k < nz; ++k) {
                        const std::size_t p = f_base + k;
                        const std::size_t o = p * static_cast<std::size_t>(P);
                        double ax[3];
                        if (P == 3) {
                            ax[0] = lv.d0[p] * xp[o + 0] - lv.ha[p] * xp[o + 2];
                            ax[1] = lv.d1[p] * xp[o + 1] - lv.hb[p] * xp[o + 2];
                            ax[2] = -lv.ha[p] * xp[o + 0] - lv.hb[p] * xp[o + 1] + lv.d2[p] * xp[o + 2];
                        } else {
                            ax[0] = lv.d0[p] * xp[o + 0] - lv.ha[p] * xp[o + 1];
                            ax[1] = -lv.ha[p] * xp[o + 0] + lv.d2[p] * xp[o + 1];
                        }
                        for (int s = 0; s < P; ++s) {
                            double v = ax[s];
                            if (has_w) v += lv.xm[s][p] * xp[(p - sx) * static_cast<std::size_t>(P) + static_cast<std::size_t>(s)];
                            if (has_e) v += lv.xp[s][p] * xp[(p + sx) * static_cast<std::size_t>(P) + static_cast<std::size_t>(s)];
                            if (has_s) v += lv.ym[s][p] * xp[(p - sy) * static_cast<std::size_t>(P) + static_cast<std::size_t>(s)];
                            if (has_n) v += lv.yp[s][p] * xp[(p + sy) * static_cast<std::size_t>(P) + static_cast<std::size_t>(s)];
                            if (k > 0) v += lv.zm[s][p] * xp[(p - 1) * static_cast<std::size_t>(P) + static_cast<std::size_t>(s)];
                            if (k + 1 < nz) v += lv.zp[s][p] * xp[(p + 1) * static_cast<std::size_t>(P) + static_cast<std::size_t>(s)];
                            rp[o + static_cast<std::size_t>(s)] = bp[o + static_cast<std::size_t>(s)] - v;
                        }
                    }
                }
            }
        };
        if (pool.thread_count() > 1 && lv.n >= 32768) pool.parallel_for(0, nx, 2, run);
        else run(0, nx);
    }

    void v_cycle(std::size_t idx, const std::vector<double>& rhs, std::vector<double>& x,
                 ThreadPool& pool) {
        auto& lv = coarse_levels_[idx];
        const int P = lv.phases;
        if (idx + 1 == coarse_levels_.size()) {
            const int cdof = static_cast<int>(lv.n) * P;
            std::copy_n(rhs.data(), cdof, coarse_rhs_.data());
            coarse_sol_.noalias() = coarse_lu_.solve(coarse_rhs_);
            std::copy_n(coarse_sol_.data(), cdof, x.data());
            return;
        }

        smooth_point_rb(lv, rhs, x, 0, true, pool);
        smooth_point_rb(lv, rhs, x, 1, false, pool);
        smooth_point_rb(lv, rhs, x, 0, false, pool);
        smooth_point_rb(lv, rhs, x, 1, false, pool);

        auto& coarse = coarse_levels_[idx + 1];
        const auto cf = lv.coarsen;
        const std::size_t nx = lv.nx, ny = lv.ny, nz = lv.nz, sx = lv.sx, sy = lv.sy;
        const double* xp = x.data();
        const double* bp = rhs.data();
        double* c_rhs = coarse.rhs.data();
        const int solid_slot = P == 3 ? 2 : 1;

        // After sweeping color 1, all color-1 cells have identically zero residual.
        auto run_restrict = [&](std::size_t I_lo, std::size_t I_hi) {
            for (std::size_t I = I_lo; I < I_hi; ++I) {
                const std::size_t i0 = I * cf[0], i1 = std::min(i0 + cf[0], nx);
                for (std::size_t J = 0; J < coarse.ny; ++J) {
                    const std::size_t j0 = J * cf[1], j1 = std::min(j0 + cf[1], ny);
                    const std::size_t c_base = (I * coarse.ny + J) * coarse.nz;
                    for (std::size_t K = 0; K < coarse.nz; ++K) {
                        const std::size_t C = c_base + K;
                        const std::size_t k0 = K * cf[2], k1 = std::min(k0 + cf[2], nz);
                        double r_acc[3]{0., 0., 0.};
                        for (std::size_t i = i0; i < i1; ++i) {
                            const bool has_w = i > 0, has_e = i + 1 < nx;
                            for (std::size_t j = j0; j < j1; ++j) {
                                const bool has_s = j > 0, has_n = j + 1 < ny;
                                const std::size_t f_base = (i * ny + j) * sy;
                                std::size_t k = k0;
                                if (((i + j + k) & 1U) != 0U) ++k;
                                for (; k < k1; k += 2) {
                                    const std::size_t p = f_base + k;
                                    const std::size_t o = p * static_cast<std::size_t>(P);
                                    double ax[3];
                                    if (P == 3) {
                                        ax[0] = lv.d0[p] * xp[o + 0] - lv.ha[p] * xp[o + 2];
                                        ax[1] = lv.d1[p] * xp[o + 1] - lv.hb[p] * xp[o + 2];
                                        ax[2] = -lv.ha[p] * xp[o + 0] - lv.hb[p] * xp[o + 1] + lv.d2[p] * xp[o + 2];
                                    } else {
                                        ax[0] = lv.d0[p] * xp[o + 0] - lv.ha[p] * xp[o + 1];
                                        ax[1] = -lv.ha[p] * xp[o + 0] + lv.d2[p] * xp[o + 1];
                                    }
                                    for (int s = 0; s < P; ++s) {
                                        double v = ax[s];
                                        if (has_w) v += lv.xm[s][p] * xp[(p - sx) * static_cast<std::size_t>(P) + static_cast<std::size_t>(s)];
                                        if (has_e) v += lv.xp[s][p] * xp[(p + sx) * static_cast<std::size_t>(P) + static_cast<std::size_t>(s)];
                                        if (has_s) v += lv.ym[s][p] * xp[(p - sy) * static_cast<std::size_t>(P) + static_cast<std::size_t>(s)];
                                        if (has_n) v += lv.yp[s][p] * xp[(p + sy) * static_cast<std::size_t>(P) + static_cast<std::size_t>(s)];
                                        if (k > 0) v += lv.zm[s][p] * xp[(p - 1) * static_cast<std::size_t>(P) + static_cast<std::size_t>(s)];
                                        if (k + 1 < nz) v += lv.zp[s][p] * xp[(p + 1) * static_cast<std::size_t>(P) + static_cast<std::size_t>(s)];
                                        r_acc[s] += bp[o + static_cast<std::size_t>(s)] - v;
                                    }
                                }
                            }
                        }
                        const std::size_t co = C * static_cast<std::size_t>(P);
                        c_rhs[co + 0] = r_acc[0];
                        if (P == 3) c_rhs[co + 1] = r_acc[1];
                        c_rhs[co + static_cast<std::size_t>(solid_slot)] = r_acc[solid_slot];
                    }
                }
            }
        };
        if (pool.thread_count() > 1 && lv.n >= 32768) pool.parallel_for(0, coarse.nx, 2, run_restrict);
        else run_restrict(0, coarse.nx);

        v_cycle(idx + 1, coarse.rhs, coarse.x, pool);
        // W-cycle on coarse levels eliminates the 2^L piecewise-constant elliptic
        // degradation on deep 1M-cell hierarchies while touching only <= 1/8th the mesh.
        if (idx + 2 < coarse_levels_.size()) {
            compute_coarse_residual(coarse, coarse.rhs, coarse.x, coarse.rhs2, pool);
            v_cycle(idx + 1, coarse.rhs2, coarse.x2, pool);
            const std::size_t cn_dof = coarse.x.size();
            auto add_corr = [&](std::size_t lo, std::size_t hi) {
                double* cx = coarse.x.data();
                const double* dx = coarse.x2.data();
                for (std::size_t q = lo; q < hi; ++q) cx[q] += dx[q];
            };
            if (pool.thread_count() > 1 && cn_dof >= 65536) pool.parallel_for(0, cn_dof, 16384, add_corr);
            else add_corr(0, cn_dof);
        }

        const double* ec = coarse.x.data();
        double* x_out = x.data();
        auto run_prolong = [&](std::size_t I_lo, std::size_t I_hi) {
            for (std::size_t I = I_lo; I < I_hi; ++I) {
                const std::size_t i0 = I * cf[0], i1 = std::min(i0 + cf[0], nx);
                for (std::size_t J = 0; J < coarse.ny; ++J) {
                    const std::size_t j0 = J * cf[1], j1 = std::min(j0 + cf[1], ny);
                    const std::size_t c_base = (I * coarse.ny + J) * coarse.nz;
                    for (std::size_t K = 0; K < coarse.nz; ++K) {
                        const std::size_t co = (c_base + K) * static_cast<std::size_t>(P);
                        const double e0 = ec[co + 0];
                        const double e1 = ec[co + 1];
                        const double e2 = (P == 3) ? ec[co + 2] : 0.;
                        const std::size_t k0 = K * cf[2], k1 = std::min(k0 + cf[2], nz);
                        for (std::size_t i = i0; i < i1; ++i) {
                            for (std::size_t j = j0; j < j1; ++j) {
                                const std::size_t f_base = (i * ny + j) * sy;
                                for (std::size_t k = k0; k < k1; ++k) {
                                    const std::size_t o = (f_base + k) * static_cast<std::size_t>(P);
                                    x_out[o + 0] += e0;
                                    x_out[o + 1] += e1;
                                    if (P == 3) x_out[o + 2] += e2;
                                }
                            }
                        }
                    }
                }
            }
        };
        if (pool.thread_count() > 1 && lv.n >= 32768) pool.parallel_for(0, coarse.nx, 2, run_prolong);
        else run_prolong(0, coarse.nx);

        smooth_point_rb(lv, rhs, x, 1, false, pool);
        smooth_point_rb(lv, rhs, x, 0, false, pool);
        smooth_point_rb(lv, rhs, x, 1, false, pool);
        smooth_point_rb(lv, rhs, x, 0, false, pool);
    }

    bool solve_b_ = true;
    bool need_post_smooth_ = false;
    int phases_ = 3;
    int dof_ = 0;
    std::size_t coarse_nx_ = 0, coarse_ny_ = 0, coarse_nz_ = 0;
    std::array<std::size_t, 3> lv0_coarsen_{1, 1, 1};
    double coarse_ref_max_diag_ = 0.;
    std::vector<float> coarse_ref_d0_;
    std::vector<Level> coarse_levels_;
    std::vector<SubdomainIlu0> subdomains_;
    Eigen::PartialPivLU<Eigen::MatrixXd> coarse_lu_;
    Eigen::VectorXd coarse_rhs_, coarse_sol_;
    std::vector<double> res_buf_, rhs_buf_;
    std::vector<float> sou_vals_f32_;
    bool sou_vals_f32_ready_ = false;
    bool coarse_ready_ = false;
    bool subdomains_ready_ = false;
    std::size_t total_nnz_ = 0;
};

}  // namespace tpmshx::model_h_coupled
