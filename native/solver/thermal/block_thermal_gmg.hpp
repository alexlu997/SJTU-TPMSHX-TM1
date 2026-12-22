#pragma once

#include "thermal/energy_fv_rows.hpp"
#include "thermal/model_h_common.hpp"
#include "tpmshx/fluid_properties.hpp"
#include "tpmshx/thread_pool.hpp"

#include <Eigen/Dense>
#include <Eigen/SparseCore>

#include <array>
#include <cstddef>
#include <vector>

namespace tpmshx::model_h_coupled {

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

// 2-level hybrid parallel preconditioner for 3D coupled thermal GMRES:
// - Fine level: parallel flux-aware Restricted Additive Schwarz (RAS) ILU(0)
//   with per-subdomain independent 4-tier cascade (exact SOU, per-row adaptive
//   SOU, blended SOU/FOU, pure FOU).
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

    // Build preconditioner from explicit per-cell cp arrays (when non-empty) or
    // polynomial cp(T) from side_a/side_b at anchor_views (when cp arrays are empty).
    bool build_with_cp_arrays(const GridView& g, const detail::EnergyMesh& mesh,
                              const CoupledSideView& side_a, const CoupledSideView& side_b,
                              ArrayView<const double> ks, bool solve_b,
                              const std::array<ArrayView<const double>, 3>& anchor_views,
                              const SparseMatrix& active_sou,
                              ArrayView<const double> cp_a, ArrayView<const double> cp_b,
                              ThreadPool& pool, double& row_scale_min, double& row_scale_max);

    bool build(const GridView& g, const detail::EnergyMesh& mesh,
               const CoupledSideView& side_a, const CoupledSideView& side_b,
               ArrayView<const double> ks, bool solve_b,
               const std::array<ArrayView<const double>, 3>& anchor_views,
               const SparseMatrix& active_sou,
               ThreadPool& pool, double& row_scale_min, double& row_scale_max);

    // Pack float32 copy of active_sou values once per Newton step to cut DRAM
    // traffic inside preconditioner residual evaluations by ~35%.
    void prepare_sou_f32(const SparseMatrix& active_sou, ThreadPool& pool);

    // Apply 2-level multiplicative RAS-ILU(0) + Coarse Block-GMG preconditioner.
    void apply(const double* rhs_in, const SparseMatrix& active_sou,
               Eigen::VectorXd& out, ThreadPool& pool);

    bool valid() const noexcept {
        return coarse_ready_ && subdomains_ready_ && !coarse_levels_.empty() && !subdomains_.empty();
    }
    std::size_t factor_nnz() const noexcept { return valid() ? total_nnz_ : 0; }

    // Keep coarse Galerkin levels + dense LU alive across Newton rebuilds on the same mesh.
    void invalidate_subdomains();
    void clear();

private:
    static std::size_t face_idx(const GridView& g, std::size_t axis,
                                std::size_t i, std::size_t j, std::size_t k) noexcept;
    static bool invert_3x3(const double m[9], double inv[9]) noexcept;
    static bool invert_2x2(const double m[4], double inv[4]) noexcept;
    static bool finish_ilu0_and_probe(SubdomainIlu0& sd, std::vector<double>& lu_d,
                                      double pivot_rel_floor, double max_probe,
                                      bool stabilize_pivots = false);
    static double fou_entry(const Level& lv0, std::size_t p, int s, int gcell, int gs) noexcept;
    static double row_adaptive_beta(int gr, int s, int solid_slot, double beta_base,
                                    const int* outer, const int* inner, const double* vals) noexcept;
    static bool factorize_subdomain_sou(const SparseMatrix& a, const Level& lv0,
                                        SubdomainIlu0& sd, double beta_base, bool adaptive);
    static bool factorize_subdomain_fou(const Level& lv0, SubdomainIlu0& sd);
    static void solve_ras_from_ptr(const SubdomainIlu0& sd, const double* rhs_in,
                                   double* dst, std::vector<float>& loc, bool accumulate);
    static void prepare_coarse_level(Level& lv, ThreadPool& pool);
    static bool assemble_fine_fou(const GridView& g, const detail::EnergyMesh& mesh,
                                  const CoupledSideView& side_a, const CoupledSideView& side_b,
                                  ArrayView<const double> ks, bool solve_b,
                                  const std::array<ArrayView<const double>, 3>& anchor_views,
                                  ArrayView<const double> cp_a, ArrayView<const double> cp_b,
                                  ThreadPool& pool, Level& lv,
                                  double& row_scale_min, double& row_scale_max,
                                  std::array<double, 3>& flux_a,
                                  std::array<double, 3>& flux_b,
                                  double& max_diag_out);
    static bool coarsen_level(Level& fine, Level& coarse, ThreadPool& pool);
    static void smooth_point_rb(const Level& lv, const std::vector<double>& rhs,
                                std::vector<double>& x, int color, bool zero_x_first,
                                ThreadPool& pool);
    static void compute_coarse_residual(const Level& lv, const std::vector<double>& rhs,
                                        const std::vector<double>& x, std::vector<double>& res_out,
                                        ThreadPool& pool);
    void v_cycle(std::size_t idx, const std::vector<double>& rhs, std::vector<double>& x,
                 ThreadPool& pool);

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
