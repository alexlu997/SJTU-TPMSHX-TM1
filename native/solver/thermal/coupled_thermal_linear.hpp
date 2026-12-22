#pragma once

#include "thermal/block_thermal_gmg.hpp"
#include "thermal/coupled_gmres.hpp"

#include <Eigen/IterativeLinearSolvers>

#include <array>
#include <cstddef>

namespace tpmshx::model_h_coupled {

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

// Shared 3D/2D coupled linear solver kernel (parallel CSR SpMV + 3D BlockThermalGmg
// + 2D NaturalIlut + persistent GmresWorkspace). Used by real-gas true_h so all 3D
// thermal solvers execute on the exact same linear/multigrid engine.
class CoupledThermalLinearSolver {
public:
    bool valid() const noexcept { return precond_valid_; }
    double row_scale_min() const noexcept { return row_scale_min_; }
    double row_scale_max() const noexcept { return row_scale_max_; }

    void invalidate(bool keep_coarse);
    void clear();

    bool build_preconditioner(const GridView& grid, const detail::EnergyMesh& mesh,
                              const CoupledSideView& sv_a, const CoupledSideView& sv_b,
                              ArrayView<const double> k_ss, bool solve_b,
                              const std::array<ArrayView<const double>, 3>& cur_views,
                              const SparseMatrix& jacobian,
                              ArrayView<const double> cp_a, ArrayView<const double> cp_b,
                              ThreadPool& pool);

    GmresStepOutcome solve(const SparseMatrix& jacobian, const Eigen::VectorXd& rhs,
                           const GmresPolicy& policy, bool factor_reused,
                           const GmresRebuildPrecond& rebuild_fn,
                           const GmresCancelCheck& is_cancelled,
                           const GmresDiagnosticContext& diag, ThreadPool& pool);

private:
    BlockThermalGmg block_gmg_;
    NaturalIlut ilut_;
    Eigen::VectorXd row_scale_;
    Eigen::VectorXd scaled_buf_;
    GmresWorkspace gmres_ws_;
    double row_scale_min_ = 1.;
    double row_scale_max_ = 1.;
    bool use_block_gmg_ = false;
    bool precond_valid_ = false;
};

}  // namespace tpmshx::model_h_coupled
