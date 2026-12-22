#pragma once

#include "thermal/coupled_thermal_linear.hpp"
#include "tpmshx/conservative_energy.hpp"
#include "tpmshx/model_h_iteration.hpp"

#include <array>
#include <cstddef>
#include <vector>

namespace tpmshx::model_h_coupled {

struct FaceDerivative {
    double temperature = 0.;
    int count = 0;
    std::array<std::size_t, 3> cells{};
    std::array<double, 3> weights{};
    bool known_inflow = false;
    bool unknown_inflow = false;
};

FaceDerivative reconstruct_face_derivative(
    const detail::EnergyMesh& mesh,
    const CoupledSideView& side,
    ArrayView<const double> t,
    std::size_t axis,
    const std::array<std::size_t, 3>& fc,
    double mass);

class CoupledModelHSystem {
public:
    CoupledModelHSystem(
        const GridView& g,
        const CoupledSideView& side_a,
        const CoupledSideView& side_b,
        ArrayView<const double> ks,
        ArrayView<const double> source_s,
        ArrayView<const double> prescribed_b,
        const GmresPolicy& policy = {},
        std::size_t cpu_threads = 1);

    int dof() const { return dof_; }
    std::size_t cells() const { return n_; }
    bool solve_b() const { return solve_b_; }
    ThreadPool& pool() { return pool_; }
    ModelHIlutState ilut_state() const { return ilut_state_; }
    const std::array<std::vector<double>, 3>& ilut_anchor() const { return ilut_anchor_; }
    double row_scale_min() const { return row_scale_min_; }
    double row_scale_max() const { return row_scale_max_; }
    Eigen::Index factor_nnz() const;
    const SparseMatrix& active_jacobian() const { return active_sou_; }
    int dof_index(std::size_t cell, int phase) const;

    void set_ilut_state_needs_rebuild(bool keep_coarse = false);
    void check_isolated_component_compatibility();
    PhysicalHeatLedger evaluate_ledger(TemperatureStateView t);
    Eigen::VectorXd pack_residual(const PhysicalHeatLedger& ledger);
    void assemble_exact_jacobian(TemperatureStateView t);
    void check_exact_rows(const Eigen::VectorXd& r);
    void factorize_at(const std::array<ArrayView<const double>, 3>& anchor_views, bool save_anchor);
    void restore_ilut_state(ModelHIlutState state, const std::array<std::vector<double>, 3>& anchor,
                            std::size_t expected_factor_nnz = 0);
    bool materialize_restored_anchor();

    GmresStepOutcome solve_newton_direction(
        TemperatureStateView t,
        const Eigen::VectorXd& r,
        std::size_t& logical_factorizations,
        const GmresCancelCheck& is_cancelled,
        bool exact_already_assembled = false,
        const GmresDiagnosticContext& diag = {},
        double step_linear_tol = -1.);

private:
    static std::size_t face_index(const GridView& g, std::size_t axis, const std::array<std::size_t, 3>& c);
    static void add_entry(SparseMatrix& mat, int row, int col, double value);
    void check_32bit_capacity(std::size_t estimated_nnz) const;
    void ensure_base_matrix();
    void build_base_matrix();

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
    GmresWorkspace gmres_ws_;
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
};

}  // namespace tpmshx::model_h_coupled
