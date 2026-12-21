#pragma once

#include "tpmshx/anderson_state.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace tpmshx {

enum class ModelHIlutState : std::uint8_t { unfactorized = 0, valid = 1, needs_rebuild = 2 };

struct ModelHLinearStepRecord {
    std::size_t newton_step = 0;
    std::size_t krylov_steps = 0;
    bool rebuilt = false;
    std::uint8_t rebuild_reason = 0;  // 0=none, 1=initial, 2=slow_prev, 3=mid_budget, 4=stagnation
    double row_scale_min = 0., row_scale_max = 0.;
    double true_residual = 0.;
    double alpha = 1.;
    std::size_t factor_nnz = 0;
};

struct ModelHCoupledCallRecord {
    std::size_t total_krylov_steps = 0;
    std::size_t max_step_krylov_steps = 0;
    std::size_t factorizations = 0;
    double max_step_true_residual = 0.;
    bool boundary_complete = true;
    std::vector<ModelHLinearStepRecord> linear_steps;
};

struct ModelHIterationOverrides {
    // Zero retains the route default, including its refined-grid budget.
    std::size_t max_iterations=0;
    double temperature_tolerance=0.,q_relative_tolerance=0.;
    bool active() const { return max_iterations || temperature_tolerance || q_relative_tolerance; }
};

struct ModelHIterationSettings {
    std::size_t max_iterations;
    double temperature_tolerance,q_relative_tolerance;
    std::size_t total_iteration_budget;
};

struct ModelHControl2D {
    std::size_t max_iterations = 100;
    double q_relative_tolerance = 1e-3;
    bool warm_start = false;
    bool (*cancel)(void*) = nullptr;
    void (*progress)(void*, std::size_t, std::size_t) = nullptr;
    void* context = nullptr;
    bool second_order_a = true, second_order_b = true;
    // FullCC uses the existing h(T) model with its own strict final-state
    // energy gate. The original model-h certificate/stopping defaults remain.
    bool strict_energy_balance = false;
    double temperature_tolerance = .01;
    double step_limit = 1.;
    std::size_t cpu_threads = 1;
    double energy_ratio_tolerance = 1e-7;
};

struct ModelHControl3D {
    std::size_t max_iterations = 100;
    double q_relative_tolerance = 1e-4;
    bool warm_start = false;
    bool (*cancel)(void*) = nullptr;
    void (*progress)(void*, std::size_t, std::size_t) = nullptr;
    void* context = nullptr;
    bool second_order_a = true, second_order_b = true;
    bool strict_energy_balance = false;
    double temperature_tolerance = .01;
    double step_limit = 1.;
    std::size_t cpu_threads = 1;
    double energy_ratio_tolerance = 1e-7;
};

enum class ModelHPhase { active, completed, cancelled, failed };

struct ModelHIterationState {
    std::array<std::vector<double>,3> temperature;
    std::vector<double> previous;
    double previous_q=0.;
    bool have_q=false;
    ModelHIlutState ilut_state = ModelHIlutState::unfactorized;
    std::array<std::vector<double>,3> ilut_anchor_temperature;
    std::size_t total_krylov_steps = 0;
    std::size_t max_step_krylov_steps = 0;
    std::size_t factorizations = 0;
    double max_step_true_residual = 0.;
};

}  // namespace tpmshx
