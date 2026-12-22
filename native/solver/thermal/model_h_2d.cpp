#include "tpmshx/model_h_2d.hpp"
#include "thermal/model_h_common.hpp"
#include "thermal/model_h_system.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tpmshx {
namespace {
using namespace model_h_common;
using namespace model_h_coupled;
using Vector = std::vector<double>;
using Faces = std::array<Vector, 2>;

struct Mesh2D {
    const GridView& g;
    std::size_t n;
    Vector zero_z;
    explicit Mesh2D(const GridView& grid)
        : g(grid), n(grid.nx * grid.ny), zero_z(2 * grid.nx * grid.ny, 0.) {}
    std::size_t cell(std::size_t i, std::size_t j) const { return i * g.ny + j; }
    std::size_t face(std::size_t axis, std::size_t i, std::size_t j) const {
        return i * (axis == 0 ? g.ny : g.ny + 1) + j;
    }
    double volume(std::size_t i, std::size_t j) const { return g.dx[i] * g.dy[j]; }
    double divergence(const Faces& f, std::size_t i, std::size_t j) const {
        return f[0][face(0, i + 1, j)] - f[0][face(0, i, j)]
             + f[1][face(1, i, j + 1)] - f[1][face(1, i, j)];
    }
};

std::array<Vector, 4> boundaries(const Mesh2D& mesh, ArrayView<const double> x, ArrayView<const double> y) {
    std::array<Vector, 4> out{Vector(mesh.g.ny), Vector(mesh.g.ny), Vector(mesh.g.nx), Vector(mesh.g.nx)};
    for (std::size_t j = 0; j < mesh.g.ny; ++j) {
        out[0][j] = -x[j];
        out[1][j] = x[mesh.g.nx * mesh.g.ny + j];
    }
    for (std::size_t i = 0; i < mesh.g.nx; ++i) {
        out[2][i] = -y[i * (mesh.g.ny + 1)];
        out[3][i] = y[i * (mesh.g.ny + 1) + mesh.g.ny];
    }
    return out;
}

// Build the public 2D Model-H audit from the exact m*h(T_f) ledger and compute
// the Newton linearization defect against the start-of-last-accepted-step state.
ModelHAudit2D build_audit_2d(
    const Mesh2D& mesh,
    const CoupledSideView& side_a,
    const CoupledSideView& side_b,
    TemperatureStateView t,
    const Vector& last_a,
    const Vector& last_b,
    const PhysicalHeatLedger& ledger) {
    ModelHAudit2D result{};
    const detail::EnergyMesh energy_mesh(mesh.g);
    result.finite = true;
    result.boundary_complete = ledger.boundary_complete;
    result.solid_residual = ledger.residual[2];
    const CoupledSideView* sides[]{&side_a, &side_b};
    const ArrayView<const double> temperature[]{view(t.a), view(t.b)};
    const ArrayView<const double> snapshot[]{view(last_a), view(last_b)};
    for (std::size_t index = 0; index < 2; ++index) {
        const auto& side = *sides[index];
        const auto& coeff = *side.cp;
        auto& out = result.sides[index];
        const auto temp = temperature[index];
        const auto prev = snapshot[index];
        out.cp_coefficients = coeff;
        out.h_faces = {Vector((mesh.g.nx + 1) * mesh.g.ny, 0.), Vector(mesh.g.nx * (mesh.g.ny + 1), 0.)};
        Faces linear{Vector((mesh.g.nx + 1) * mesh.g.ny, 0.), Vector(mesh.g.nx * (mesh.g.ny + 1), 0.)};
        for (std::size_t axis = 0; axis < 2; ++axis) {
            const std::size_t ni = mesh.g.nx + (axis == 0);
            const std::size_t nj = mesh.g.ny + (axis == 1);
            for (std::size_t i = 0; i < ni; ++i) {
                for (std::size_t j = 0; j < nj; ++j) {
                    const auto fp = mesh.face(axis, i, j);
                    const double mass = side.mass[axis][fp];
                    if (mass == 0.) continue;
                    const std::array<std::size_t, 3> fc{i, j, 0};
                    const auto fd_cur = reconstruct_face_derivative(energy_mesh, side, temp, axis, fc, mass);
                    out.h_faces[axis][fp] = mass * model_enthalpy(fd_cur.temperature, coeff);
                    const auto fd_prev = reconstruct_face_derivative(energy_mesh, side, prev, axis, fc, mass);
                    double dt_lin = 0.;
                    for (int q = 0; q < fd_prev.count; ++q) {
                        dt_lin += fd_prev.weights[q] * (temp[fd_prev.cells[q]] - prev[fd_prev.cells[q]]);
                    }
                    linear[axis][fp] = mass * (model_enthalpy(fd_prev.temperature, coeff)
                        + model_heat_capacity(fd_prev.temperature, coeff) * dt_lin);
                }
            }
        }
        out.residual = ledger.residual[index];
        out.linearization_defect.resize(mesh.n);
        for (std::size_t i = 0; i < mesh.g.nx; ++i) {
            for (std::size_t j = 0; j < mesh.g.ny; ++j) {
                const auto p = mesh.cell(i, j);
                const double exchange = side.hv[p] * (t.solid[p] - temp[p]) * mesh.volume(i, j);
                const double div = mesh.divergence(out.h_faces, i, j);
                out.linearization_defect[p] = mesh.divergence(linear, i, j) - div;
                out.exchange += exchange;
                const double mass = side.mass[0][mesh.face(0, i + 1, j)] - side.mass[0][mesh.face(0, i, j)]
                                  + side.mass[1][mesh.face(1, i, j + 1)] - side.mass[1][mesh.face(1, i, j)];
                out.mass_net += mass;
                out.mass_local_max = std::max(out.mass_local_max, std::abs(mass));
            }
        }
        const auto dir = static_cast<std::size_t>(side.boundary.direction);
        const auto npatch = dir < 2 ? mesh.g.ny : mesh.g.nx;
        out.inlet_conduction_faces.resize(npatch);
        for (std::size_t patch = 0; patch < npatch; ++patch) {
            const double value = -ledger.diffusive_out[index][dir][patch];
            out.inlet_conduction_faces[patch] = value;
            out.inlet_conduction += value;
        }
        out.boundary_mass_out = boundaries(mesh, side.mass[0], side.mass[1]);
        for (std::size_t f = 0; f < 4; ++f) out.boundary_h_out[f] = ledger.advective_out[index][f];
        for (std::size_t f = 0; f < 4; ++f) {
            for (std::size_t p = 0; p < out.boundary_mass_out[f].size(); ++p) {
                const double mass = out.boundary_mass_out[f][p];
                if (mass < 0. && (f != dir || side.opening(p) <= 0.)) ++out.unknown_inflow_faces;
                out.mass_in += std::max(-mass, 0.0);
                out.mass_out += std::max(mass, 0.0);
                out.q_advective -= out.boundary_h_out[f][p];
            }
        }
        for (std::size_t p = 0; p < mesh.n; ++p) {
            const double r = out.residual[p], defect = out.linearization_defect[p], lin = r - defect;
            out.residual_sum += r;
            out.residual_max = std::max(out.residual_max, std::abs(r));
            out.defect_sum += defect;
            out.defect_max = std::max(out.defect_max, std::abs(defect));
            out.linearized_sum += lin;
            out.linearized_max = std::max(out.linearized_max, std::abs(lin));
            result.finite = result.finite && std::isfinite(r) && std::isfinite(defect);
        }
        out.normalization = std::max(std::abs(out.exchange), 1.0);
        out.cell_ratio = out.residual_max * static_cast<double>(mesh.n) / out.normalization;
        result.net_boundary_in += out.q_advective + out.inlet_conduction;
        result.residual_sum += out.residual_sum;
        result.boundary_complete = result.boundary_complete && out.unknown_inflow_faces == 0;
    }
    for (double r : result.solid_residual) {
        result.solid_sum += r;
        result.solid_max = std::max(result.solid_max, std::abs(r));
        result.finite = result.finite && std::isfinite(r);
    }
    result.finite = result.finite && std::isfinite(result.net_boundary_in);
    result.denominator = std::max({std::abs(result.sides[0].exchange), std::abs(result.sides[1].exchange), 1.0});
    result.solid_cell_ratio = result.solid_max * static_cast<double>(mesh.n) / result.denominator;
    result.residual_sum += result.solid_sum;
    result.telescoping_error = result.residual_sum - result.net_boundary_in;
    result.energy_imbalance = std::abs(result.net_boundary_in) / result.denominator;
    result.solid_imbalance = std::abs(result.solid_sum) / result.denominator;
    const bool valid = result.finite && result.boundary_complete;
    result.energy_ok = valid && result.energy_imbalance <= .005;
    result.solid_ok = valid && result.solid_imbalance <= .01;
    result.equations_ok = valid && result.solid_cell_ratio <= .01
        && result.sides[0].cell_ratio <= .01 && result.sides[1].cell_ratio <= .01;
    result.passed = result.energy_ok && result.solid_ok && result.equations_ok;
    return result;
}

void validate(const GridView& g, const ModelHFluid2D& a, const ModelHFluid2D& b,
              ArrayView<const double> ks, TemperatureStateView t, const ModelHControl2D& c,
              ArrayView<const double> prescribed_b) {
    const auto n = product(g.nx, g.ny);
    if (g.nz != 1 || g.nx == std::numeric_limits<std::size_t>::max()
        || g.ny == std::numeric_limits<std::size_t>::max())
        throw std::invalid_argument("model-h 2D requires a unit-depth grid");
    product(g.nx + 1, g.ny);
    product(g.nx, g.ny + 1);
    if (n > static_cast<std::size_t>(std::numeric_limits<int>::max()) / 3)
        throw std::invalid_argument("model-h state is too large");
    coefficient(g.dx, g.nx, true);
    coefficient(g.dy, g.ny, true);
    coefficient(g.dz, 1, true);
    if (g.dz[0] != 1) throw std::invalid_argument("model-h 2D requires dz=1");
    coefficient(ks, n);
    if (!c.cpu_threads || !std::isfinite(c.q_relative_tolerance) || c.q_relative_tolerance < 0.
        || !std::isfinite(c.temperature_tolerance) || c.temperature_tolerance <= 0.
        || !std::isfinite(c.step_limit) || c.step_limit <= 0. || c.step_limit > 1.)
        throw std::invalid_argument("invalid model-h control");
    const ArrayView<double> states[]{t.a, t.b, t.solid};
    for (auto state : states) check(state, n, c.warm_start);
    if (prescribed_b.size) {
        if (!c.strict_energy_balance)
            throw std::invalid_argument("prescribed model-h B requires strict energy mode");
        check(prescribed_b, n);
        for (auto state : states) disjoint(view(state), prescribed_b);
    }
    for (std::size_t i = 0; i < 3; ++i) {
        for (std::size_t j = i + 1; j < 3; ++j) disjoint(view(states[i]), view(states[j]));
        for (auto input : {g.dx, g.dy, g.dz, ks}) disjoint(view(states[i]), input);
    }
    for (const auto* f : {&a, &b}) {
        const bool solved = (f == &a) || !prescribed_b.size;
        if (solved) model_h_coefficients(f->fluid);
        coefficient(f->conductivity, n);
        coefficient(f->hv, n);
        check(f->mass_x, (g.nx + 1) * g.ny, solved);
        check(f->mass_y, g.nx * (g.ny + 1), solved);
        const auto& bc = f->boundary;
        if (bc.direction < 0 || bc.direction > 3 || !std::isfinite(bc.inlet_temperature)
            || (solved && bc.inlet_temperature <= 0.) || bc.capacity_flux.size)
            throw std::invalid_argument("invalid model-h boundary");
        const auto count = bc.direction < 2 ? g.ny : g.nx;
        if (bc.profile.size) {
            if (solved) coefficient(bc.profile, count, true);
            else check(bc.profile, count);
        }
        if (bc.opening.size) {
            coefficient(bc.opening, count);
            for (std::size_t p = 0; p < count; ++p)
                if (bc.opening[p] > 1.) throw std::invalid_argument("invalid model-h opening fraction");
        }
        for (auto state : states)
            for (auto input : {f->conductivity, f->hv, f->mass_x, f->mass_y, bc.profile, bc.opening})
                disjoint(view(state), input);
    }
}

CoupledSideView make_side_view(const ModelHFluid2D& f, const Mesh2D& mesh,
                               bool second_order, bool solved, bool strict) {
    CoupledSideView side;
    side.fluid = f.fluid;
    side.cp = solved ? &model_h_coefficients(f.fluid) : nullptr;
    side.conductivity = f.conductivity;
    side.hv = f.hv;
    side.source = {};
    side.mass = {f.mass_x, f.mass_y, view(mesh.zero_z)};
    side.boundary = f.boundary;
    side.second_order = second_order;
    side.strict_boundary = strict;
    side.solved = solved;
    return side;
}
}  // namespace

struct ModelHRun2D::Impl {
    GridView g;
    ModelHFluid2D a, b;
    ArrayView<const double> ks;
    TemperatureStateView t;
    ModelHControl2D c;
    ArrayView<const double> prescribed_b;
    PhysicalHeatLedger* physical_audit;
    bool solve_b, have_q = false, taken = false, boundary = true;
    ModelHPhase phase = ModelHPhase::active;
    ModelHResult2D result{};
    std::optional<Mesh2D> mesh_;
    CoupledSideView side_a_{}, side_b_{};
    std::unique_ptr<CoupledModelHSystem> system_;
    Eigen::VectorXd previous;
    double previous_q = 0.;

    bool cancelled() const { return c.cancel && c.cancel(c.context); }

    Impl(const GridView& input_grid, const ModelHFluid2D& input_a, const ModelHFluid2D& input_b,
         ArrayView<const double> input_ks, TemperatureStateView fields,
         const ModelHControl2D& input_control, ArrayView<const double> input_prescribed,
         PhysicalHeatLedger* output)
        : g(input_grid), a(input_a), b(input_b), ks(input_ks), t(fields), c(input_control),
          prescribed_b(input_prescribed), physical_audit(output), solve_b(prescribed_b.size == 0) {
        validate(g, a, b, ks, t, c, prescribed_b);
        result.stop = TemperatureStop::budget_exhausted;
        result.q_b = std::numeric_limits<double>::quiet_NaN();
        if (cancelled()) {
            result.stop = TemperatureStop::cancelled;
            phase = ModelHPhase::cancelled;
            return;
        }
        if (!c.warm_start) {
            std::fill_n(t.a.data, t.a.size, a.boundary.inlet_temperature);
            if (solve_b) std::fill_n(t.b.data, t.b.size, b.boundary.inlet_temperature);
            std::fill_n(t.solid.data, t.solid.size, .5 * (a.boundary.inlet_temperature + b.boundary.inlet_temperature));
        }
        if (!solve_b) std::copy_n(prescribed_b.data, prescribed_b.size, t.b.data);
        result.last_a.assign(t.a.data, t.a.data + t.a.size);
        result.last_b.assign(t.b.data, t.b.data + t.b.size);
        prepare();
        previous = pack(t, solve_b);
    }

    Impl(const GridView& input_grid, const ModelHFluid2D& input_a, const ModelHFluid2D& input_b,
         ArrayView<const double> input_ks, TemperatureStateView fields,
         const ModelHControl2D& input_control, ArrayView<const double> input_prescribed,
         PhysicalHeatLedger* output, const ModelHRunState2D& saved)
        : g(input_grid), a(input_a), b(input_b), ks(input_ks), t(fields), c(input_control),
          prescribed_b(input_prescribed), physical_audit(output), solve_b(prescribed_b.size == 0) {
        validate(g, a, b, ks, t, c, prescribed_b);
        validate_coupled_iteration_state(
            saved.iteration, saved.result, c, t.a.size, prescribed_b, coupled_gmres_limits_2d);
        check(view(saved.result.last_a), t.a.size);
        check(view(saved.result.last_b), t.b.size);
        if (!solve_b && !std::equal(saved.result.last_b.begin(), saved.result.last_b.end(), prescribed_b.data))
            throw std::invalid_argument("saved model-h prescribed last_b differs");
        if (saved.result.iterations == 0
            && (saved.result.last_a != saved.iteration.temperature[0]
                || saved.result.last_b != saved.iteration.temperature[1]))
            throw std::invalid_argument("saved model-h initial last temperature differs");
        // Verify saved previous temperature and previous_q agree with saved temperature before mutating t.
        const std::size_t n = t.a.size;
        const auto check_prev_slice = [&](std::size_t side, std::size_t slot) {
            const auto& field = saved.iteration.temperature[side];
            if (!std::equal(field.begin(), field.end(),
                            saved.iteration.previous.begin() + static_cast<std::ptrdiff_t>(slot * n)))
                throw std::invalid_argument("saved model-h previous state disagrees with saved temperature");
        };
        check_prev_slice(0, 0);
        if (solve_b) {
            check_prev_slice(1, 1);
            check_prev_slice(2, 2);
        } else {
            check_prev_slice(2, 1);
        }
        prepare();
        if (saved.iteration.have_q) {
            const auto& mesh = *mesh_;
            double expected_q = 0.;
            for (std::size_t i = 0; i < g.nx; ++i) {
                for (std::size_t j = 0; j < g.ny; ++j) {
                    const auto p = mesh.cell(i, j);
                    expected_q += b.hv[p] * (saved.iteration.temperature[2][p] - saved.iteration.temperature[1][p])
                        * mesh.volume(i, j);
                }
            }
            const double q_tol = 1e-12 * std::max(std::abs(expected_q), 1.0);
            if (!std::isfinite(expected_q)
                || std::abs(saved.iteration.previous_q - expected_q) > q_tol
                || std::abs(saved.result.q_b - expected_q) > q_tol)
                throw std::invalid_argument("saved model-h previous_q disagrees with saved temperature");
        }
        result = saved.result;
        previous_q = saved.iteration.previous_q;
        have_q = saved.iteration.have_q;
        previous = Eigen::Map<const Eigen::VectorXd>(
            saved.iteration.previous.data(), static_cast<Eigen::Index>(saved.iteration.previous.size()));
        restore_iteration(t, saved.iteration);
        const std::size_t expected_nnz = (saved.iteration.ilut_state == ModelHIlutState::valid
            && !saved.result.linear_steps.empty()) ? saved.result.linear_steps.back().factor_nnz : 0;
        system_->restore_ilut_state(saved.iteration.ilut_state, saved.iteration.ilut_anchor_temperature, expected_nnz);
    }

    void prepare() {
        mesh_.emplace(g);
        side_a_ = make_side_view(a, *mesh_, c.second_order_a, true, c.strict_energy_balance);
        side_b_ = make_side_view(b, *mesh_, c.second_order_b, solve_b, c.strict_energy_balance);
        system_ = std::make_unique<CoupledModelHSystem>(
            g, side_a_, side_b_, ks, ArrayView<const double>{}, prescribed_b, gmres_policy_2d());
    }

    double compute_qb() const {
        const auto& mesh = *mesh_;
        double q = 0.;
        for (std::size_t i = 0; i < g.nx; ++i) {
            for (std::size_t j = 0; j < g.ny; ++j) {
                const auto p = mesh.cell(i, j);
                q += b.hv[p] * (t.solid[p] - t.b[p]) * mesh.volume(i, j);
            }
        }
        return q;
    }

    bool physical_gates_satisfied(const PhysicalHeatLedger& ledger, double ratio) const {
        if (!ledger.boundary_complete || !std::isfinite(ratio) || ratio > 1e-7) return false;
        if (c.strict_energy_balance) return true;
        return build_audit_2d(*mesh_, side_a_, side_b_, t, result.last_a, result.last_b, ledger).passed;
    }

    void publish_audit_and_finish(std::optional<PhysicalHeatLedger> ledger_opt) {
        const auto& mesh = *mesh_;
        if (c.strict_energy_balance) {
            if (result.iterations > 0) {
                PhysicalHeatLedger ledger = ledger_opt ? std::move(*ledger_opt) : system_->evaluate_ledger(t);
                result.energy_error_ratio = energy_balance_error(ledger) / energy_scale(g, a.hv, b.hv, t);
                result.physical_audit_available = true;
                if (physical_audit) *physical_audit = std::move(ledger);
            }
        } else {
            PhysicalHeatLedger ledger = ledger_opt ? std::move(*ledger_opt) : system_->evaluate_ledger(t);
            result.energy_error_ratio = energy_balance_error(ledger) / energy_scale(g, a.hv, b.hv, t);
            if (!result.audit_available) {
                result.audit = build_audit_2d(mesh, side_a_, side_b_, t, result.last_a, result.last_b, ledger);
                result.audit_available = true;
            }
            if (physical_audit) {
                *physical_audit = std::move(ledger);
                result.physical_audit_available = true;
            }
        }
        phase = ModelHPhase::completed;
        system_.reset();
    }

    void advance() {
        if (phase == ModelHPhase::failed) throw std::logic_error("failed model-h run cannot advance");
        if (phase != ModelHPhase::active) return;
        if (!boundary) throw std::logic_error("model-h run is already advancing");
        boundary = false;
        try {
            if (result.iterations == c.max_iterations) {
                publish_audit_and_finish(std::nullopt);
                return;
            }
            if (cancelled()) throw CancelledSignal{};

            // Isolated-component physical consistency gate runs only before the first
            // solve of a positive budget, preserving native zero-budget returns.
            system_->check_isolated_component_compatibility();

            // 1. Evaluate current exact direct physical ledger (non-finite fails immediately).
            PhysicalHeatLedger cur_ledger = system_->evaluate_ledger(t);
            const double cur_err = energy_balance_error(cur_ledger);
            const double cur_scale = energy_scale(g, a.hv, b.hv, t);
            const double cur_ratio = cur_err / cur_scale;
            if (!std::isfinite(cur_err) || !std::isfinite(cur_scale) || !std::isfinite(cur_ratio)) {
                throw std::domain_error("nonfinite coupled model-h energy balance");
            }

            result.audit_available = false;
            result.physical_audit_available = false;

            // 2. Assemble exact J_SOU and verify current equation rows before unknown-inflow exit.
            const Eigen::VectorXd r = system_->pack_residual(cur_ledger);
            system_->assemble_exact_jacobian(t);
            system_->check_exact_rows(r);

            // 3. Known incomplete boundary (!boundary_complete) hands back immediately
            // after exact-row validation and before zero-update stagnation or descent checks.
            if (!cur_ledger.boundary_complete) {
                ++result.iterations;
                result.residual = 0.;
                result.q_b = compute_qb();
                result.energy_error_ratio = cur_ratio;
                result.last_a.assign(t.a.data, t.a.data + t.a.size);
                result.last_b.assign(t.b.data, t.b.data + t.b.size);
                if (c.progress) c.progress(c.context, result.iterations, c.max_iterations);
                if (cancelled()) throw CancelledSignal{};
                if (c.strict_energy_balance) {
                    result.finishing_checks.push_back({result.iterations, false, false, cur_ratio});
                } else {
                    result.audit = build_audit_2d(*mesh_, side_a_, side_b_, t, result.last_a, result.last_b, cur_ledger);
                    result.audit_available = true;
                    result.finishing_checks.push_back({result.iterations, false, result.audit.equations_ok, cur_ratio});
                }
                result.stop = TemperatureStop::budget_exhausted;
                publish_audit_and_finish(std::move(cur_ledger));
                return;
            }

            // 4. Solve J_SOU * delta = r on complete boundary.
            auto gmres_out = system_->solve_newton_direction(
                t, r, result.factorizations, [&]() { return cancelled(); }, true,
                GmresDiagnosticContext{"model_h_2d", result.iterations + 1});

            result.total_krylov_steps += gmres_out.krylov_steps;
            result.max_step_krylov_steps = std::max(result.max_step_krylov_steps, gmres_out.krylov_steps);
            result.max_step_true_residual = std::max(result.max_step_true_residual, gmres_out.true_residual);

            // 5. Backtracking line search and zero-update / stagnation rules.
            double step_change = 0.;
            double alpha_accepted = c.step_limit;
            PhysicalHeatLedger next_ledger;
            const Eigen::VectorXd saved_t = pack(t, solve_b);
            const double delta_max = gmres_out.delta.cwiseAbs().maxCoeff();
            if (delta_max == 0.) {
                if (!physical_gates_satisfied(cur_ledger, cur_ratio)) {
                    throw std::domain_error("coupled model-h stalled with zero update before convergence");
                }
                next_ledger = std::move(cur_ledger);
                step_change = 0.;
            } else {
                bool accepted = false;
                constexpr double min_alpha = model_h_common::coupled_line_search_min_alpha;
                double alpha = c.step_limit;
                while (alpha >= min_alpha * 0.999999) {
                    if (cancelled()) {
                        restore(t, saved_t, solve_b);
                        throw CancelledSignal{};
                    }
                    double max_diff = 0.;
                    for (std::size_t p = 0; p < mesh_->n; ++p) {
                        const double da = alpha * gmres_out.delta[system_->dof_index(p, 0)];
                        const double new_a = saved_t[p] + da;
                        const double ds = alpha * gmres_out.delta[system_->dof_index(p, 2)];
                        const double new_s = saved_t[(solve_b ? 2 : 1) * mesh_->n + p] + ds;
                        t.a[p] = new_a;
                        t.solid[p] = new_s;
                        max_diff = std::max({max_diff, std::abs(new_a - saved_t[p]),
                                             std::abs(new_s - saved_t[(solve_b ? 2 : 1) * mesh_->n + p])});
                        if (solve_b) {
                            const double db = alpha * gmres_out.delta[system_->dof_index(p, 1)];
                            const double new_b = saved_t[mesh_->n + p] + db;
                            t.b[p] = new_b;
                            max_diff = std::max(max_diff, std::abs(new_b - saved_t[mesh_->n + p]));
                        }
                    }
                    if (!std::isfinite(max_diff)) {
                        restore(t, saved_t, solve_b);
                        throw std::domain_error("nonfinite coupled model-h candidate temperature");
                    }
                    if (max_diff == 0.) {
                        restore(t, saved_t, solve_b);
                        if (physical_gates_satisfied(cur_ledger, cur_ratio)) {
                            next_ledger = std::move(cur_ledger);
                            step_change = 0.;
                            alpha_accepted = alpha;
                            accepted = true;
                        }
                        break;
                    }
                    PhysicalHeatLedger cand_ledger;
                    try {
                        cand_ledger = system_->evaluate_ledger(t);
                    } catch (...) {
                        restore(t, saved_t, solve_b);
                        throw;
                    }
                    const double cand_err = energy_balance_error(cand_ledger);
                    if (!std::isfinite(cand_err)) {
                        restore(t, saved_t, solve_b);
                        throw std::domain_error("nonfinite coupled model-h candidate energy balance");
                    }
                    if (cand_err < cur_err) {
                        next_ledger = std::move(cand_ledger);
                        step_change = max_diff;
                        alpha_accepted = alpha;
                        accepted = true;
                        break;
                    }
                    alpha *= 0.5;
                }
                if (!accepted) {
                    restore(t, saved_t, solve_b);
                    throw std::domain_error("coupled model-h line search failed to decrease energy error");
                }
            }

            // Record start-of-last-accepted-step temperatures for linearization_defect.
            result.last_a.assign(saved_t.data(), saved_t.data() + mesh_->n);
            if (solve_b) {
                result.last_b.assign(saved_t.data() + mesh_->n, saved_t.data() + 2 * mesh_->n);
            } else {
                result.last_b.assign(t.b.data, t.b.data + t.b.size);
            }

            ++result.iterations;
            result.residual = step_change;
            result.linear_steps.push_back({
                result.iterations, gmres_out.krylov_steps, gmres_out.rebuilt_in_step,
                gmres_out.rebuild_reason, system_->row_scale_min(), system_->row_scale_max(),
                gmres_out.true_residual, alpha_accepted, gmres_out.factor_nnz
            });
            if (c.progress) c.progress(c.context, result.iterations, c.max_iterations);
            if (cancelled()) throw CancelledSignal{};

            const double q = compute_qb();
            result.q_b = q;
            const auto current = pack(t, solve_b);
            if (have_q
                && std::abs(q - previous_q) / std::max({std::abs(q), std::abs(previous_q), 1.0}) < c.q_relative_tolerance
                && (current - previous).cwiseAbs().maxCoeff() < c.temperature_tolerance) {
                const double ratio = energy_balance_error(next_ledger) / energy_scale(g, a.hv, b.hv, t);
                result.energy_error_ratio = ratio;
                const bool phys_ok = next_ledger.boundary_complete && std::isfinite(ratio) && ratio <= 1e-7;
                if (c.strict_energy_balance) {
                    result.finishing_checks.push_back({result.iterations, phys_ok, phys_ok, ratio});
                    if (phys_ok) {
                        result.stop = TemperatureStop::converged;
                        publish_audit_and_finish(std::move(next_ledger));
                        return;
                    }
                } else {
                    result.audit = build_audit_2d(*mesh_, side_a_, side_b_, t, result.last_a, result.last_b, next_ledger);
                    result.audit_available = true;
                    const bool passed = phys_ok && result.audit.passed;
                    result.finishing_checks.push_back({result.iterations, passed, result.audit.equations_ok, ratio});
                    if (passed) {
                        result.stop = TemperatureStop::converged;
                        publish_audit_and_finish(std::move(next_ledger));
                        return;
                    }
                }
            }

            previous_q = q;
            have_q = true;
            previous = current;
            if (result.iterations == c.max_iterations) {
                publish_audit_and_finish(std::move(next_ledger));
                return;
            }
            boundary = true;
        } catch (const CancelledSignal&) {
            result.stop = TemperatureStop::cancelled;
            result.audit_available = false;
            result.physical_audit_available = false;
            result.energy_error_ratio = std::numeric_limits<double>::quiet_NaN();
            result.q_b = std::numeric_limits<double>::quiet_NaN();
            phase = ModelHPhase::cancelled;
        } catch (...) {
            phase = ModelHPhase::failed;
            throw;
        }
    }

    ModelHRunState2D snapshot() const {
        if (phase != ModelHPhase::active || !boundary)
            throw std::logic_error("model-h run has no active save boundary");
        system_->materialize_restored_anchor();
        ModelHIterationState iter;
        const ArrayView<double> values[]{t.a, t.b, t.solid};
        for (std::size_t i = 0; i < 3; ++i)
            iter.temperature[i].assign(values[i].data, values[i].data + values[i].size);
        iter.previous.assign(previous.data(), previous.data() + previous.size());
        iter.previous_q = previous_q;
        iter.have_q = have_q;
        iter.ilut_state = system_->ilut_state();
        iter.ilut_anchor_temperature = system_->ilut_anchor();
        iter.total_krylov_steps = result.total_krylov_steps;
        iter.max_step_krylov_steps = result.max_step_krylov_steps;
        iter.factorizations = result.factorizations;
        iter.max_step_true_residual = result.max_step_true_residual;
        return {std::move(iter), result};
    }

    ModelHResult2D take_result() {
        if (taken || (phase != ModelHPhase::completed && phase != ModelHPhase::cancelled))
            throw std::logic_error("model-h result is not available");
        taken = true;
        return std::move(result);
    }
};

ModelHRun2D::ModelHRun2D(const GridView& g, const ModelHFluid2D& a, const ModelHFluid2D& b,
                         ArrayView<const double> ks, TemperatureStateView t, const ModelHControl2D& c,
                         ArrayView<const double> prescribed_b, PhysicalHeatLedger* physical_audit)
    : impl_(std::make_unique<Impl>(g, a, b, ks, t, c, prescribed_b, physical_audit)) {}

ModelHRun2D::ModelHRun2D(const GridView& g, const ModelHFluid2D& a, const ModelHFluid2D& b,
                         ArrayView<const double> ks, TemperatureStateView t, const ModelHControl2D& c,
                         const ModelHRunState2D& saved, ArrayView<const double> prescribed_b,
                         PhysicalHeatLedger* physical_audit)
    : impl_(std::make_unique<Impl>(g, a, b, ks, t, c, prescribed_b, physical_audit, saved)) {}

ModelHRun2D::~ModelHRun2D() = default;
ModelHPhase ModelHRun2D::advance() { impl_->advance(); return impl_->phase; }
ModelHPhase ModelHRun2D::phase() const { return impl_->phase; }
ModelHRunState2D ModelHRun2D::snapshot() const { return impl_->snapshot(); }
ModelHResult2D ModelHRun2D::take_result() { return impl_->take_result(); }

ModelHResult2D solve_model_h_2d(const GridView& g, const ModelHFluid2D& a,
                                const ModelHFluid2D& b, ArrayView<const double> ks,
                                TemperatureStateView t, const ModelHControl2D& c,
                                ArrayView<const double> prescribed_b,
                                PhysicalHeatLedger* physical_audit) {
    ModelHRun2D run(g, a, b, ks, t, c, prescribed_b, physical_audit);
    while (run.phase() == ModelHPhase::active) run.advance();
    return run.take_result();
}
}  // namespace tpmshx
