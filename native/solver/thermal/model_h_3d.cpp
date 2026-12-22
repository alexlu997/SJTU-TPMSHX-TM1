#include "tpmshx/model_h_3d.hpp"
#include "thermal/coupled_newton_loop.hpp"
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
using Coordinate = std::array<std::size_t, 3>;

struct Mesh3D {
    const GridView& g;
    std::size_t n;
    Coordinate counts;
    explicit Mesh3D(const GridView& grid)
        : g(grid), n(grid.nx * grid.ny * grid.nz), counts{grid.nx, grid.ny, grid.nz} {}
    std::size_t face(std::size_t axis, const Coordinate& c) const {
        return (c[0] * (g.ny + (axis == 1)) + c[1]) * (g.nz + (axis == 2)) + c[2];
    }
    Coordinate point(std::size_t p) const {
        return {p / (g.ny * g.nz), (p / g.nz) % g.ny, p % g.nz};
    }
    std::size_t patch(std::size_t axis, const Coordinate& c) const {
        if (axis == 0) return c[1] * g.nz + c[2];
        if (axis == 1) return c[0] * g.nz + c[2];
        return c[0] * g.ny + c[1];
    }
    double volume(const Coordinate& c) const {
        return g.dx[c[0]] * g.dy[c[1]] * g.dz[c[2]];
    }
};

// Build the public 3D Model-H audit directly from the exact m*h(T_f) ledger.
// Public 3D residuals keep the opposite sign (D*T - RHS) relative to the common ledger (RHS - D*T).
ModelHAudit3D build_audit_3d(
    const Mesh3D& mesh,
    const CoupledSideView& side_a,
    const CoupledSideView& side_b,
    TemperatureStateView t,
    const PhysicalHeatLedger& ledger) {
    ModelHAudit3D result{};
    result.boundary_complete = ledger.boundary_complete;
    result.solid_residual = ledger.residual[2];
    for (double& r : result.solid_residual) r = -r;
    const double solid_source = ledger.source_integral[2];
    for (std::size_t p = 0; p < mesh.n; ++p) result.volume += mesh.volume(mesh.point(p));

    const CoupledSideView* sides[]{&side_a, &side_b};
    const ArrayView<const double> temperatures[]{view(t.a), view(t.b)};
    for (std::size_t index = 0; index < 2; ++index) {
        const auto& side = *sides[index];
        auto& out = result.sides[index];
        const auto temp = temperatures[index];
        out.boundary_complete = true;
        if (side.cp) out.cp_coefficients = *side.cp;
        out.temperature_min = *std::min_element(temp.data, temp.data + temp.size);
        out.temperature_max = *std::max_element(temp.data, temp.data + temp.size);
        if (ledger.solved[index]) {
            out.residual = ledger.residual[index];
            for (double& r : out.residual) r = -r;
            const auto dir = static_cast<std::size_t>(side.boundary.direction);
            const auto inlet_axis = dir / 2;
            out.inlet_diffusion.resize(mesh.n / mesh.counts[inlet_axis]);
            for (std::size_t f = 0; f < 6; ++f) {
                out.boundaries[f].enthalpy_faces = ledger.advective_out[index][f];
            }
            for (std::size_t p = 0; p < mesh.n; ++p) {
                const auto c = mesh.point(p);
                const double vol = mesh.volume(c);
                const double r = out.residual[p];
                out.residual_sum += r;
                out.residual_max = std::max(out.residual_max, std::abs(r));
                out.exchange += side.hv[p] * vol * (t.solid[p] - temp[p]);
                out.source += optional(side.source, p, 0.) * vol;
                if (c[inlet_axis] == (dir % 2 == 0 ? 0 : mesh.counts[inlet_axis] - 1)) {
                    const auto patch = mesh.patch(inlet_axis, c);
                    const double value = -ledger.diffusive_out[index][dir][patch];
                    out.inlet_diffusion[patch] = value;
                    out.diffusion_in += value;
                }
                for (std::size_t f = 0; f < 6; ++f) {
                    const auto axis = f / 2;
                    if (c[axis] != (f % 2 == 0 ? 0 : mesh.counts[axis] - 1)) continue;
                    auto fc = c;
                    if (f % 2) ++fc[axis];
                    const auto fp = mesh.face(axis, fc);
                    const auto patch = mesh.patch(axis, c);
                    const double sign = f % 2 == 0 ? -1. : 1.;
                    const double mass = sign * side.mass[axis][fp];
                    const bool inlet = (f == dir) && (side.opening(patch) > 0.);
                    auto& boundary = out.boundaries[f];
                    const double flux = boundary.enthalpy_faces[patch];
                    boundary.mass_out += mass;
                    boundary.enthalpy_out += flux;
                    if (mass < 0. && !inlet) {
                        boundary.unknown_mass_in -= mass;
                        ++boundary.unknown_inflow_count;
                    }
                    if (inlet && mass >= 0.) boundary.inlet_reverse_mass_out += mass;
                }
            }
            for (const auto& boundary : out.boundaries) {
                out.mass_net += boundary.mass_out;
                out.advective_in -= boundary.enthalpy_out;
                out.boundary_complete = out.boundary_complete && boundary.unknown_inflow_count == 0;
            }
            out.numerical_external_in = out.advective_in + out.diffusion_in;
            out.normalization = std::max(std::abs(out.exchange), 1.0);
            out.global_ratio = std::abs(out.residual_sum) / out.normalization;
            out.cell_ratio = out.residual_max * static_cast<double>(mesh.n) / out.normalization;
            result.gates[2 * index] = std::isfinite(out.global_ratio) && out.global_ratio < .01;
            result.gates[2 * index + 1] = std::isfinite(out.cell_ratio) && out.cell_ratio < .01;
            result.boundary_complete = result.boundary_complete && out.boundary_complete;
        }
    }
    for (double r : result.solid_residual) {
        result.solid_sum += r;
        result.solid_max = std::max(result.solid_max, std::abs(r));
    }
    result.full_residual_sum = result.sides[0].residual_sum + result.sides[1].residual_sum + result.solid_sum;
    result.numerical_external_in = result.sides[0].numerical_external_in + result.sides[1].numerical_external_in;
    result.explicit_source = result.sides[0].source + result.sides[1].source + solid_source;
    result.telescoping_error = result.full_residual_sum + result.numerical_external_in + result.explicit_source;
    const double qa = result.sides[0].exchange;
    const double qb = result.sides[1].exchange;
    result.ltne_source_ratio = std::abs(qa + qb) / std::max({std::abs(qa), std::abs(qb), 1.0});
    result.gates[4] = std::isfinite(result.ltne_source_ratio) && result.ltne_source_ratio < .01;
    result.gates[5] = result.boundary_complete;
    result.passed = std::all_of(result.gates.begin(), result.gates.end(), [](bool passed) { return passed; });
    return result;
}

void validate(
    const GridView& g,
    const ModelHFluid3D& a,
    const ModelHFluid3D& b,
    ArrayView<const double> ks,
    ArrayView<const double> source_s,
    TemperatureStateView t,
    const ModelHControl3D& control,
    ArrayView<const double> prescribed_b) {
    const auto n = product(product(g.nx, g.ny), g.nz);
    if (g.nz <= 1 || g.nx == std::numeric_limits<std::size_t>::max()
        || g.ny == std::numeric_limits<std::size_t>::max() || g.nz == std::numeric_limits<std::size_t>::max())
        throw std::invalid_argument("3D model-h requires nz>1 and valid extents");
    const Coordinate extents{
        product(product(g.nx + 1, g.ny), g.nz),
        product(product(g.nx, g.ny + 1), g.nz),
        product(product(g.nx, g.ny), g.nz + 1)
    };
    if (n > static_cast<std::size_t>(std::numeric_limits<int>::max()) / 3)
        throw std::invalid_argument("3D model-h state is too large");
    coefficient(g.dx, g.nx, true);
    coefficient(g.dy, g.ny, true);
    coefficient(g.dz, g.nz, true);
    coefficient(ks, n);
    if (source_s.size) check(source_s, n);
    if (!control.cpu_threads || !std::isfinite(control.q_relative_tolerance) || control.q_relative_tolerance < 0.
        || !std::isfinite(control.temperature_tolerance) || control.temperature_tolerance <= 0.
        || !std::isfinite(control.step_limit) || control.step_limit <= 0. || control.step_limit > 1.)
        throw std::invalid_argument("invalid 3D model-h control");
    const ArrayView<double> states[]{t.a, t.b, t.solid};
    if (prescribed_b.size) {
        if (!control.strict_energy_balance)
            throw std::invalid_argument("prescribed model-h B requires strict energy mode");
        check(prescribed_b, n);
        for (auto state : states) disjoint(view(state), prescribed_b);
    }
    for (std::size_t i = 0; i < 3; ++i) {
        check(states[i], n, control.warm_start);
        for (std::size_t j = i + 1; j < 3; ++j) disjoint(view(states[i]), view(states[j]));
        for (auto input : {g.dx, g.dy, g.dz, ks, source_s}) disjoint(view(states[i]), input);
    }
    if (a.fluid == Fluid::water && b.fluid == Fluid::water && !control.strict_energy_balance)
        throw std::invalid_argument("3D model-h supports symmetric AA/AW/WA");
    for (const auto* f : {&a, &b}) {
        const bool solved = (f == &a) || !prescribed_b.size;
        if (solved) {
            if (!std::isfinite(f->constant_cp) || f->constant_cp < 0.)
                throw std::invalid_argument("invalid 3D model-h constant_cp");
            if (f->constant_cp == 0.) model_h_coefficients(f->fluid);
        }
        coefficient(f->conductivity, n);
        coefficient(f->hv, n);
        check(f->mass_x, extents[0], solved);
        check(f->mass_y, extents[1], solved);
        check(f->mass_z, extents[2], solved);
        if (f->source.size) check(f->source, n);
        const auto& bc = f->boundary;
        if (bc.direction < 0 || bc.direction > 5 || !std::isfinite(bc.inlet_temperature)
            || (solved && bc.inlet_temperature <= 0.) || bc.capacity_flux.size)
            throw std::invalid_argument("invalid 3D model-h boundary");
        const std::size_t counts[]{g.nx, g.ny, g.nz};
        const auto count = n / counts[bc.direction / 2];
        if (bc.profile.size) {
            if (solved) coefficient(bc.profile, count, true);
            else check(bc.profile, count);
        }
        if (bc.opening.size) {
            coefficient(bc.opening, count);
            for (std::size_t p = 0; p < count; ++p)
                if (bc.opening[p] > 1.) throw std::invalid_argument("invalid 3D model-h opening");
        }
        for (auto state : states)
            for (auto input : {f->conductivity, f->hv, f->mass_x, f->mass_y, f->mass_z, f->source, bc.profile, bc.opening})
                disjoint(view(state), input);
    }
}

CoupledSideView make_side_view(const ModelHFluid3D& f, bool second_order, bool solved, bool strict,
                               std::array<double, 5>& cp_storage) {
    CoupledSideView side;
    side.fluid = f.fluid;
    if (solved) {
        if (f.constant_cp > 0.) {
            cp_storage = {f.constant_cp, 0., 0., 0., 0.};
            side.cp = &cp_storage;
        } else {
            side.cp = &model_h_coefficients(f.fluid);
        }
    } else {
        side.cp = nullptr;
    }
    side.conductivity = f.conductivity;
    side.hv = f.hv;
    side.source = f.source;
    side.mass = {f.mass_x, f.mass_y, f.mass_z};
    side.boundary = f.boundary;
    side.second_order = second_order;
    side.strict_boundary = strict;
    side.solved = solved;
    return side;
}

GmresPolicy default_3d_policy() {
    return GmresPolicy{};
}
}  // namespace

struct ModelHRun3D::Impl {
    GridView grid;
    ModelHFluid3D a, b;
    ArrayView<const double> ks, source_s;
    TemperatureStateView t;
    ModelHControl3D control;
    ArrayView<const double> prescribed_b;
    PhysicalHeatLedger* physical_audit;
    bool solve_b, have_q = false, taken = false, boundary = true;
    ModelHPhase phase = ModelHPhase::active;
    ModelHResult3D result{};
    std::optional<Mesh3D> mesh_;
    std::array<double, 5> cp_a_storage_{}, cp_b_storage_{};
    CoupledSideView side_a_{}, side_b_{};
    std::unique_ptr<CoupledModelHSystem> system_;
    Eigen::VectorXd previous;
    double previous_q = 0.;
    double last_cur_ratio_ = -1.;
    double last_alpha_accepted_ = 1.;
    double inexact_eta_cap_ = 2e-3;
    std::optional<PhysicalHeatLedger> last_ledger_;
    std::optional<PhysicalHeatLedger> cached_cur_ledger_;

    bool cancelled() const { return control.cancel && control.cancel(control.context); }

    Impl(const GridView& input_grid, const ModelHFluid3D& input_a, const ModelHFluid3D& input_b,
         ArrayView<const double> input_ks, ArrayView<const double> input_source_s, TemperatureStateView fields,
         const ModelHControl3D& input_control, ArrayView<const double> input_prescribed,
         PhysicalHeatLedger* output)
        : grid(input_grid), a(input_a), b(input_b), ks(input_ks), source_s(input_source_s), t(fields),
          control(input_control), prescribed_b(input_prescribed), physical_audit(output),
          solve_b(prescribed_b.size == 0) {
        validate(grid, a, b, ks, source_s, t, control, prescribed_b);
        result.stop = TemperatureStop::budget_exhausted;
        result.q_b = std::numeric_limits<double>::quiet_NaN();
        if (cancelled()) {
            result.stop = TemperatureStop::cancelled;
            phase = ModelHPhase::cancelled;
            return;
        }
        if (!control.warm_start) {
            std::fill_n(t.a.data, t.a.size, a.boundary.inlet_temperature);
            if (solve_b) std::fill_n(t.b.data, t.b.size, b.boundary.inlet_temperature);
            std::fill_n(t.solid.data, t.solid.size, .5 * (a.boundary.inlet_temperature + b.boundary.inlet_temperature));
        }
        if (!solve_b) std::copy_n(prescribed_b.data, prescribed_b.size, t.b.data);
        for (auto src : {a.source, solve_b ? b.source : ArrayView<const double>{}, source_s})
            for (std::size_t p = 0; p < src.size; ++p)
                result.has_sources = result.has_sources || src[p] != 0.;
        prepare();
        previous = pack(t, solve_b);
    }

    Impl(const GridView& input_grid, const ModelHFluid3D& input_a, const ModelHFluid3D& input_b,
         ArrayView<const double> input_ks, ArrayView<const double> input_source_s, TemperatureStateView fields,
         const ModelHControl3D& input_control, ArrayView<const double> input_prescribed,
         PhysicalHeatLedger* output, const ModelHRunState3D& saved)
        : grid(input_grid), a(input_a), b(input_b), ks(input_ks), source_s(input_source_s), t(fields),
          control(input_control), prescribed_b(input_prescribed), physical_audit(output),
          solve_b(prescribed_b.size == 0) {
        validate(grid, a, b, ks, source_s, t, control, prescribed_b);
        validate_coupled_iteration_state(saved.iteration, saved.result, control, t.a.size, prescribed_b);
        bool has_sources = false;
        for (auto src : {a.source, solve_b ? b.source : ArrayView<const double>{}, source_s})
            for (std::size_t p = 0; p < src.size; ++p)
                has_sources = has_sources || src[p] != 0.;
        if (saved.result.has_sources != has_sources)
            throw std::invalid_argument("saved model-h source state differs");
        // Verify saved previous temperature and previous_q agree with saved temperature state before mutating t.
        const std::size_t n = t.a.size;
        const auto check_prev_slice = [&](std::size_t side, std::size_t slot) {
            const auto& field = saved.iteration.temperature[side];
            if (!std::equal(field.begin(), field.end(), saved.iteration.previous.begin() + static_cast<std::ptrdiff_t>(slot * n)))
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
            for (std::size_t p = 0; p < mesh.n; ++p) {
                expected_q += b.hv[p] * (saved.iteration.temperature[2][p] - saved.iteration.temperature[1][p])
                    * mesh.volume(mesh.point(p));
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
        mesh_.emplace(grid);
        side_a_ = make_side_view(a, control.second_order_a, true, control.strict_energy_balance, cp_a_storage_);
        side_b_ = make_side_view(b, control.second_order_b, solve_b, control.strict_energy_balance, cp_b_storage_);
        system_ = std::make_unique<CoupledModelHSystem>(
            grid, side_a_, side_b_, ks, source_s, prescribed_b, default_3d_policy(), control.cpu_threads);
    }

    double compute_qb() const {
        const auto& mesh = *mesh_;
        auto& pool = system_->pool();
        auto chunk = [&](std::size_t lo, std::size_t hi) {
            double q = 0.;
            for (std::size_t p = lo; p < hi; ++p) {
                q += b.hv[p] * (t.solid[p] - t.b[p]) * mesh.volume(mesh.point(p));
            }
            return q;
        };
        if (pool.thread_count() > 1 && mesh.n >= 16384) {
            return pool.parallel_reduce(0, mesh.n, 8192, 0., chunk, [](double u, double v) { return u + v; });
        }
        return chunk(0, mesh.n);
    }

    bool physical_gates_satisfied(const PhysicalHeatLedger& ledger, double ratio) const {
        if (!ledger.boundary_complete || !std::isfinite(ratio) || ratio > control.energy_ratio_tolerance) return false;
        if (control.strict_energy_balance || result.has_sources || control.energy_ratio_tolerance > 1e-7) return true;
        return build_audit_3d(*mesh_, side_a_, side_b_, t, ledger).passed;
    }

    void publish_audit_and_finish(std::optional<PhysicalHeatLedger> ledger_opt) {
        const auto& mesh = *mesh_;
        if (control.strict_energy_balance) {
            if (result.iterations > 0) {
                PhysicalHeatLedger ledger = ledger_opt ? std::move(*ledger_opt) : system_->evaluate_ledger(t);
                result.energy_error_ratio = energy_balance_error(ledger) / energy_scale(grid, a.hv, b.hv, t);
                result.physical_audit_available = true;
                if (solve_b && !result.audit_available) {
                    result.audit = build_audit_3d(mesh, side_a_, side_b_, t, ledger);
                    result.audit_available = true;
                }
                if (physical_audit) *physical_audit = std::move(ledger);
            } else if (solve_b && !result.audit_available) {
                // Zero-budget strict call keeps physical_audit_available = false while
                // returning the non-strict structural audit when B is solved, matching prior contract.
                PhysicalHeatLedger ledger = system_->evaluate_ledger(t);
                result.audit = build_audit_3d(mesh, side_a_, side_b_, t, ledger);
                result.audit_available = true;
            }
        } else {
            PhysicalHeatLedger ledger = ledger_opt ? std::move(*ledger_opt) : system_->evaluate_ledger(t);
            result.energy_error_ratio = energy_balance_error(ledger) / energy_scale(grid, a.hv, b.hv, t);
            if (!result.audit_available) {
                result.audit = build_audit_3d(mesh, side_a_, side_b_, t, ledger);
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
            if (result.iterations == control.max_iterations) {
                publish_audit_and_finish(std::move(last_ledger_));
                return;
            }
            if (cancelled()) throw CancelledSignal{};

            // Isolated-component physical consistency gate runs only before the first
            // solve of a positive budget, preserving native zero-budget returns.
            system_->check_isolated_component_compatibility();

            // 1. Evaluate current exact direct physical ledger (reuse previous step's accepted ledger).
            PhysicalHeatLedger cur_ledger = cached_cur_ledger_
                ? std::move(*cached_cur_ledger_)
                : system_->evaluate_ledger(t);
            cached_cur_ledger_.reset();
            const double cur_err = energy_balance_error(cur_ledger);
            const double cur_scale = energy_scale(grid, a.hv, b.hv, t);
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
                if (control.progress) control.progress(control.context, result.iterations, control.max_iterations);
                if (cancelled()) throw CancelledSignal{};
                if (control.strict_energy_balance) {
                    result.finishing_checks.push_back({result.iterations, {}, false, cur_ratio});
                } else {
                    result.audit = build_audit_3d(*mesh_, side_a_, side_b_, t, cur_ledger);
                    result.audit_available = true;
                    result.finishing_checks.push_back({result.iterations, result.audit.gates, false, cur_ratio});
                }
                result.stop = TemperatureStop::budget_exhausted;
                publish_audit_and_finish(std::move(cur_ledger));
                return;
            }

            // 4. Solve J_SOU * delta = r on complete boundary.
            // Adaptive inexact Newton forcing on large 3D grids: solve each Newton step
            // to ~1e-3..2e-3 (sufficient for ~500-1000x residual reduction per step) and
            // automatically tighten by 0.1x down to 1e-8 only if a full Newton step near
            // convergence (cur_ratio < 1e-4) fails to cut the residual by at least 2x.
            double step_linear_tol = model_h_common::coupled_gmres_true_residual_limit;
            if (mesh_->n >= 8192) {
                if (cur_ratio < 1e-4 && last_cur_ratio_ > 0.
                    && last_alpha_accepted_ >= control.step_limit * 0.99
                    && cur_ratio > 0.5 * last_cur_ratio_) {
                    inexact_eta_cap_ = std::max(model_h_common::coupled_gmres_true_residual_limit,
                                                inexact_eta_cap_ * 0.1);
                }
                const double base_eta = coupled_newton::adaptive_inexact_gmres_tol(cur_ratio);
                step_linear_tol = std::clamp(std::min(base_eta, inexact_eta_cap_),
                                             model_h_common::coupled_gmres_true_residual_limit,
                                             model_h_common::coupled_gmres_inexact_residual_limit);
            }
            last_cur_ratio_ = cur_ratio;
            auto gmres_out = system_->solve_newton_direction(
                t, r, result.factorizations, [&]() { return cancelled(); }, true,
                GmresDiagnosticContext{"model_h_3d", result.iterations + 1}, step_linear_tol);

            result.total_krylov_steps += gmres_out.krylov_steps;
            result.max_step_krylov_steps = std::max(result.max_step_krylov_steps, gmres_out.krylov_steps);
            result.max_step_true_residual = std::max(result.max_step_true_residual, gmres_out.true_residual);

            // 4. Backtracking line search and zero-update / stagnation rules.
            double step_change = 0.;
            double alpha_accepted = control.step_limit;
            PhysicalHeatLedger next_ledger;
            const double delta_max = gmres_out.delta.cwiseAbs().maxCoeff();
            if (delta_max == 0.) {
                if (!physical_gates_satisfied(cur_ledger, cur_ratio)) {
                    throw std::domain_error("coupled model-h stalled with zero update before convergence");
                }
                next_ledger = std::move(cur_ledger);
                step_change = 0.;
            } else {
                const Eigen::VectorXd saved_t = pack(t, solve_b);
                constexpr double min_alpha = model_h_common::coupled_line_search_min_alpha;
                const auto ls_status = coupled_newton::backtrack_alpha(
                    control.step_limit, min_alpha, 64, [&](int, double alpha) {
                        if (cancelled()) {
                            restore(t, saved_t, solve_b);
                            return coupled_newton::TrialStatus::cancelled;
                        }
                        auto& pool = system_->pool();
                        auto upd = [&](std::size_t lo, std::size_t hi) {
                            double md = 0.;
                            const double* dp = gmres_out.delta.data();
                            const double* sp = saved_t.data();
                            const std::size_t nn = mesh_->n;
                            const std::size_t s_off = (solve_b ? 2 : 1) * nn;
                            for (std::size_t p = lo; p < hi; ++p) {
                                const double da = alpha * dp[system_->dof_index(p, 0)];
                                const double new_a = sp[p] + da;
                                const double ds = alpha * dp[system_->dof_index(p, 2)];
                                const double new_s = sp[s_off + p] + ds;
                                t.a[p] = new_a;
                                t.solid[p] = new_s;
                                md = std::max({md, std::abs(new_a - sp[p]), std::abs(new_s - sp[s_off + p])});
                                if (solve_b) {
                                    const double db = alpha * dp[system_->dof_index(p, 1)];
                                    const double new_b = sp[nn + p] + db;
                                    t.b[p] = new_b;
                                    md = std::max(md, std::abs(new_b - sp[nn + p]));
                                }
                            }
                            return md;
                        };
                        const double max_diff = (pool.thread_count() > 1 && mesh_->n >= 16384)
                            ? pool.parallel_reduce(0, mesh_->n, 8192, 0., upd, [](double u, double v) { return std::max(u, v); })
                            : upd(0, mesh_->n);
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
                                return coupled_newton::TrialStatus::accepted;
                            }
                            return coupled_newton::TrialStatus::abort;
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
                            return coupled_newton::TrialStatus::accepted;
                        }
                        return coupled_newton::TrialStatus::rejected;
                    });
                if (ls_status == coupled_newton::TrialStatus::cancelled) throw CancelledSignal{};
                if (ls_status != coupled_newton::TrialStatus::accepted) {
                    restore(t, saved_t, solve_b);
                    throw std::domain_error("coupled model-h line search failed to decrease energy error");
                }
            }

            ++result.iterations;
            result.residual = step_change;
            result.linear_steps.push_back({
                result.iterations, gmres_out.krylov_steps, gmres_out.rebuilt_in_step,
                gmres_out.rebuild_reason, system_->row_scale_min(), system_->row_scale_max(),
                gmres_out.true_residual, alpha_accepted, gmres_out.factor_nnz
            });
            if (control.progress) control.progress(control.context, result.iterations, control.max_iterations);
            if (cancelled()) throw CancelledSignal{};

            const double q = compute_qb();
            result.q_b = q;
            const auto current = pack(t, solve_b);
            if (have_q
                && std::abs(q - previous_q) / std::max({std::abs(q), std::abs(previous_q), 1.0}) < control.q_relative_tolerance
                && (current - previous).cwiseAbs().maxCoeff() < control.temperature_tolerance) {
                const double ratio = energy_balance_error(next_ledger) / energy_scale(grid, a.hv, b.hv, t);
                result.energy_error_ratio = ratio;
                const bool phys_ok = next_ledger.boundary_complete && std::isfinite(ratio) && ratio <= control.energy_ratio_tolerance;
                if (control.strict_energy_balance || control.energy_ratio_tolerance > 1e-7) {
                    result.finishing_checks.push_back({result.iterations, {}, phys_ok, ratio});
                    if (phys_ok) {
                        result.stop = TemperatureStop::converged;
                        publish_audit_and_finish(std::move(next_ledger));
                        return;
                    }
                } else if (result.has_sources) {
                    result.audit = build_audit_3d(*mesh_, side_a_, side_b_, t, next_ledger);
                    result.audit_available = true;
                    result.finishing_checks.push_back({result.iterations, result.audit.gates, phys_ok, ratio});
                    if (phys_ok) {
                        result.stop = TemperatureStop::converged;
                        publish_audit_and_finish(std::move(next_ledger));
                        return;
                    }
                } else {
                    result.audit = build_audit_3d(*mesh_, side_a_, side_b_, t, next_ledger);
                    result.audit_available = true;
                    const bool passed = phys_ok && result.audit.passed;
                    result.finishing_checks.push_back({result.iterations, result.audit.gates, phys_ok, ratio});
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
            last_alpha_accepted_ = alpha_accepted;
            cached_cur_ledger_ = std::move(next_ledger);
            if (result.iterations == control.max_iterations) {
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

    ModelHRunState3D snapshot() const {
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

    ModelHResult3D take_result() {
        if (taken || (phase != ModelHPhase::completed && phase != ModelHPhase::cancelled))
            throw std::logic_error("model-h result is not available");
        taken = true;
        return std::move(result);
    }
};

ModelHRun3D::ModelHRun3D(const GridView& grid, const ModelHFluid3D& a, const ModelHFluid3D& b,
                         ArrayView<const double> ks, ArrayView<const double> source_s, TemperatureStateView t,
                         const ModelHControl3D& control, ArrayView<const double> prescribed_b,
                         PhysicalHeatLedger* physical_audit)
    : impl_(std::make_unique<Impl>(grid, a, b, ks, source_s, t, control, prescribed_b, physical_audit)) {}

ModelHRun3D::ModelHRun3D(const GridView& grid, const ModelHFluid3D& a, const ModelHFluid3D& b,
                         ArrayView<const double> ks, ArrayView<const double> source_s, TemperatureStateView t,
                         const ModelHControl3D& control, const ModelHRunState3D& saved,
                         ArrayView<const double> prescribed_b, PhysicalHeatLedger* physical_audit)
    : impl_(std::make_unique<Impl>(grid, a, b, ks, source_s, t, control, prescribed_b, physical_audit, saved)) {}

ModelHRun3D::~ModelHRun3D() = default;
ModelHPhase ModelHRun3D::advance() { impl_->advance(); return impl_->phase; }
ModelHPhase ModelHRun3D::phase() const { return impl_->phase; }
ModelHRunState3D ModelHRun3D::snapshot() const { return impl_->snapshot(); }
ModelHResult3D ModelHRun3D::take_result() { return impl_->take_result(); }

ModelHResult3D solve_model_h_3d(const GridView& grid, const ModelHFluid3D& a,
                                const ModelHFluid3D& b, ArrayView<const double> ks,
                                ArrayView<const double> source_s, TemperatureStateView t,
                                const ModelHControl3D& control,
                                ArrayView<const double> prescribed_b,
                                PhysicalHeatLedger* physical_audit) {
    ModelHRun3D run(grid, a, b, ks, source_s, t, control, prescribed_b, physical_audit);
    while (run.phase() == ModelHPhase::active) run.advance();
    return run.take_result();
}
}  // namespace tpmshx
