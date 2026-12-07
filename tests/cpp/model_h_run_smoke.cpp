#include "tpmshx/conservative_energy.hpp"
#include "tpmshx/model_h_2d.hpp"
#include "tpmshx/model_h_3d.hpp"
#include "../../native/solver/model_h_coupled_gmres.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace {
using namespace tpmshx;
using Vector = std::vector<double>;
template <class T> ArrayView<const double> view(const T& values) { return {values.data(), values.size()}; }
void require(bool value, const char* message) { if (!value) throw std::runtime_error(message); }
bool equal(double a, double b) { return a == b || (std::isnan(a) && std::isnan(b)); }
bool same_bytes(const Vector& a, const Vector& b) {
    return a.size() == b.size()
        && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0);
}
template <class Error, class Action> void rejects(Action action) {
    bool rejected = false;
    try { action(); } catch (const Error&) { rejected = true; }
    require(rejected, "invalid run operation was accepted");
}
struct Callbacks {
    std::size_t calls = 0, cancel_at = 0;
    std::vector<std::size_t> progress;
};
bool cancel(void* context) {
    auto& state = *static_cast<Callbacks*>(context);
    ++state.calls;
    return state.cancel_at && state.calls >= state.cancel_at;
}
void progress(void* context, std::size_t done, std::size_t) {
    static_cast<Callbacks*>(context)->progress.push_back(done);
}

template <int dimension> struct Fixture {
    using Run = std::conditional_t<dimension == 2, ModelHRun2D, ModelHRun3D>;
    using State = std::conditional_t<dimension == 2, ModelHRunState2D, ModelHRunState3D>;
    using Result = std::conditional_t<dimension == 2, ModelHResult2D, ModelHResult3D>;
    using Control = std::conditional_t<dimension == 2, ModelHControl2D, ModelHControl3D>;
    using FluidType = std::conditional_t<dimension == 2, ModelHFluid2D, ModelHFluid3D>;
    static constexpr std::size_t nz = dimension == 2 ? 1 : 2, n = 6 * nz;
    Vector dx{.1, .15, .2}, dy{.08, .13}, dz = Vector(nz, dimension == 2 ? 1. : .2);
    Vector k = Vector(n, .04), hv = Vector(n, 30.), ks = Vector(n, .2), source = Vector(n, 0.);
    Vector ax = Vector(8 * nz, .02), ay = Vector(9 * nz), az = Vector(6 * (nz + 1));
    Vector bx = Vector(8 * nz), by = Vector(9 * nz, .03), bz = Vector(6 * (nz + 1));
    std::array<Vector, 3> temperature{Vector(n), Vector(n), Vector(n)};
    GridView grid{3, 2, nz, view(dx), view(dy), view(dz)};
    Callbacks callbacks;
    Control control{};
    PhysicalHeatLedger ledger;
    bool prescribed = false;
    Vector fixed_b = Vector(n, 360.);

    Fixture(bool strict, bool warm, std::size_t budget, bool fixed = false, bool sources = false)
        : prescribed(fixed) {
        control.max_iterations = budget;
        control.q_relative_tolerance = 0.;
        control.temperature_tolerance = .01;
        control.strict_energy_balance = strict;
        control.warm_start = warm;
        control.cancel = cancel;
        control.progress = progress;
        control.context = &callbacks;
        control.step_limit = 1.;
        for (std::size_t i = 0; i < n; ++i) {
            temperature[0][i] = 310. + static_cast<double>(i) / 20.;
            temperature[1][i] = 350. - static_cast<double>(i) / 30.;
            temperature[2][i] = 330.;
            if (sources) source[i] = 2.;
        }
    }
    TemperatureStateView fields() {
        return {{temperature[0].data(), n}, {temperature[1].data(), n}, {temperature[2].data(), n}};
    }
    FluidType a() {
        if constexpr (dimension == 2) return {Fluid::air, view(k), view(hv), view(ax), view(ay), {0, 300., {}, {}, {}}};
        else return {Fluid::air, view(k), view(hv), view(ax), view(ay), view(az), {0, 300., {}, {}, {}}, view(source)};
    }
    FluidType b() {
        if constexpr (dimension == 2) return {Fluid::water, view(k), view(hv), view(bx), view(by), {2, 370., {}, {}, {}}};
        else return {Fluid::water, view(k), view(hv), view(bx), view(by), view(bz), {2, 370., {}, {}, {}}, {}};
    }
    ArrayView<const double> fixed() { return prescribed ? view(fixed_b) : ArrayView<const double>{}; }
    std::unique_ptr<Run> start() {
        if constexpr (dimension == 2) return std::make_unique<Run>(grid, a(), b(), view(ks), fields(), control, fixed(), &ledger);
        else return std::make_unique<Run>(grid, a(), b(), view(ks), view(source), fields(), control, fixed(), &ledger);
    }
    std::unique_ptr<Run> restore(const State& state) {
        if constexpr (dimension == 2) return std::make_unique<Run>(grid, a(), b(), view(ks), fields(), control, state, fixed(), &ledger);
        else return std::make_unique<Run>(grid, a(), b(), view(ks), view(source), fields(), control, state, fixed(), &ledger);
    }
    Result solve() {
        if constexpr (dimension == 2) return solve_model_h_2d(grid, a(), b(), view(ks), fields(), control, fixed(), &ledger);
        else return solve_model_h_3d(grid, a(), b(), view(ks), view(source), fields(), control, fixed(), &ledger);
    }
};

template <class Result> void compare(const Result& actual, const Result& expected) {
    require(actual.stop == expected.stop && actual.iterations == expected.iterations
        && equal(actual.residual, expected.residual) && equal(actual.q_b, expected.q_b)
        && actual.audit_available == expected.audit_available
        && actual.physical_audit_available == expected.physical_audit_available
        && equal(actual.energy_error_ratio, expected.energy_error_ratio)
        && actual.finishing_checks.size() == expected.finishing_checks.size(), "resumed result differs");
    require(actual.audit.solid_residual == expected.audit.solid_residual, "resumed solid audit differs");
    for (std::size_t side = 0; side < 2; ++side) {
        const auto& a = actual.audit.sides[side];
        const auto& b = expected.audit.sides[side];
        require(a.residual == b.residual && equal(a.residual_sum, b.residual_sum)
            && equal(a.residual_max, b.residual_max), "resumed fluid audit differs");
        if constexpr (std::is_same_v<Result, ModelHResult2D>) {
            require(a.h_faces == b.h_faces && a.boundary_mass_out == b.boundary_mass_out
                && a.boundary_h_out == b.boundary_h_out && a.linearization_defect == b.linearization_defect,
                "resumed 2D face audit differs");
        } else {
            for (std::size_t face = 0; face < 6; ++face)
                require(a.boundaries[face].enthalpy_faces == b.boundaries[face].enthalpy_faces,
                    "resumed 3D face audit differs");
        }
    }
    for (std::size_t i = 0; i < actual.finishing_checks.size(); ++i) {
        const auto& a = actual.finishing_checks[i];
        const auto& b = expected.finishing_checks[i];
        require(a.iterations == b.iterations && equal(a.energy_error_ratio, b.energy_error_ratio),
            "resumed finishing history differs");
        if constexpr (std::is_same_v<Result, ModelHResult2D>)
            require(a.passed == b.passed && a.equations_ok == b.equations_ok, "resumed 2D finishing gates differ");
        else require(a.gates == b.gates && a.physical_passed == b.physical_passed, "resumed 3D finishing gates differ");
    }
    require(actual.total_krylov_steps == expected.total_krylov_steps
        && actual.max_step_krylov_steps == expected.max_step_krylov_steps
        && actual.factorizations == expected.factorizations
        && equal(actual.max_step_true_residual, expected.max_step_true_residual)
        && actual.linear_steps.size() == expected.linear_steps.size(),
        "resumed linear telemetry differs");
    for (std::size_t i = 0; i < actual.linear_steps.size(); ++i) {
        const auto& la = actual.linear_steps[i];
        const auto& lb = expected.linear_steps[i];
        require(la.newton_step == lb.newton_step && la.krylov_steps == lb.krylov_steps
            && la.rebuilt == lb.rebuilt && la.rebuild_reason == lb.rebuild_reason
            && la.factor_nnz == lb.factor_nnz
            && std::memcmp(&la.row_scale_min, &lb.row_scale_min, sizeof(double)) == 0
            && std::memcmp(&la.row_scale_max, &lb.row_scale_max, sizeof(double)) == 0
            && std::memcmp(&la.true_residual, &lb.true_residual, sizeof(double)) == 0
            && std::memcmp(&la.alpha, &lb.alpha, sizeof(double)) == 0,
            "resumed linear step bytes differ");
    }
    if constexpr (std::is_same_v<Result, ModelHResult2D>) {
        require(actual.last_a == expected.last_a && actual.last_b == expected.last_b, "resumed linearization differs");
    } else {
        require(actual.has_sources == expected.has_sources, "resumed 3D source state differs");
    }
}

void continuation_2d() {
    for (bool strict : {false, true}) for (bool warm : {false, true})
    for (std::size_t budget : {0U, 1U, 4U, 6U}) {
        Fixture<2> expected(strict, warm, budget);
        const auto reference = expected.solve();
        for (std::size_t cut = 0; cut <= std::min<std::size_t>(budget, 4U); ++cut) {
            Fixture<2> actual(strict, warm, budget);
            auto owner = actual.start();
            rejects<std::logic_error>([&] { owner->take_result(); });
            for (std::size_t i = 0; i < cut && owner->phase() == ModelHPhase::active; ++i) owner->advance();
            if (owner->phase() == ModelHPhase::active) {
                auto state = owner->snapshot();
                if (cut == 0) {
                    require(state.iteration.ilut_state == ModelHIlutState::unfactorized
                        && state.iteration.ilut_anchor_temperature[0].empty(),
                        "expected 2D unfactorized state before step 1");
                } else {
                    require(state.iteration.ilut_state == ModelHIlutState::valid
                        && state.iteration.ilut_anchor_temperature[0].size() == actual.n,
                        "expected 2D valid ILUT anchor after step 1");
                    if (cut >= 2) {
                        require(state.iteration.ilut_anchor_temperature != state.iteration.temperature,
                            "expected 2D stale-but-valid ILUT anchor");
                    }
                }
                state.iteration.temperature[0][0] += 1.;
                require(state.iteration.temperature != owner->snapshot().iteration.temperature, "snapshot aliases live temperatures");
                state = owner->snapshot();
                owner.reset();
                for (auto& field : actual.temperature) std::fill(field.begin(), field.end(), -1.);
                owner = actual.restore(state);
                state.iteration.previous[0] += 1.;
                require(state.iteration.previous != owner->snapshot().iteration.previous, "restore borrows its saved fields");
            }
            while (owner->phase() == ModelHPhase::active) owner->advance();
            require(actual.temperature == expected.temperature, "resumed 2D temperature sequence differs");
            require(actual.callbacks.calls == expected.callbacks.calls
                && actual.callbacks.progress == expected.callbacks.progress, "resumed 2D callback sequence differs");
            require(actual.ledger.residual == expected.ledger.residual, "resumed 2D physical ledger differs");
            compare(owner->take_result(), reference);
            rejects<std::logic_error>([&] { owner->snapshot(); });
            rejects<std::logic_error>([&] { owner->take_result(); });
            owner->advance();
        }
    }

    // Empty-history incomplete-boundary early handback preserves physical evidence
    // (1 step, empty linear_steps, stop=budget_exhausted, !boundary_complete).
    for (bool strict : {false, true}) {
        Fixture<2> incomp(strict, true, 10);
        // Side A inlet is x- (dir=0); positive ay on y- face (j=0) is an unknown inward mass inflow.
        incomp.ay[0] = 0.01;
        const auto res = incomp.solve();
        require(res.stop == TemperatureStop::budget_exhausted && res.iterations == 1
            && res.linear_steps.empty() && res.factorizations == 0 && res.total_krylov_steps == 0
            && res.physical_audit_available && !incomp.ledger.boundary_complete
            && res.finishing_checks.size() == 1 && !res.finishing_checks[0].passed
            && (strict || (res.audit_available && !res.audit.boundary_complete)),
            "2D empty-history incomplete-boundary handback contract failed");
    }

    // Prescribed B with NaN in unused B mass faces must still solve cleanly.
    {
        Fixture<2> expected(true, true, 15, true, false);
        expected.control.q_relative_tolerance = 1e-4;
        expected.control.temperature_tolerance = .01;
        const auto ref = expected.solve();
        require(ref.stop == TemperatureStop::converged, "2D prescribed-B baseline did not converge");

        Fixture<2> with_nan(true, true, 15, true, false);
        with_nan.control.q_relative_tolerance = 1e-4;
        with_nan.control.temperature_tolerance = .01;
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        std::fill(with_nan.bx.begin(), with_nan.bx.end(), qnan);
        std::fill(with_nan.by.begin(), with_nan.by.end(), qnan);
        const auto actual = with_nan.solve();
        compare(actual, ref);
        require(with_nan.temperature == expected.temperature, "2D prescribed-B solve depended on unused B mass faces");
    }

    // Prescribed B and ordinary continuation step-by-step.
    for (bool prescribed : {false, true}) {
        Fixture<2> expected(prescribed, true, 15, prescribed, false);
        expected.control.q_relative_tolerance = 1e-4;
        expected.control.temperature_tolerance = .01;
        const auto reference = expected.solve();
        require(reference.stop == TemperatureStop::converged, "2D continuation fixture did not converge");
        Fixture<2> actual(prescribed, true, 15, prescribed, false);
        actual.control.q_relative_tolerance = 1e-4;
        actual.control.temperature_tolerance = .01;
        auto owner = actual.start();
        while (owner->phase() == ModelHPhase::active) {
            owner->advance();
            if (owner->phase() == ModelHPhase::active) {
                const auto saved = owner->snapshot();
                owner.reset();
                owner = actual.restore(saved);
            }
        }
        compare(owner->take_result(), reference);
        require(actual.temperature == expected.temperature, "2D prescribed continuation differs");
    }

    // Mid-step cancellation at Newton start, a REAL GMRES(30) restart (after completing the
    // first 30-step Krylov cycle), and line-search trial: restoring from the prior complete
    // snapshot reproduces the uncancelled full solve byte-for-byte.
    {
        struct RestartFixture2D {
            enum : std::size_t { nx = 32, ny = 32, n = nx * ny };
            Vector dx = Vector(nx, 0.002), dy = Vector(ny, 0.002), dz = Vector{1.0};
            Vector ka = Vector(n, 0.03), kb = Vector(n, 0.6), ks = Vector(n, 200.0);
            Vector hva = Vector(n, 5.0e5), hvb = Vector(n, 5.0e5);
            Vector ax = Vector((nx + 1) * ny, 0.02), ay = Vector(nx * (ny + 1), 0.0);
            Vector bx = Vector((nx + 1) * ny, -0.02), by = Vector(nx * (ny + 1), 0.0);
            std::array<Vector, 3> temperature{Vector(n), Vector(n), Vector(n)};
            GridView grid{nx, ny, 1, view(dx), view(dy), view(dz)};
            Callbacks callbacks;
            ModelHControl2D control{};
            PhysicalHeatLedger ledger;

            RestartFixture2D() {
                control.max_iterations = 20;
                control.q_relative_tolerance = 1e-4;
                control.temperature_tolerance = 0.01;
                control.strict_energy_balance = false;
                control.warm_start = true;
                control.cancel = cancel;
                control.progress = progress;
                control.context = &callbacks;
                control.step_limit = 1.0;
                // Add an exact divergence-free interior stream-function swirl (discrete curl of psi)
                // so ILUT(fill_factor=3) stays approximate and GMRES(30) crosses the first Krylov restart.
                auto psi = [&](std::size_t i, std::size_t j) -> double {
                    if (i == 0 || i >= nx || j == 0 || j >= ny) return 0.0;
                    const double s = std::sin(3.141592653589793 * static_cast<double>(i) / static_cast<double>(nx))
                        * std::sin(3.141592653589793 * static_cast<double>(j) / static_cast<double>(ny));
                    return 0.015 * s * s;
                };
                for (std::size_t i = 0; i <= nx; ++i) {
                    for (std::size_t j = 0; j < ny; ++j) {
                        const double d = psi(i, j + 1) - psi(i, j);
                        ax[i * ny + j] += d;
                        bx[i * ny + j] -= d;
                    }
                }
                for (std::size_t i = 0; i < nx; ++i) {
                    for (std::size_t j = 0; j <= ny; ++j) {
                        const double d = -(psi(i + 1, j) - psi(i, j));
                        ay[i * (ny + 1) + j] += d;
                        by[i * (ny + 1) + j] -= d;
                    }
                }
                for (std::size_t i = 0; i < nx; ++i) {
                    for (std::size_t j = 0; j < ny; ++j) {
                        const std::size_t idx = i * ny + j;
                        const double xi = static_cast<double>(i) / static_cast<double>(nx - 1);
                        temperature[0][idx] = 380.0 - 40.0 * xi;
                        temperature[1][idx] = 300.0 + 40.0 * (1.0 - xi);
                        temperature[2][idx] = 340.0;
                    }
                }
            }
            TemperatureStateView fields() {
                return {{temperature[0].data(), n}, {temperature[1].data(), n}, {temperature[2].data(), n}};
            }
            ModelHFluid2D a() const { return {Fluid::air, view(ka), view(hva), view(ax), view(ay), {0, 380.0, {}, {}, {}}}; }
            ModelHFluid2D b() const { return {Fluid::water, view(kb), view(hvb), view(bx), view(by), {1, 300.0, {}, {}, {}}}; }
            std::unique_ptr<ModelHRun2D> start() {
                return std::make_unique<ModelHRun2D>(grid, a(), b(), view(ks), fields(), control, ArrayView<const double>{}, &ledger);
            }
            std::unique_ptr<ModelHRun2D> restore(const ModelHRunState2D& state) {
                return std::make_unique<ModelHRun2D>(grid, a(), b(), view(ks), fields(), control, state, ArrayView<const double>{}, &ledger);
            }
        };

        RestartFixture2D expected;
        auto ref_owner = expected.start();
        std::vector<std::size_t> step_calls_before, step_calls_after;
        while (ref_owner->phase() == ModelHPhase::active) {
            step_calls_before.push_back(expected.callbacks.calls);
            ref_owner->advance();
            step_calls_after.push_back(expected.callbacks.calls);
        }
        const auto reference = ref_owner->take_result();
        require(reference.stop == TemperatureStop::converged && reference.linear_steps.size() >= 2,
            "2D restart cancel-restore fixture did not converge in >= 2 steps");

        // Find a step >= 1 (so a prior complete snapshot exists) that crosses the first GMRES(30) cycle.
        const std::size_t restart_len = static_cast<std::size_t>(model_h_coupled::gmres_policy_2d().restart);
        std::size_t target_idx = reference.linear_steps.size();
        for (std::size_t idx = 1; idx < reference.linear_steps.size(); ++idx) {
            if (reference.linear_steps[idx].krylov_steps > restart_len) {
                target_idx = idx;
                break;
            }
        }
        if (target_idx == reference.linear_steps.size()) {
            // Check step 0 if later steps were warm-started under restart_len.
            if (reference.linear_steps[0].krylov_steps > restart_len) target_idx = 0;
        }
        require(target_idx < reference.linear_steps.size(),
            "2D restart cancel-restore fixture must have a step with krylov_steps > GMRES restart (30)");
        const std::size_t step_krylov = reference.linear_steps[target_idx].krylov_steps;
        const std::size_t step_calls = step_calls_after[target_idx] - step_calls_before[target_idx];
        // Within one Newton step: +1 = Newton start, +2 = GMRES cycle 0 (total_steps=0),
        // +3 = real GMRES restart (after first 30 Krylov steps), step_calls-1 = line-search trial,
        // step_calls = post-step check (after progress callback).
        require(step_calls >= 5, "expected >= 5 cancel checks on a restarting 2D GMRES step");
        const std::size_t newton_start_offset = 1;
        const std::size_t gmres_restart_offset = 3;
        const std::size_t line_search_offset = step_calls - 1;
        std::printf(
            "2D mid-step cancel cutpoints: step=%zu krylov_steps=%zu restart=%zu total_step_cancel_checks=%zu "
            "(newton_start=+%zu gmres_restart=+%zu line_search=+%zu)\n",
            target_idx + 1, step_krylov, restart_len, step_calls,
            newton_start_offset, gmres_restart_offset, line_search_offset);

        for (std::size_t offset : {newton_start_offset, gmres_restart_offset, line_search_offset}) {
            RestartFixture2D cancelled;
            auto owner = cancelled.start();
            for (std::size_t i = 0; i < target_idx; ++i) {
                owner->advance();
                require(owner->phase() == ModelHPhase::active, "expected active 2D run before target step");
            }
            const auto last_good = owner->snapshot();
            const std::size_t prog_before = cancelled.callbacks.progress.size();
            cancelled.callbacks.cancel_at = cancelled.callbacks.calls + offset;
            owner->advance();
            require(owner->phase() == ModelHPhase::cancelled, "expected cancelled 2D phase");
            require(cancelled.callbacks.progress.size() == prog_before,
                "mid-step cancel must fire before step completion progress callback");
            const auto cres = owner->take_result();
            require(cres.stop == TemperatureStop::cancelled
                && !cres.audit_available && !cres.physical_audit_available,
                "expected clean cancelled 2D stop without audit");

            RestartFixture2D resumed;
            auto restored = resumed.restore(last_good);
            while (restored->phase() == ModelHPhase::active) restored->advance();
            compare(restored->take_result(), reference);
            for (std::size_t f = 0; f < 3; ++f) {
                require(same_bytes(resumed.temperature[f], expected.temperature[f]),
                    "2D post-cancel restored temperature bytes differ");
                require(same_bytes(resumed.ledger.residual[f], expected.ledger.residual[f]),
                    "2D post-cancel restored ledger residual bytes differ");
                for (std::size_t face = 0; face < 6; ++face) {
                    require(same_bytes(resumed.ledger.advective_out[f][face], expected.ledger.advective_out[f][face])
                        && same_bytes(resumed.ledger.diffusive_out[f][face], expected.ledger.diffusive_out[f][face]),
                        "2D post-cancel restored boundary flux bytes differ");
                }
            }
        }
    }
}

void continuation_3d() {
    for (bool strict : {false, true}) for (bool warm : {false, true})
    for (std::size_t budget : {0U, 1U, 4U, 6U}) {
        Fixture<3> expected(strict, warm, budget);
        const auto reference = expected.solve();
        for (std::size_t cut = 0; cut <= std::min<std::size_t>(budget, 4U); ++cut) {
            Fixture<3> actual(strict, warm, budget);
            auto owner = actual.start();
            rejects<std::logic_error>([&] { owner->take_result(); });
            for (std::size_t i = 0; i < cut && owner->phase() == ModelHPhase::active; ++i) owner->advance();
            if (owner->phase() == ModelHPhase::active) {
                auto state = owner->snapshot();
                if (cut == 0) {
                    require(state.iteration.ilut_state == ModelHIlutState::unfactorized
                        && state.iteration.ilut_anchor_temperature[0].empty(),
                        "expected unfactorized state before step 1");
                } else {
                    require(state.iteration.ilut_state == ModelHIlutState::valid
                        && state.iteration.ilut_anchor_temperature[0].size() == actual.n,
                        "expected valid ILUT anchor after step 1");
                    if (cut >= 2) {
                        // Anchor stays at step-1 temperature, older than current temperature.
                        require(state.iteration.ilut_anchor_temperature != state.iteration.temperature,
                            "expected stale-but-valid ILUT anchor");
                    }
                }
                state.iteration.temperature[0][0] += 1.;
                require(state.iteration.temperature != owner->snapshot().iteration.temperature, "snapshot aliases live temperatures");
                state = owner->snapshot();
                owner.reset();
                for (auto& field : actual.temperature) std::fill(field.begin(), field.end(), -1.);
                owner = actual.restore(state);
                state.iteration.previous[0] += 1.;
                require(state.iteration.previous != owner->snapshot().iteration.previous, "restore borrows its saved fields");
            }
            while (owner->phase() == ModelHPhase::active) owner->advance();
            require(actual.temperature == expected.temperature, "resumed 3D temperature sequence differs");
            require(actual.callbacks.calls == expected.callbacks.calls
                && actual.callbacks.progress == expected.callbacks.progress, "resumed 3D callback sequence differs");
            require(actual.ledger.residual == expected.ledger.residual, "resumed 3D physical ledger differs");
            compare(owner->take_result(), reference);
            rejects<std::logic_error>([&] { owner->snapshot(); });
            rejects<std::logic_error>([&] { owner->take_result(); });
            owner->advance();
        }
    }

    // Verify a valid slow-step (>160 Krylov) needs_rebuild snapshot round-trips cleanly
    // and forces a fresh logical factorization with rebuild_reason == 2 (slow_prev).
    {
        Fixture<3> base(false, true, 5);
        auto owner = base.start();
        owner->advance();
        auto state = owner->snapshot();
        require(state.iteration.ilut_state == ModelHIlutState::valid && state.result.factorizations == 1,
            "expected valid anchor after first step");
        state.result.linear_steps[0].krylov_steps = 161;
        state.iteration.total_krylov_steps = state.result.total_krylov_steps = 161;
        state.iteration.max_step_krylov_steps = state.result.max_step_krylov_steps = 161;
        state.iteration.ilut_state = ModelHIlutState::needs_rebuild;
        for (auto& v : state.iteration.ilut_anchor_temperature) v.clear();
        owner.reset();
        owner = base.restore(state);
        const auto after_restore = owner->snapshot();
        require(after_restore.iteration.ilut_state == ModelHIlutState::needs_rebuild
            && after_restore.result.factorizations == 1,
            "needs_rebuild restore modified factorizations or state");
        owner->advance();
        while (owner->phase() == ModelHPhase::active) owner->advance();
        const auto res = owner->take_result();
        require(res.factorizations >= 2 && res.linear_steps.size() >= 2 && res.linear_steps[1].rebuild_reason == 2,
            "needs_rebuild state did not trigger fresh slow_prev factorization");
    }

    // Prescribed B with NaN in unused B mass faces must still solve cleanly (ignoring inactive B transport).
    {
        Fixture<3> expected(true, true, 15, true, false);
        expected.control.q_relative_tolerance = 1e-4;
        expected.control.temperature_tolerance = .01;
        const auto ref = expected.solve();
        require(ref.stop == TemperatureStop::converged, "3D prescribed-B baseline did not converge");

        Fixture<3> with_nan(true, true, 15, true, false);
        with_nan.control.q_relative_tolerance = 1e-4;
        with_nan.control.temperature_tolerance = .01;
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        std::fill(with_nan.bx.begin(), with_nan.bx.end(), qnan);
        std::fill(with_nan.by.begin(), with_nan.by.end(), qnan);
        std::fill(with_nan.bz.begin(), with_nan.bz.end(), qnan);
        const auto actual = with_nan.solve();
        compare(actual, ref);
        require(with_nan.temperature == expected.temperature, "prescribed-B solve depended on unused B mass faces");
    }

    // Prescribed B and explicit sources continuation.
    for (bool prescribed : {false, true}) {
        Fixture<3> expected(prescribed, true, 15, prescribed, !prescribed);
        expected.control.q_relative_tolerance = 1e-4;
        expected.control.temperature_tolerance = .01;
        const auto reference = expected.solve();
        require(reference.stop == TemperatureStop::converged, "3D prescribed/source fixture did not converge");
        Fixture<3> actual(prescribed, true, 15, prescribed, !prescribed);
        actual.control.q_relative_tolerance = 1e-4;
        actual.control.temperature_tolerance = .01;
        auto owner = actual.start();
        while (owner->phase() == ModelHPhase::active) {
            owner->advance();
            if (owner->phase() == ModelHPhase::active) {
                const auto saved = owner->snapshot();
                owner.reset();
                owner = actual.restore(saved);
            }
        }
        compare(owner->take_result(), reference);
        require(actual.temperature == expected.temperature, "3D source or prescribed continuation differs");
    }
}

void parallel_continuation() {
    for (std::size_t threads : {2U, 4U, 8U})
    for (bool prescribed : {false, true}) {
        Fixture<3> expected(prescribed, true, 5, prescribed, !prescribed);
        Fixture<3> actual(prescribed, true, 5, prescribed, !prescribed);
        actual.control.cpu_threads = threads;
        auto reference = expected.start(), parallel = actual.start();
        bool restored = false;
        while (reference->phase() == ModelHPhase::active) {
            reference->advance();
            parallel->advance();
            require(parallel->phase() == reference->phase(), "parallel 3D phase differs");
            require(actual.temperature == expected.temperature, "parallel 3D temperature differs");
            if (reference->phase() == ModelHPhase::active) {
                const auto a = parallel->snapshot(), b = reference->snapshot();
                require(a.iteration.ilut_state == b.iteration.ilut_state
                    && a.iteration.ilut_anchor_temperature == b.iteration.ilut_anchor_temperature
                    && a.iteration.previous == b.iteration.previous,
                    "parallel 3D anchor or previous state differs");
                if (!restored) {
                    parallel.reset();
                    actual.control.cpu_threads = 1;
                    parallel = actual.restore(a);
                    restored = true;
                }
            }
        }
        compare(parallel->take_result(), reference->take_result());
        require(actual.ledger.residual == expected.ledger.residual, "parallel 3D ledger differs");
        require(actual.callbacks.calls == expected.callbacks.calls
            && actual.callbacks.progress == expected.callbacks.progress, "parallel 3D callbacks differ");
    }
}

void invalid_states_2d() {
    Fixture<2> fixture(false, true, 10);
    auto owner = fixture.start();
    owner->advance();
    const auto saved = owner->snapshot();
    require(saved.iteration.ilut_state == ModelHIlutState::valid, "2D fixture did not capture valid ILUT anchor");
    for (int damage = 0; damage < 28; ++damage) {
        auto state = saved;
        switch (damage) {
        case 0: state.iteration.temperature[0].pop_back(); break;
        case 1: state.iteration.temperature[2][0] = std::numeric_limits<double>::infinity(); break;
        case 2: state.iteration.previous.pop_back(); break;
        case 3: state.iteration.previous_q = std::numeric_limits<double>::quiet_NaN(); break;
        case 4: state.iteration.have_q = false; break;
        case 5: state.result.iterations = 10; break;
        case 6: state.result.stop = TemperatureStop::converged; break;
        case 7: state.result.residual = -1.; break;
        case 8: state.iteration.ilut_state = static_cast<ModelHIlutState>(9); break;
        case 9: state.iteration.ilut_anchor_temperature[0].pop_back(); break;
        case 10: state.iteration.ilut_anchor_temperature[1][0] = std::numeric_limits<double>::quiet_NaN(); break;
        case 11: state.iteration.ilut_state = ModelHIlutState::needs_rebuild; break;
        case 12: state.iteration.factorizations = 0; state.result.factorizations = 0; break;
        case 13: ++state.iteration.total_krylov_steps; break;
        case 14: state.iteration.previous_q = 1e20; break;
        case 15: state.iteration.previous[0] += 1.; break;
        case 16: state.result.linear_steps[0].alpha = std::numeric_limits<double>::quiet_NaN(); break;
        case 17: state.result.linear_steps[0].alpha = 0.; break;
        case 18: state.result.linear_steps[0].alpha = 2.; break;
        case 19: state.result.linear_steps.pop_back(); break;
        case 20: ++state.result.linear_steps[0].krylov_steps; break;
        case 21: state.result.linear_steps[0].rebuilt = false; break;
        case 22:
            state.iteration.ilut_state = ModelHIlutState::needs_rebuild;
            for (auto& anchor : state.iteration.ilut_anchor_temperature) anchor.clear();
            break;
        case 23:  // krylov_steps > 1200 (2D cap) with matching totals
            state.result.linear_steps[0].krylov_steps = 1201;
            state.iteration.total_krylov_steps = state.result.total_krylov_steps = 1201;
            state.iteration.max_step_krylov_steps = state.result.max_step_krylov_steps = 1201;
            break;
        case 24:
            state.result.linear_steps[0].true_residual = 1.0;
            state.iteration.max_step_true_residual = state.result.max_step_true_residual = 1.0;
            break;
        case 25: state.result.linear_steps[0].alpha = 1e-20; break;
        case 26: state.result.linear_steps[0].factor_nnz = 0; break;
        case 27: state.result.last_a.pop_back(); break;
        }
        const auto original = fixture.temperature;
        rejects<std::invalid_argument>([&] { fixture.restore(state); });
        require(original == fixture.temperature, "invalid 2D state changed destination fields");
    }

    // Reused-factor 'none' step with krylov_steps == 300 is valid under 2D policy (300/360/1200),
    // while 301/none must be rejected (distinguishing 2D 300 cap from 3D 120 cap).
    {
        Fixture<2> f2(false, true, 10);
        auto o2 = f2.start();
        o2->advance();
        o2->advance();
        auto s2 = o2->snapshot();
        require(s2.result.linear_steps.size() == 2 && !s2.result.linear_steps[1].rebuilt,
            "expected 2D reused-factor step 2");
        const auto old_k1 = s2.result.linear_steps[1].krylov_steps;
        auto ok300 = s2;
        ok300.result.linear_steps[1].krylov_steps = 300;
        ok300.iteration.total_krylov_steps += (300 - old_k1);
        ok300.result.total_krylov_steps += (300 - old_k1);
        ok300.iteration.max_step_krylov_steps = ok300.result.max_step_krylov_steps = 300;
        (void)f2.restore(ok300);

        auto bad301 = s2;
        bad301.result.linear_steps[1].krylov_steps = 301;
        bad301.iteration.total_krylov_steps += (301 - old_k1);
        bad301.result.total_krylov_steps += (301 - old_k1);
        bad301.iteration.max_step_krylov_steps = bad301.result.max_step_krylov_steps = 301;
        rejects<std::invalid_argument>([&] { f2.restore(bad301); });
    }

    // Corrupted saved factor_nnz on valid 2D anchor must fail before first snapshot and before advance;
    // clean restore -> immediate snapshot -> step -> restore -> finish keeps factorizations == 1.
    {
        Fixture<2> bad_fix(false, true, 10);
        auto bad_state = saved;
        bad_state.result.linear_steps[0].factor_nnz += 1;
        auto restored = bad_fix.restore(bad_state);
        const auto before_t = bad_fix.temperature;
        rejects<std::invalid_argument>([&] { (void)restored->snapshot(); });
        rejects<std::invalid_argument>([&] { restored->advance(); });
        require(restored->phase() == ModelHPhase::failed && bad_fix.temperature == before_t,
            "2D anchor factor_nnz mismatch did not fail cleanly before stepping");
        rejects<std::logic_error>([&] { (void)restored->snapshot(); });

        Fixture<2> ok_fix(false, true, 10);
        auto r1 = ok_fix.restore(saved);
        const auto imm_snap = r1->snapshot();
        require(imm_snap.result.factorizations == 1 && imm_snap.result.linear_steps.size() == 1
            && imm_snap.result.linear_steps[0].factor_nnz == saved.result.linear_steps[0].factor_nnz,
            "2D immediate snapshot after clean anchor restore altered factorizations or factor_nnz");
        r1->advance();
        const auto step2 = r1->snapshot();
        require(step2.result.factorizations == 1 && step2.result.linear_steps.size() == 2
            && step2.result.linear_steps[0].factor_nnz == step2.result.linear_steps[1].factor_nnz,
            "2D clean anchor resume added logical factorization or changed factor_nnz");
        r1.reset();
        auto r2 = ok_fix.restore(step2);
        while (r2->phase() == ModelHPhase::active) r2->advance();
        require(r2->take_result().factorizations == 1, "2D second anchor resume added logical factorization");
    }

    // Cancellation at start, GMRES restart, line-search trial, and post-step with snapshot/restore.
    for (std::size_t cancel_at : {1U, 2U, 3U, 5U, 9U}) {
        Fixture<2> actual(false, true, 10), expected(false, true, 10);
        actual.callbacks.cancel_at = cancel_at;
        expected.callbacks.cancel_at = cancel_at;
        const auto reference = expected.solve();
        auto active = actual.start();
        while (active->phase() == ModelHPhase::active) {
            active->advance();
            if (active->phase() == ModelHPhase::active) {
                const auto state = active->snapshot();
                active.reset();
                active = actual.restore(state);
            }
        }
        require(active->phase() == ModelHPhase::cancelled, "cancelled 2D run remained active");
        const auto res = active->take_result();
        require(!res.audit_available && !res.physical_audit_available, "cancelled 2D run published audit");
        compare(res, reference);
        require(actual.temperature == expected.temperature && actual.callbacks.calls == expected.callbacks.calls,
            "2D resume changed cancellation timing");
        rejects<std::logic_error>([&] { active->snapshot(); });
    }

    // Progress callback re-entrancy guards.
    Fixture<2> observed(false, true, 3);
    struct Observer { ModelHRun2D* run = nullptr; std::size_t calls = 0; } observer;
    observed.control.cancel = nullptr;
    observed.control.context = &observer;
    observed.control.progress = [](void* context, std::size_t, std::size_t) {
        auto& observation = *static_cast<Observer*>(context);
        ++observation.calls;
        rejects<std::logic_error>([&] { observation.run->snapshot(); });
        rejects<std::logic_error>([&] { observation.run->advance(); });
    };
    auto observed_run = observed.start();
    observer.run = observed_run.get();
    while (observed_run->phase() == ModelHPhase::active) observed_run->advance();
    require(observer.calls == 3, "2D progress callback missed expected calls");
}

void invalid_states_3d() {
    Fixture<3> fixture(false, true, 10);
    auto owner = fixture.start();
    owner->advance();
    const auto saved = owner->snapshot();
    require(saved.iteration.ilut_state == ModelHIlutState::valid, "3D fixture did not capture valid ILUT anchor");
    for (int damage = 0; damage < 27; ++damage) {
        auto state = saved;
        switch (damage) {
        case 0: state.iteration.temperature[0].pop_back(); break;
        case 1: state.iteration.temperature[2][0] = std::numeric_limits<double>::infinity(); break;
        case 2: state.iteration.previous.pop_back(); break;
        case 3: state.iteration.previous_q = std::numeric_limits<double>::quiet_NaN(); break;
        case 4: state.iteration.have_q = false; break;
        case 5: state.result.iterations = 10; break;
        case 6: state.result.stop = TemperatureStop::converged; break;
        case 7: state.result.residual = -1.; break;
        case 8: state.iteration.ilut_state = static_cast<ModelHIlutState>(9); break;
        case 9: state.iteration.ilut_anchor_temperature[0].pop_back(); break;
        case 10: state.iteration.ilut_anchor_temperature[1][0] = std::numeric_limits<double>::quiet_NaN(); break;
        case 11: state.iteration.ilut_state = ModelHIlutState::needs_rebuild; break;  // anchor still non-empty
        case 12: state.iteration.factorizations = 0; state.result.factorizations = 0; break;  // valid requires >=1
        case 13: ++state.iteration.total_krylov_steps; break;  // disagrees with result
        case 14: state.iteration.previous_q = 1e20; break;  // finite previous_q disagrees with temperature
        case 15: state.iteration.previous[0] += 1.; break;  // finite previous disagrees with temperature
        case 16: state.result.linear_steps[0].alpha = std::numeric_limits<double>::quiet_NaN(); break;
        case 17: state.result.linear_steps[0].alpha = 0.; break;
        case 18: state.result.linear_steps[0].alpha = 2.; break;
        case 19: state.result.linear_steps.pop_back(); break;  // missing step row
        case 20: ++state.result.linear_steps[0].krylov_steps; break;  // disagrees with aggregate total
        case 21: state.result.linear_steps[0].rebuilt = false; break;  // disagrees with reason/factorizations
        case 22:  // forged needs_rebuild with cleared anchors after a non-slow step
            state.iteration.ilut_state = ModelHIlutState::needs_rebuild;
            for (auto& anchor : state.iteration.ilut_anchor_temperature) anchor.clear();
            break;
        case 23:  // krylov_steps > 500 with matching aggregate totals
            state.result.linear_steps[0].krylov_steps = 501;
            state.iteration.total_krylov_steps = state.result.total_krylov_steps = 501;
            state.iteration.max_step_krylov_steps = state.result.max_step_krylov_steps = 501;
            break;
        case 24:  // true_residual > 1e-8 with matching aggregate max
            state.result.linear_steps[0].true_residual = 1.0;
            state.iteration.max_step_true_residual = state.result.max_step_true_residual = 1.0;
            break;
        case 25:  // alpha not in allowed line-search halving sequence
            state.result.linear_steps[0].alpha = 1e-20;
            break;
        case 26:  // zero factor_nnz on a positive-krylov step
            state.result.linear_steps[0].factor_nnz = 0;
            break;
        }
        const auto original = fixture.temperature;
        rejects<std::invalid_argument>([&] { fixture.restore(state); });
        require(original == fixture.temperature, "invalid 3D state changed destination fields");
    }

    // Reused-factor 'none' step with krylov_steps > 120 (e.g. 161/none with needs_rebuild) must be rejected.
    {
        Fixture<3> f2(false, true, 10);
        auto o2 = f2.start();
        o2->advance();
        o2->advance();
        auto s2 = o2->snapshot();
        require(s2.result.linear_steps.size() == 2 && !s2.result.linear_steps[1].rebuilt,
            "expected reused-factor step 2");
        const auto old_k1 = s2.result.linear_steps[1].krylov_steps;
        const auto delta = std::size_t{161} - old_k1;
        s2.result.linear_steps[1].krylov_steps = 161;
        s2.iteration.total_krylov_steps += delta;
        s2.result.total_krylov_steps += delta;
        s2.iteration.max_step_krylov_steps = s2.result.max_step_krylov_steps = 161;
        s2.iteration.ilut_state = ModelHIlutState::needs_rebuild;
        for (auto& anchor : s2.iteration.ilut_anchor_temperature) anchor.clear();
        rejects<std::invalid_argument>([&] { f2.restore(s2); });
    }

    // Corrupted saved factor_nnz on a valid anchor must be rejected when rebuilding the anchor
    // before any new snapshot or step; clean chain shares the anchor across snapshot and advance with factorizations == 1.
    {
        Fixture<3> bad_fix(false, true, 10);
        auto bad_state = saved;
        bad_state.result.linear_steps[0].factor_nnz += 1;
        auto restored = bad_fix.restore(bad_state);
        const auto before_t = bad_fix.temperature;
        rejects<std::invalid_argument>([&] { (void)restored->snapshot(); });
        rejects<std::invalid_argument>([&] { restored->advance(); });
        require(restored->phase() == ModelHPhase::failed && bad_fix.temperature == before_t,
            "anchor factor_nnz mismatch did not fail cleanly before stepping");
        rejects<std::logic_error>([&] { (void)restored->snapshot(); });

        // Clean step-1 -> restore -> immediate snapshot -> step-2 -> restore -> finish keeps logical factorizations == 1.
        Fixture<3> ok_fix(false, true, 10);
        auto r1 = ok_fix.restore(saved);
        const auto imm_snap = r1->snapshot();
        require(imm_snap.result.factorizations == 1 && imm_snap.result.linear_steps.size() == 1
            && imm_snap.result.linear_steps[0].factor_nnz == saved.result.linear_steps[0].factor_nnz,
            "immediate snapshot after clean anchor restore altered factorizations or factor_nnz");
        r1->advance();
        const auto step2 = r1->snapshot();
        require(step2.result.factorizations == 1 && step2.result.linear_steps.size() == 2
            && step2.result.linear_steps[0].factor_nnz == step2.result.linear_steps[1].factor_nnz,
            "clean anchor resume added logical factorization or changed factor_nnz");
        r1.reset();
        auto r2 = ok_fix.restore(step2);
        while (r2->phase() == ModelHPhase::active) r2->advance();
        require(r2->take_result().factorizations == 1, "second anchor resume added logical factorization");
    }

    // Cancellation at start, GMRES restart, line-search trial, and post-step.
    for (std::size_t cancel_at : {1U, 2U, 3U, 5U, 9U}) {
        Fixture<3> actual(false, true, 10), expected(false, true, 10);
        actual.callbacks.cancel_at = cancel_at;
        expected.callbacks.cancel_at = cancel_at;
        actual.control.cpu_threads = 4;
        const auto reference = expected.solve();
        auto active = actual.start();
        while (active->phase() == ModelHPhase::active) {
            active->advance();
            if (active->phase() == ModelHPhase::active) {
                const auto state = active->snapshot();
                active.reset();
                active = actual.restore(state);
            }
        }
        require(active->phase() == ModelHPhase::cancelled, "cancelled 3D run remained active");
        const auto res = active->take_result();
        require(!res.audit_available && !res.physical_audit_available, "cancelled 3D run published audit");
        compare(res, reference);
        require(actual.temperature == expected.temperature && actual.callbacks.calls == expected.callbacks.calls,
            "3D resume changed cancellation timing");
        rejects<std::logic_error>([&] { active->snapshot(); });
    }

    // Progress callback re-entrancy guards.
    Fixture<3> observed(false, true, 3);
    struct Observer { ModelHRun3D* run = nullptr; std::size_t calls = 0; } observer;
    observed.control.cancel = nullptr;
    observed.control.context = &observer;
    observed.control.progress = [](void* context, std::size_t, std::size_t) {
        auto& observation = *static_cast<Observer*>(context);
        ++observation.calls;
        rejects<std::logic_error>([&] { observation.run->snapshot(); });
        rejects<std::logic_error>([&] { observation.run->advance(); });
    };
    auto observed_run = observed.start();
    observer.run = observed_run.get();
    while (observed_run->phase() == ModelHPhase::active) observed_run->advance();
    require(observer.calls == 3, "3D progress callback missed expected calls");

    // Failed run (incompatible zero solid row with source) locks failed phase.
    Fixture<3> failing(false, true, 5, false, true);
    std::fill(failing.ks.begin(), failing.ks.end(), 0.);
    std::fill(failing.hv.begin(), failing.hv.end(), 0.);
    auto broken = failing.start();
    rejects<std::domain_error>([&] { broken->advance(); });
    require(broken->phase() == ModelHPhase::failed, "failed 3D run remained active");
    rejects<std::logic_error>([&] { broken->snapshot(); });
    rejects<std::logic_error>([&] { broken->advance(); });
}

// Verify exact J_SOU = -dr/dT row-by-row via directional finite differences across
// z-neighbors, minmod branches (left/right/opposite/zero/kink), strict inlet Fourier,
// outlet slope, partial opening, profile, known/unknown inflow, prescribed B, and sources.
void exact_jacobian_and_branches() {
    using namespace model_h_coupled;
    // Non-uniform 4x3x3 grid hits interior minmod, strict boundary, and z-neighbors.
    Vector dx{.01, .02, .015, .025}, dy{.012, .018, .014}, dz{.01, .02, .03};
    constexpr std::size_t nx = 4, ny = 3, nz = 3, n = nx * ny * nz;
    GridView g{nx, ny, nz, view(dx), view(dy), view(dz)};

    for (bool strict : {false, true})
    for (bool prescribed : {false, true}) {
        if (prescribed && !strict) continue;
        Vector ka(n, .08), kb(n, .12), ks(n, .5), hva(n, 200.), hvb(n, 150.);
        Vector sa(n, 0.), sb(n, 0.), ss(n, 0.);
        // Zero-conductivity neighbor on inlet boundary cell tests kn==0 branch.
        ka[ny * nz] = 0.;
        sa[0] = 5.; ss[1] = -3.;
        Vector ax((nx + 1) * ny * nz, .004), ay(nx * (ny + 1) * nz, -.001), az(nx * ny * (nz + 1), .002);
        Vector bx((nx + 1) * ny * nz, -.003), by(nx * (ny + 1) * nz, .002), bz(nx * ny * (nz + 1), -.005);
        // Zero-flux interior face.
        ax[1 * ny * nz + 1] = 0.;
        // Unknown inflow on non-inlet boundary face (y+ with inward negative flux on side A).
        ay[0 * (ny + 1) * nz + ny * nz + 0] = -0.0015;
        // Partial opening and non-uniform inlet profile on x- (A) and z+ (B).
        Vector prof_a(ny * nz), open_a(ny * nz), prof_b(nx * ny), open_b(nx * ny);
        for (std::size_t p = 0; p < ny * nz; ++p) {
            prof_a[p] = 350. + 2. * static_cast<double>(p);
            open_a[p] = (p == 0) ? 0. : (p % 2 == 0 ? 0.5 : 1.0);
        }
        for (std::size_t p = 0; p < nx * ny; ++p) {
            prof_b[p] = 300. + 1.5 * static_cast<double>(p);
            open_b[p] = (p % 3 == 0) ? 0.4 : 1.0;
        }
        TemperatureBoundary bca{0, 350., view(prof_a), view(open_a), {}};
        TemperatureBoundary bcb{5, 300., view(prof_b), view(open_b), {}};

        CoupledSideView side_a;
        side_a.fluid = Fluid::air;
        side_a.cp = &model_h_coefficients(Fluid::air);
        side_a.conductivity = view(ka); side_a.hv = view(hva); side_a.source = view(sa);
        side_a.mass = {view(ax), view(ay), view(az)}; side_a.boundary = bca;
        side_a.second_order = true; side_a.strict_boundary = strict; side_a.solved = true;

        CoupledSideView side_b;
        side_b.fluid = Fluid::water;
        side_b.cp = prescribed ? nullptr : &model_h_coefficients(Fluid::water);
        side_b.conductivity = view(kb); side_b.hv = view(hvb); side_b.source = view(sb);
        side_b.mass = {view(bx), view(by), view(bz)}; side_b.boundary = bcb;
        // Mix B-FOU advection with strict inlet conduction on strict mode.
        side_b.second_order = !strict; side_b.strict_boundary = strict; side_b.solved = !prescribed;

        Vector fixed_b(n, 320.);
        GmresPolicy policy;
        CoupledModelHSystem sys(g, side_a, side_b, view(ks), view(ss),
            prescribed ? view(fixed_b) : ArrayView<const double>{}, policy);

        // Smooth interior state avoiding minmod kinks for central-difference verification.
        Vector ta(n), tb(n), ts(n);
        for (std::size_t i = 0; i < nx; ++i)
            for (std::size_t j = 0; j < ny; ++j)
                for (std::size_t k = 0; k < nz; ++k) {
                    const std::size_t p = (i * ny + j) * nz + k;
                    ta[p] = 340. - 3.1 * i - 0.7 * i * i + 1.3 * j + 0.4 * j * j - 0.9 * k + 0.25 * k * k;
                    tb[p] = prescribed ? fixed_b[p] : (305. + 1.8 * i + 0.3 * i * i - 0.5 * j + 1.1 * k + 0.35 * k * k);
                    ts[p] = 322. - 0.8 * i + 0.6 * j + 0.4 * k;
                }
        TemperatureStateView state{{ta.data(), n}, {tb.data(), n}, {ts.data(), n}};
        const auto base_ledger = sys.evaluate_ledger(state);
        const Eigen::VectorXd r0 = sys.pack_residual(base_ledger);
        sys.assemble_exact_jacobian(state);

        // Directional finite difference: J * v == -(r(T + h*v) - r(T - h*v)) / (2*h).
        Eigen::VectorXd dir(sys.dof());
        for (int d = 0; d < sys.dof(); ++d) dir[d] = std::sin(0.37 * (d + 1)) + 0.5 * std::cos(0.19 * (d + 1));
        const double eps = 1e-5;
        auto eval_at = [&](double h) {
            Vector ta2 = ta, tb2 = tb, ts2 = ts;
            for (std::size_t p = 0; p < n; ++p) {
                ta2[p] += h * dir[sys.dof_index(p, 0)];
                if (!prescribed) tb2[p] += h * dir[sys.dof_index(p, 1)];
                ts2[p] += h * dir[sys.dof_index(p, 2)];
            }
            TemperatureStateView sv{{ta2.data(), n}, {tb2.data(), n}, {ts2.data(), n}};
            return sys.pack_residual(sys.evaluate_ledger(sv));
        };
        const Eigen::VectorXd jv_exact = sys.active_jacobian() * dir;
        const Eigen::VectorXd jv_fd = -(eval_at(eps) - eval_at(-eps)) / (2. * eps);
        const double rel_err = (jv_exact - jv_fd).norm() / std::max(jv_fd.norm(), 1.0);
        require(rel_err < 1e-8, "exact J_SOU directional derivative disagreed with finite difference");
        for (Eigen::Index row = 0; row < sys.dof(); ++row) {
            const double row_scale = std::max({std::abs(jv_fd[row]), std::abs(jv_exact[row]), 1.0});
            require(std::abs(jv_exact[row] - jv_fd[row]) <= 1e-7 * row_scale,
                "exact J_SOU row directional derivative disagreed with finite difference");
        }
    }

    // Equal-magnitude minmod kink one-sided directional derivative check on 3x1x2 uniform grid.
    {
        Vector dx3{.1, .1, .1}, dy1{.1}, dz2{.1, .1};
        GridView g3{3, 1, 2, view(dx3), view(dy1), view(dz2)};
        Vector zero6(6, 0.), hv6(6, 0.), mx(8, 1.), my(12, 0.), mz(9, 0.);
        CoupledSideView sa, sb;
        sa.fluid = Fluid::air; sa.cp = &model_h_coefficients(Fluid::air);
        sa.conductivity = view(zero6); sa.hv = view(hv6); sa.mass = {view(mx), view(my), view(mz)};
        sa.boundary = {0, 300., {}, {}, {}}; sa.second_order = true; sa.strict_boundary = false; sa.solved = true;
        sb.fluid = Fluid::water; sb.cp = &model_h_coefficients(Fluid::water);
        sb.conductivity = view(zero6); sb.hv = view(hv6); sb.mass = {view(mx), view(my), view(mz)};
        sb.boundary = {0, 300., {}, {}, {}}; sb.second_order = false; sb.strict_boundary = false; sb.solved = true;
        CoupledModelHSystem sys(g3, sa, sb, view(zero6), {}, {}, GmresPolicy{});
        // T_a along x = (300, 310, 320): equal-magnitude slopes a == b == 100 K/m.
        // Perturbing T_0 by +h makes |a| < |b|, keeping left-slope branch active.
        Vector ta{300., 300., 310., 310., 320., 320.}, tb(6, 300.), ts(6, 300.);
        TemperatureStateView st{{ta.data(), 6}, {tb.data(), 6}, {ts.data(), 6}};
        const auto r0 = sys.pack_residual(sys.evaluate_ledger(st));
        sys.assemble_exact_jacobian(st);
        Eigen::VectorXd e0 = Eigen::VectorXd::Zero(sys.dof());
        e0[sys.dof_index(0, 0)] = 1.;
        const double h = 1e-6;
        Vector ta_p = ta; ta_p[0] += h;
        const auto rp = sys.pack_residual(sys.evaluate_ledger({{ta_p.data(), 6}, {tb.data(), 6}, {ts.data(), 6}}));
        const Eigen::VectorXd jv = sys.active_jacobian() * e0;
        const Eigen::VectorXd fd = -(rp - r0) / h;
        require((jv - fd).norm() / std::max(fd.norm(), 1.) < 1e-7,
                "minmod equal-magnitude kink one-sided derivative failed");
    }

    // Zero-FOU-row vs nonzero-SOU-row check: K=0, hv=0, only unknown inflow on a cell.
    // J_FOU row is zero (omits unknown-inflow negative diagonal), J_SOU row is nonzero.
    {
        Vector dx1{.1}, dy1{.1}, dz2{.1, .1};
        GridView g1{1, 1, 2, view(dx1), view(dy1), view(dz2)};
        Vector zero2(2, 0.), mx(4, 0.), my(4, 0.), mz(3, 0.);
        mx[0] = 0.01; mx[1] = 0.01;  // x- unknown inflow for direction=1 (declared inlet is x+)
        CoupledSideView sa, sb;
        sa.fluid = Fluid::air; sa.cp = &model_h_coefficients(Fluid::air);
        sa.conductivity = view(zero2); sa.hv = view(zero2); sa.mass = {view(mx), view(my), view(mz)};
        sa.boundary = {1, 300., {}, {}, {}}; sa.second_order = false; sa.strict_boundary = true; sa.solved = true;
        sb.fluid = Fluid::water; sb.cp = &model_h_coefficients(Fluid::water);
        sb.conductivity = view(zero2); sb.hv = view(zero2); sb.mass = {view(mx), view(my), view(mz)};
        sb.boundary = {1, 300., {}, {}, {}}; sb.second_order = false; sb.strict_boundary = true; sb.solved = true;
        CoupledModelHSystem sys(g1, sa, sb, view(zero2), {}, {}, GmresPolicy{});
        Vector ta{320., 320.}, tb{310., 310.}, ts{315., 315.};
        TemperatureStateView st{{ta.data(), 2}, {tb.data(), 2}, {ts.data(), 2}};
        const auto ledger = sys.evaluate_ledger(st);
        const auto r = sys.pack_residual(ledger);
        std::size_t facts = 0;
        // Must NOT throw IncompleteLUT NumericalIssue or falsely reject J_FOU zero row.
        const auto out = sys.solve_newton_direction(st, r, facts, [] { return false; });
        require(facts == 1 && out.true_residual <= 1e-8 && out.delta.allFinite(),
                "zero-FOU-row with nonzero exact J_SOU row failed");
    }
}

// Verify GMRES true residual on unscaled system, scaling counterexample, old-factor finite
// stall rebuild (r3 fix b), fresh/post-rebuild failure, non-finite immediate failure, and cap.
void gmres_contracts() {
    using namespace model_h_coupled;
    GmresPolicy policy;
    policy.restart = 20;
    policy.max_krylov = 250;
    policy.mid_rebuild_krylov = 120;
    policy.true_residual_limit = 1e-8;

    // 1. Zero RHS -> zero delta in 0 steps.
    {
        const Eigen::VectorXd rhs = Eigen::VectorXd::Zero(4);
        int rebuilds = 0;
        const auto out = solve_coupled_gmres(
            rhs, policy, false,
            [](const Eigen::VectorXd& x) { return x; },
            [](const Eigen::VectorXd& v) { return v; },
            [&] { ++rebuilds; },
            [] { return false; });
        require(out.krylov_steps == 0 && out.delta.norm() == 0. && rebuilds == 0, "zero RHS contract failed");
    }

    // 2. Scaling counterexample: J = diag(1, 1e8), r = (2, 1).
    // delta = (2, 0) has scaled residual ~5e-9, but original unscaled residual is 1/sqrt(5) ~= 0.447.
    // Right-preconditioned GMRES on the original unscaled system must reject a broken
    // preconditioner that only drives the scaled residual below 1e-8 and converge to <= 1e-8 unscaled.
    {
        Eigen::Vector2d diag(1., 1e8), rhs(2., 1.);
        Eigen::Vector2d false_delta(2., 0.);
        const double scaled_rel = ((rhs - diag.cwiseProduct(false_delta)).cwiseQuotient(diag)).norm()
            / (rhs.cwiseQuotient(diag)).norm();
        const double orig_rel = (rhs - diag.cwiseProduct(false_delta)).norm() / rhs.norm();
        require(scaled_rel < 1e-8 && orig_rel > 0.4, "scaling counterexample setup failed");
        rejects<std::domain_error>([&] {
            (void)solve_coupled_gmres(
                rhs, policy, false,
                [&](const Eigen::VectorXd& x) { return diag.cwiseProduct(x); },
                [](const Eigen::VectorXd& v) { return Eigen::Vector2d(v[0], 0.); },
                [] {},
                [] { return false; });
        });
        const auto out = solve_coupled_gmres(
            rhs, policy, false,
            [&](const Eigen::VectorXd& x) { return diag.cwiseProduct(x); },
            [&](const Eigen::VectorXd& v) { return v.cwiseQuotient(diag); },
            [] {},
            [] { return false; });
        require((rhs - diag.cwiseProduct(out.delta)).norm() / rhs.norm() <= 1e-8,
                "GMRES failed original-system true residual on scaling counterexample");
    }

    // 3. Plan r3 fix (b): J = I_21, r = e_1; old right preconditioner cyclically shifts basis
    // (e_k -> e_{k+1}), so one GMRES(20) cycle has true residual == 1 (finite stall).
    // Rebuilding once to identity preconditioner succeeds in 1 more step (total 21 <= 250).
    {
        constexpr int n = 21;
        Eigen::VectorXd rhs = Eigen::VectorXd::Zero(n);
        rhs[0] = 1.;
        bool rebuilt = false;
        const auto out = solve_coupled_gmres(
            rhs, policy, /*factor_is_reused=*/true,
            [](const Eigen::VectorXd& x) { return x; },
            [&](const Eigen::VectorXd& v) {
                if (rebuilt) return v;
                Eigen::VectorXd shifted(n);
                for (int i = 0; i < n; ++i) shifted[(i + 1) % n] = v[i];
                return shifted;
            },
            [&] { rebuilt = true; },
            [] { return false; });
        require(rebuilt && out.rebuilt_in_step && out.rebuild_reason == 4
            && out.krylov_steps == 21 && out.true_residual <= 1e-8
            && (out.delta - rhs).norm() <= 1e-12,
            "old-factor finite stall did not rebuild once and recover");
    }

    // 4. Fresh factor finite stall throws std::domain_error with diagnostic context and zero rebuilds.
    {
        constexpr int n = 21;
        Eigen::VectorXd rhs = Eigen::VectorXd::Zero(n);
        rhs[0] = 1.;
        int rebuilds = 0;
        std::string msg;
        try {
            (void)solve_coupled_gmres(
                rhs, policy, /*factor_is_reused=*/false,
                [](const Eigen::VectorXd& x) { return x; },
                [&](const Eigen::VectorXd& v) {
                    Eigen::VectorXd shifted(n);
                    for (int i = 0; i < n; ++i) shifted[(i + 1) % n] = v[i];
                    return shifted;
                },
                [&] { ++rebuilds; },
                [] { return false; },
                GmresDiagnosticContext{"model_h_2d", 3});
        } catch (const std::domain_error& e) {
            msg = e.what();
        }
        require(rebuilds == 0, "fresh factor stall unexpectedly rebuilt");
        require(msg.find("coupled model-h linear true residual stagnated") != std::string::npos
                && msg.find("level=model_h_2d") != std::string::npos
                && msg.find("newton_step=3") != std::string::npos
                && msg.find("krylov_steps=") != std::string::npos
                && msg.find("true_residual=") != std::string::npos
                && msg.find("limit=") != std::string::npos,
                "stagnation diagnostic message missed required fields");
    }

    // 5. Post-rebuild stagnation still throws std::domain_error.
    {
        constexpr int n = 21;
        Eigen::VectorXd rhs = Eigen::VectorXd::Zero(n);
        rhs[0] = 1.;
        int rebuilds = 0;
        rejects<std::domain_error>([&] {
            (void)solve_coupled_gmres(
                rhs, policy, /*factor_is_reused=*/true,
                [](const Eigen::VectorXd& x) { return x; },
                [&](const Eigen::VectorXd& v) {
                    Eigen::VectorXd shifted(n);
                    for (int i = 0; i < n; ++i) shifted[(i + 1) % n] = v[i];
                    return shifted;
                },
                [&] { ++rebuilds; },
                [] { return false; });
        });
        require(rebuilds == 1, "post-rebuild stagnation did not rebuild exactly once before failing");
    }

    // 6. Non-finite back-substitution on EITHER fresh or reused factor fails at once (0 rebuilds).
    for (bool reused : {false, true}) {
        Eigen::VectorXd rhs = Eigen::VectorXd::Ones(4);
        int rebuilds = 0;
        rejects<std::domain_error>([&] {
            (void)solve_coupled_gmres(
                rhs, policy, reused,
                [](const Eigen::VectorXd& x) { return x; },
                [](const Eigen::VectorXd&) {
                    return Eigen::VectorXd::Constant(4, std::numeric_limits<double>::quiet_NaN());
                },
                [&] { ++rebuilds; },
                [] { return false; });
        });
        require(rebuilds == 0, "non-finite preconditioner solve triggered a rebuild");
    }

    // 6b. Overflow in GMRES upper-Hessenberg back-substitution (J=I, r=1e200, reused P^-1=1e-200*I)
    // must throw std::domain_error immediately with zero rebuilds.
    {
        Eigen::VectorXd rhs = Eigen::VectorXd::Zero(4);
        rhs[0] = 1e200;
        bool rebuilt = false;
        int rebuilds = 0;
        rejects<std::domain_error>([&] {
            (void)solve_coupled_gmres(
                rhs, policy, true,
                [](const Eigen::VectorXd& x) { return x; },
                [&](const Eigen::VectorXd& v) -> Eigen::VectorXd {
                    return rebuilt ? v : (1e-200 * v);
                },
                [&] { rebuilt = true; ++rebuilds; },
                [] { return false; });
        });
        require(rebuilds == 0, "non-finite GMRES back-substitution overflow triggered a rebuild");
    }

    // 6c. Overflow in true-residual ratio next_norm / rhs_norm on a fixed 3-row linear operator
    // (both next_norm and rhs_norm finite, quotient +inf) must throw std::domain_error with 0 rebuilds.
    {
        const double h = std::ldexp(1.0, -650);
        const double d = std::ldexp(1.0, -725);
        const double g = std::ldexp(1.25, 800);
        Eigen::Vector3d rhs(1.002 * h, 0.0, 0.0);
        bool rebuilt = false;
        int rebuilds = 0;
        rejects<std::domain_error>([&] {
            (void)solve_coupled_gmres(
                rhs, policy, true,
                [&](const Eigen::VectorXd& x) -> Eigen::VectorXd {
                    Eigen::Vector3d y;
                    y[0] = h * x[0];
                    y[1] = 1.5 * g * x[1] - g * x[2];
                    y[2] = -d * x[0] + d * x[1];
                    return y;
                },
                [&](const Eigen::VectorXd& v) -> Eigen::VectorXd {
                    if (rebuilt) return v;
                    Eigen::Vector3d z;
                    z[0] = v[0];
                    z[1] = v[0] + v[1];
                    z[2] = 1.5 * v[0] + v[2];
                    return z;
                },
                [&] { rebuilt = true; ++rebuilds; },
                [] { return false; });
        });
        require(rebuilds == 0, "non-finite GMRES true-residual ratio overflow triggered a rebuild");
    }

    // 7. Cumulative Krylov cap exhaustion throws std::domain_error with level, step, and true residual.
    {
        GmresPolicy small = policy;
        small.restart = 1;
        small.max_krylov = 4;
        Eigen::Vector3d diag(1., 10., 100.), rhs(1., 1., 1.);
        std::string msg;
        try {
            (void)solve_coupled_gmres(
                rhs, small, false,
                [&](const Eigen::VectorXd& x) { return diag.cwiseProduct(x); },
                [](const Eigen::VectorXd& v) { return v; },
                [] {},
                [] { return false; },
                GmresDiagnosticContext{"model_h_2d", 2});
        } catch (const std::domain_error& e) {
            msg = e.what();
        }
        require(msg.find("coupled model-h linear residual exceeded its limit") != std::string::npos
                && msg.find("level=model_h_2d") != std::string::npos
                && msg.find("newton_step=2") != std::string::npos
                && msg.find("krylov_steps=4/4") != std::string::npos
                && msg.find("true_residual=") != std::string::npos
                && msg.find("limit=1.000000e-08") != std::string::npos,
                "cap exhaustion diagnostic message missed required fields");
        const auto outer_msg = model_h_common::rewrite_coupled_model_h_level(msg, "outer_thermal", 3);
        require(outer_msg.find("level=outer_thermal, outer_index=3, newton_step=2") != std::string::npos,
                "full-2D outer_thermal error rewrite missed stage or outer_index");
        const auto fine_msg = model_h_common::rewrite_coupled_model_h_level(msg, "refined_thermal", 5);
        require(fine_msg.find("level=refined_thermal, outer_index=5, newton_step=2") != std::string::npos,
                "full-2D refined_thermal error rewrite missed stage or outer_index");
    }
}
}  // namespace

int main() try {
    continuation_2d();
    continuation_3d();
    parallel_continuation();
    invalid_states_2d();
    invalid_states_3d();
    exact_jacobian_and_branches();
    gmres_contracts();
    std::puts("model-h runs: exact continuation, anchor states, Jacobian branches and GMRES contracts passed");
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "model_h_run_smoke failed: %s\n", error.what());
    return 1;
}
