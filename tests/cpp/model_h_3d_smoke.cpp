#include "tpmshx/model_h_3d.hpp"
#include "tpmshx/conservative_energy.hpp"
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template <class Error, class Action>
void require_throws(Action action, const char* message) {
    bool caught = false;
    try {
        action();
    } catch (const Error&) {
        caught = true;
    }
    if (!caught) throw std::runtime_error(message);
}
}  // namespace

int main() {
    using namespace tpmshx;

    // 1. Existing compatible two-cell zero-flow/zero-K short-budget fixture.
    // The 3x3 exchange block has a constant-temperature nullspace; RHS is compatible.
    {
        double dx[]{1}, dy[]{1}, dz[]{.5, .5}, zero[]{0, 0}, hv[]{2, 2};
        double mx[]{0, 0, 0, 0}, my[]{0, 0, 0, 0}, mz[]{0, 0, 0};
        double ta[]{350, 350}, tb[]{300, 300}, ts[]{325, 325};
        const GridView grid{1, 1, 2, {dx, 1}, {dy, 1}, {dz, 2}};
        const ModelHFluid3D a{Fluid::air, {zero, 2}, {hv, 2}, {mx, 4}, {my, 4}, {mz, 3}, {0, 350}};
        const ModelHFluid3D b{Fluid::water, {zero, 2}, {hv, 2}, {mx, 4}, {my, 4}, {mz, 3}, {1, 300}};
        ModelHControl3D control{};
        control.max_iterations = 1;
        control.q_relative_tolerance = 1e-4;
        control.warm_start = true;
        const auto result = solve_model_h_3d(grid, a, b, {zero, 2}, {}, {{ta, 2}, {tb, 2}, {ts, 2}}, control);
        require(result.stop == TemperatureStop::budget_exhausted && result.iterations == 1
                && result.audit_available && result.audit.boundary_complete
                && std::abs(result.audit.telescoping_error) <= 1e-11,
                "3D compatible isolated two-cell short-budget contract failed");
        for (int p = 0; p < 2; ++p) {
            require(std::isfinite(ta[p]) && std::isfinite(tb[p]) && std::isfinite(ts[p])
                    && std::abs(ta[p] - ts[p]) < 1e-10 && std::abs(tb[p] - ts[p]) < 1e-10,
                    "3D compatible isolated two-cell equilibrium failed");
        }
    }

    // 2. Plan r3 fix (a): 1x1x2 isolated-source fixture locks BOTH zero-budget return
    // and positive-budget incompatibility rejection in ordinary and strict modes.
    for (bool strict : {false, true}) {
        double dx[]{1}, dy[]{1}, dz[]{.5, .5}, zero[]{0, 0}, hv[]{2, 2};
        double mx[]{0, 0, 0, 0}, my[]{0, 0, 0, 0}, mz[]{0, 0, 0};
        double src_a[]{2., 2.};  // 2 W/m3 * 0.5 m3 = +1 W per cell on side A.
        double ta[]{350, 350}, tb[]{300, 300}, ts[]{325, 325};
        const GridView grid{1, 1, 2, {dx, 1}, {dy, 1}, {dz, 2}};
        const ModelHFluid3D a{Fluid::air, {zero, 2}, {hv, 2}, {mx, 4}, {my, 4}, {mz, 3}, {0, 350}, {src_a, 2}};
        const ModelHFluid3D b{Fluid::water, {zero, 2}, {hv, 2}, {mx, 4}, {my, 4}, {mz, 3}, {1, 300}};

        ModelHControl3D zero_ctrl{};
        zero_ctrl.max_iterations = 0;
        zero_ctrl.q_relative_tolerance = 1e-4;
        zero_ctrl.warm_start = true;
        zero_ctrl.strict_energy_balance = strict;
        PhysicalHeatLedger ledger;
        const auto zero_res = solve_model_h_3d(
            grid, a, b, {zero, 2}, {}, {{ta, 2}, {tb, 2}, {ts, 2}}, zero_ctrl, {}, &ledger);
        require(zero_res.stop == TemperatureStop::budget_exhausted && zero_res.iterations == 0
                && std::isnan(zero_res.q_b),
                "native zero budget with isolated source did not return stop=1, iterations=0, q_b=NaN");
        if (strict) require(!zero_res.physical_audit_available, "zero-budget strict call published physical audit");
        for (int p = 0; p < 2; ++p) {
            require(ta[p] == 350. && tb[p] == 300. && ts[p] == 325.,
                    "native zero budget mutated warm-start fields");
        }

        ModelHControl3D pos_ctrl = zero_ctrl;
        pos_ctrl.max_iterations = 1;
        require_throws<std::domain_error>([&] {
            solve_model_h_3d(grid, a, b, {zero, 2}, {}, {{ta, 2}, {tb, 2}, {ts, 2}}, pos_ctrl, {}, &ledger);
        }, "positive budget with incompatible isolated +1 W source did not fail");

        // Tiny incompatible net source (1e-8 W per cell) must also trip the physical consistency gate.
        double tiny_src[]{2e-8, 2e-8};
        const ModelHFluid3D a_tiny{Fluid::air, {zero, 2}, {hv, 2}, {mx, 4}, {my, 4}, {mz, 3}, {0, 350}, {tiny_src, 2}};
        require_throws<std::domain_error>([&] {
            solve_model_h_3d(grid, a_tiny, b, {zero, 2}, {}, {{ta, 2}, {tb, 2}, {ts, 2}}, pos_ctrl, {}, &ledger);
        }, "positive budget with tiny incompatible 1e-8 W isolated source did not fail");

        // Balanced compatible source (+1 W on A, -1 W on B, net 0) and small non-zero net within 1e-12 gate succeed.
        for (double eps_net : {0., 1e-14}) {
            double bal_a[]{2., 2.}, bal_b[]{-2., -2. + eps_net};
            const ModelHFluid3D a_bal{Fluid::air, {zero, 2}, {hv, 2}, {mx, 4}, {my, 4}, {mz, 3}, {0, 350}, {bal_a, 2}};
            const ModelHFluid3D b_bal{Fluid::water, {zero, 2}, {hv, 2}, {mx, 4}, {my, 4}, {mz, 3}, {1, 300}, {bal_b, 2}};
            ta[0] = ta[1] = 350.; tb[0] = tb[1] = 300.; ts[0] = ts[1] = 325.;
            const auto bal_res = solve_model_h_3d(
                grid, a_bal, b_bal, {zero, 2}, {}, {{ta, 2}, {tb, 2}, {ts, 2}}, pos_ctrl, {}, &ledger);
            require(bal_res.iterations == 1 && std::isfinite(ta[0]) && std::isfinite(tb[0]) && std::isfinite(ts[0]),
                    "balanced compatible isolated source failed");
        }
    }

    // 2b. Exact-J zero row check runs before unknown-inflow early exit, after native zero budget.
    {
        double dx[]{1.}, dy[]{1.}, dz[]{.5, .5};
        double zero[]{0., 0.};
        double mx[4]{}, my[4]{}, mz[3]{};
        // Non-inlet inflow on cell 1 (z+ exterior face has negative mass on A, whose inlet is x-).
        double mz_inflow[3]{0., 0., -1e-6};
        // Solid source 5e-13 W on cell 0 (below 1e-12 W component net-source tolerance, but zero exact-J row with RHS != 0).
        double ss_inconsistent[]{1e-12, 0.};
        const GridView grid{1, 1, 2, {dx, 1}, {dy, 1}, {dz, 2}};
        const ModelHFluid3D a_no_inflow{Fluid::air, {zero, 2}, {zero, 2}, {mx, 4}, {my, 4}, {mz, 3}, {0, 350}};
        const ModelHFluid3D a_inflow{Fluid::air, {zero, 2}, {zero, 2}, {mx, 4}, {my, 4}, {mz_inflow, 3}, {0, 350}};
        const ModelHFluid3D b_zero{Fluid::water, {zero, 2}, {zero, 2}, {mx, 4}, {my, 4}, {mz, 3}, {1, 300}};
        ModelHControl3D ctrl{};
        ctrl.max_iterations = 5;
        ctrl.warm_start = true;
        PhysicalHeatLedger ledger;

        // Order A: inconsistent zero row without unknown inflow -> numeric failure.
        double ta[]{350., 350.}, tb[]{300., 300.}, ts[]{325., 325.};
        require_throws<std::domain_error>([&] {
            solve_model_h_3d(grid, a_no_inflow, b_zero, {zero, 2}, {ss_inconsistent, 2},
                             {{ta, 2}, {tb, 2}, {ts, 2}}, ctrl, {}, &ledger);
        }, "inconsistent zero row without unknown inflow did not throw");

        // Order B: inconsistent zero row WITH unknown inflow on cell 1 -> still numeric failure (not masked).
        ta[0] = ta[1] = 350.; tb[0] = tb[1] = 300.; ts[0] = ts[1] = 325.;
        require_throws<std::domain_error>([&] {
            solve_model_h_3d(grid, a_inflow, b_zero, {zero, 2}, {ss_inconsistent, 2},
                             {{ta, 2}, {tb, 2}, {ts, 2}}, ctrl, {}, &ledger);
        }, "unknown inflow masked inconsistent zero row");

        // Order C: unknown inflow alone (consistent zero solid row) -> immediate handoff stop=1, iterations=1.
        ta[0] = ta[1] = 350.; tb[0] = tb[1] = 300.; ts[0] = ts[1] = 325.;
        const auto handoff = solve_model_h_3d(grid, a_inflow, b_zero, {zero, 2}, {},
                                              {{ta, 2}, {tb, 2}, {ts, 2}}, ctrl, {}, &ledger);
        require(handoff.stop == TemperatureStop::budget_exhausted && handoff.iterations == 1 && !ledger.boundary_complete,
                "unknown inflow alone did not hand off immediately");

        // Order D: native zero budget with both inconsistent zero row and unknown inflow -> stop=1, iterations=0.
        ModelHControl3D zero_ctrl = ctrl;
        zero_ctrl.max_iterations = 0;
        ta[0] = ta[1] = 350.; tb[0] = tb[1] = 300.; ts[0] = ts[1] = 325.;
        const auto zres = solve_model_h_3d(grid, a_inflow, b_zero, {zero, 2}, {ss_inconsistent, 2},
                                           {{ta, 2}, {tb, 2}, {ts, 2}}, zero_ctrl, {}, &ledger);
        require(zres.stop == TemperatureStop::budget_exhausted && zres.iterations == 0 && std::isnan(zres.q_b),
                "native zero budget did not return early before zero-row check");
    }

    // 3. Temperature-anchored 3D counterflow system verifies unique absolute temperatures and <=1e-7 ledger.
    {
        double dx[]{.02, .02}, dy[]{.02, .02}, dz[]{.02, .02};
        constexpr std::size_t n = 8;
        double k[n], hv[n], ks[n], ta[n], tb[n], ts[n];
        for (std::size_t p = 0; p < n; ++p) {
            k[p] = 0.05; hv[p] = 5000.; ks[p] = 10.;
            ta[p] = 330.; tb[p] = 310.; ts[p] = 320.;
        }
        double ax[12]{}, ay[12]{}, az[12]{}, bx[12]{}, by[12]{}, bz[12]{};
        for (double& m : ax) m = 0.002;
        for (double& m : bz) m = -0.003;  // z-direction transport hits z-neighbors.
        const GridView grid{2, 2, 2, {dx, 2}, {dy, 2}, {dz, 2}};
        const ModelHFluid3D a{Fluid::air, {k, n}, {hv, n}, {ax, 12}, {ay, 12}, {az, 12}, {0, 350.}};
        const ModelHFluid3D b{Fluid::water, {k, n}, {hv, n}, {bx, 12}, {by, 12}, {bz, 12}, {5, 300.}};
        ModelHControl3D control{};
        control.max_iterations = 50;
        control.q_relative_tolerance = 1e-8;
        control.temperature_tolerance = 1e-8;
        control.strict_energy_balance = true;
        PhysicalHeatLedger ledger;
        const auto res = solve_model_h_3d(grid, a, b, {ks, n}, {}, {{ta, n}, {tb, n}, {ts, n}}, control, {}, &ledger);
        require(res.stop == TemperatureStop::converged && res.iterations >= 2 && res.iterations <= 20
                && res.physical_audit_available && ledger.boundary_complete
                && res.energy_error_ratio <= 1e-12 && res.max_step_true_residual <= 1e-8
                && res.factorizations >= 1 && res.total_krylov_steps > 0,
                "anchored 3D counterflow model-h coupled Newton-GMRES did not converge tightly");
        for (std::size_t p = 0; p < n; ++p) {
            require(ta[p] > 300. && ta[p] < 350. && tb[p] > 300. && tb[p] < 350. && ts[p] > 300. && ts[p] < 350.,
                    "anchored 3D temperatures left physical bounds");
            require(std::abs(ledger.residual[0][p]) <= 1e-11 && std::abs(ledger.residual[1][p]) <= 1e-11
                    && std::abs(ledger.residual[2][p]) <= 1e-11,
                    "anchored 3D cell physical residual exceeded 1e-11 W");
        }
        // Solve from a different initial guess to verify unique anchored solution to <= 1e-10 K.
        double ta2[n], tb2[n], ts2[n];
        for (std::size_t p = 0; p < n; ++p) { ta2[p] = 305.; tb2[p] = 345.; ts2[p] = 310.; }
        PhysicalHeatLedger ledger2;
        const auto res2 = solve_model_h_3d(grid, a, b, {ks, n}, {}, {{ta2, n}, {tb2, n}, {ts2, n}}, control, {}, &ledger2);
        require(res2.stop == TemperatureStop::converged && res2.energy_error_ratio <= 1e-12,
                "anchored 3D second initial guess did not converge tightly");
        for (std::size_t p = 0; p < n; ++p) {
            require(std::abs(ta[p] - ta2[p]) <= 1e-10 && std::abs(tb[p] - tb2[p]) <= 1e-10
                    && std::abs(ts[p] - ts2[p]) <= 1e-10,
                    "anchored 3D solution was not unique across initial guesses");
        }
    }

    std::printf("3D model-h independent caller: coupled GMRES, isolated compatibility, zero-budget and anchored checks passed\n");
    return 0;
}
