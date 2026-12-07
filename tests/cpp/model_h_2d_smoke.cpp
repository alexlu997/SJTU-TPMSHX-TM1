#include "tpmshx/model_h_2d.hpp"
#include "tpmshx/conservative_energy.hpp"
#include "../../native/solver/model_h_coupled_gmres.hpp"

#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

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

void check_two_cell_diffusion() {
    using namespace tpmshx;
    double widths[]{1., 1.}, unit[]{1.}, no_x[3]{}, no_y[4]{};
    double ka[]{.5, .5}, kb[]{1., 1.}, ks[]{1.5, 1.5};
    double ha[]{2., 2.}, hb[]{3., 3.}, open_a = .5, open_b = .75;
    const GridView grid{2, 1, 1, {widths, 2}, {unit, 1}, {unit, 1}};
    const ModelHFluid2D a{Fluid::water, {ka, 2}, {ha, 2}, {no_x, 3}, {no_y, 4}, {0, 350., {}, {&open_a, 1}}};
    const ModelHFluid2D b{Fluid::water, {kb, 2}, {hb, 2}, {no_x, 3}, {no_y, 4}, {0, 295., {}, {&open_b, 1}}};
    ModelHControl2D control{};
    control.max_iterations = 20;
    control.q_relative_tolerance = 1e-10;
    control.temperature_tolerance = 1e-10;
    control.warm_start = true;
    control.strict_energy_balance = true;
    const auto check = [&] {
        double ta[]{315., 328.}, tb[]{306., 319.}, ts[]{330., 346.};
        PhysicalHeatLedger ledger;
        const auto res = solve_model_h_2d(grid, a, b, {ks, 2}, {{ta, 2}, {tb, 2}, {ts, 2}}, control, {}, &ledger);
        require(res.stop == TemperatureStop::converged && res.physical_audit_available && ledger.boundary_complete
                && res.energy_error_ratio <= 1e-12,
                "two-cell diffusion coupled solve did not converge tightly");
        // Verify quadratic inlet conduction formula directly:
        // k * opening * (8*(Tin - T0) + (T1 - T0)) / 3 + k*(T1 - T0) + h*(Ts0 - T0) == 0.
        const double ra0 = ha[0] * (ts[0] - ta[0]) + ka[0] * (ta[1] - ta[0])
            + ka[0] * open_a * (8. * (350. - ta[0]) + (ta[1] - ta[0])) / 3.;
        const double rb0 = hb[0] * (ts[0] - tb[0]) + kb[0] * (tb[1] - tb[0])
            + kb[0] * open_b * (8. * (295. - tb[0]) + (tb[1] - tb[0])) / 3.;
        const double rs0 = ha[0] * (ta[0] - ts[0]) + hb[0] * (tb[0] - ts[0]) + ks[0] * (ts[1] - ts[0]);
        require(std::abs(ra0) <= 1e-10 && std::abs(rb0) <= 1e-10 && std::abs(rs0) <= 1e-10,
                "two-cell coupled diffusion residual exceeded 1e-10");
    };
    check();
    ka[0] = ka[1] = .875; check();
    ks[0] = ks[1] = 2.25; check();
    kb[0] = kb[1] = .625; check();
    open_a = .25; check();
    open_b = 1.; check();
}

void check_exact_2d_jacobian_and_policy() {
    using namespace tpmshx;
    using namespace tpmshx::model_h_coupled;
    // Check 2D policy defaults (300 / 360 / 1200, restart 30, fill 3, droptol 1e-4).
    const auto p2d = gmres_policy_2d();
    require(p2d.restart == 30 && p2d.mid_rebuild_krylov == 300
            && p2d.slow_invalidate_krylov == 360 && p2d.max_krylov == 1200
            && p2d.true_residual_limit == 1e-8,
            "2D GMRES policy constants differ from specification");

    // Verify exact 2D J_SOU = -dr/dT row-by-row via directional finite differences
    // across normal, strict (second_order_b = false + strict inlet conduction), and prescribed B.
    std::vector<double> dx{.01, .02, .015, .025}, dy{.012, .018, .014}, dz{1.};
    constexpr std::size_t nx = 4, ny = 3, n = nx * ny;
    GridView g{nx, ny, 1, {dx.data(), nx}, {dy.data(), ny}, {dz.data(), 1}};
    std::vector<double> zero_z(2 * n, 0.);

    for (bool strict : {false, true})
    for (bool prescribed : {false, true}) {
        if (prescribed && !strict) continue;
        std::vector<double> ka(n, .08), kb(n, .12), ks(n, .5), hva(n, 200.), hvb(n, 150.);
        ka[ny] = 0.;  // zero-conductivity neighbor on inlet boundary cell
        std::vector<double> ax((nx + 1) * ny, .004), ay(nx * (ny + 1), -.001);
        std::vector<double> bx((nx + 1) * ny, -.003), by(nx * (ny + 1), .002);
        ax[ny + 1] = 0.;         // zero-flux interior face
        ay[ny] = -0.0015;        // unknown inflow on y+ for side A
        std::vector<double> prof_a(ny), open_a(ny), prof_b(nx), open_b(nx);
        for (std::size_t j = 0; j < ny; ++j) {
            prof_a[j] = 350. + 2. * static_cast<double>(j);
            open_a[j] = (j == 0) ? 0. : (j == 1 ? 0.5 : 1.0);
        }
        for (std::size_t i = 0; i < nx; ++i) {
            prof_b[i] = 300. + 1.5 * static_cast<double>(i);
            open_b[i] = (i % 2 == 0) ? 0.4 : 1.0;
        }
        TemperatureBoundary bca{0, 350., {prof_a.data(), ny}, {open_a.data(), ny}, {}};
        TemperatureBoundary bcb{3, 300., {prof_b.data(), nx}, {open_b.data(), nx}, {}};

        CoupledSideView side_a;
        side_a.fluid = Fluid::air;
        side_a.cp = &model_h_coefficients(Fluid::air);
        side_a.conductivity = {ka.data(), n}; side_a.hv = {hva.data(), n};
        side_a.mass = {{{ax.data(), ax.size()}, {ay.data(), ay.size()}, {zero_z.data(), zero_z.size()}}};
        side_a.boundary = bca; side_a.second_order = true; side_a.strict_boundary = strict; side_a.solved = true;

        CoupledSideView side_b;
        side_b.fluid = Fluid::water;
        side_b.cp = prescribed ? nullptr : &model_h_coefficients(Fluid::water);
        side_b.conductivity = {kb.data(), n}; side_b.hv = {hvb.data(), n};
        side_b.mass = {{{bx.data(), bx.size()}, {by.data(), by.size()}, {zero_z.data(), zero_z.size()}}};
        side_b.boundary = bcb; side_b.second_order = !strict; side_b.strict_boundary = strict; side_b.solved = !prescribed;

        std::vector<double> fixed_b(n, 320.);
        CoupledModelHSystem sys(g, side_a, side_b, {ks.data(), n}, {},
            prescribed ? ArrayView<const double>{fixed_b.data(), n} : ArrayView<const double>{}, p2d);

        std::vector<double> ta(n), tb(n), ts(n);
        for (std::size_t i = 0; i < nx; ++i) {
            for (std::size_t j = 0; j < ny; ++j) {
                const std::size_t p = i * ny + j;
                ta[p] = 340. - 3.1 * i - 0.7 * i * i + 1.3 * j + 0.4 * j * j;
                tb[p] = prescribed ? fixed_b[p] : (305. + 1.8 * i + 0.3 * i * i - 0.5 * j + 0.2 * j * j);
                ts[p] = 322. - 0.8 * i + 0.6 * j;
            }
        }
        TemperatureStateView state{{ta.data(), n}, {tb.data(), n}, {ts.data(), n}};
        sys.assemble_exact_jacobian(state);

        Eigen::VectorXd dir(sys.dof());
        for (int d = 0; d < sys.dof(); ++d) dir[d] = std::sin(0.37 * (d + 1)) + 0.5 * std::cos(0.19 * (d + 1));
        const double eps = 1e-5;
        auto eval_at = [&](double h) {
            auto ta2 = ta, tb2 = tb, ts2 = ts;
            for (std::size_t p = 0; p < n; ++p) {
                ta2[p] += h * dir[sys.dof_index(p, 0)];
                if (!prescribed) tb2[p] += h * dir[sys.dof_index(p, 1)];
                ts2[p] += h * dir[sys.dof_index(p, 2)];
            }
            return sys.pack_residual(sys.evaluate_ledger({{ta2.data(), n}, {tb2.data(), n}, {ts2.data(), n}}));
        };
        const Eigen::VectorXd jv_exact = sys.active_jacobian() * dir;
        const Eigen::VectorXd jv_fd = -(eval_at(eps) - eval_at(-eps)) / (2. * eps);
        const double rel_err = (jv_exact - jv_fd).norm() / std::max(jv_fd.norm(), 1.0);
        require(rel_err < 1e-8, "2D exact J_SOU directional derivative disagreed with finite difference");
        for (Eigen::Index row = 0; row < sys.dof(); ++row) {
            const double row_scale = std::max({std::abs(jv_fd[row]), std::abs(jv_exact[row]), 1.0});
            require(std::abs(jv_exact[row] - jv_fd[row]) <= 1e-7 * row_scale,
                "2D exact J_SOU row directional derivative disagreed with finite difference");
        }
    }

    // Check 2D cumulative 1200-Krylov cap enforcement via solve_coupled_gmres.
    {
        auto capped = p2d;
        capped.restart = 1;
        Eigen::Vector3d diag(1., 1e4, 1e8), rhs(1., 1., 1.);
        require_throws<std::domain_error>([&] {
            (void)solve_coupled_gmres(
                rhs, capped, false,
                [&](const Eigen::VectorXd& x) { return diag.cwiseProduct(x); },
                [](const Eigen::VectorXd& v) { return v; },
                [] {},
                [] { return false; });
        }, "2D GMRES cumulative 1200-Krylov cap did not throw on cap exhaustion");
    }
}
}  // namespace

int main() {
    using namespace tpmshx;

    // 1. Single-CV water exact coupled equilibrium and variable-cp linearization_defect check.
    {
        double dx[]{.01}, dy[]{.01}, dz[]{1.}, zero[]{0.}, hv[]{2000.};
        double ma[]{.0001, .0001}, mb[]{-.0001, -.0001}, my[]{0., 0.};
        double ta[]{350.}, tb[]{300.}, ts[]{325.};
        const GridView grid{1, 1, 1, {dx, 1}, {dy, 1}, {dz, 1}};
        const ModelHFluid2D a{Fluid::water, {zero, 1}, {hv, 1}, {ma, 2}, {my, 2}, {0, 350.}};
        const ModelHFluid2D b{Fluid::water, {zero, 1}, {hv, 1}, {mb, 2}, {my, 2}, {1, 300.}};
        ModelHControl2D control{};
        control.max_iterations = 1;
        control.q_relative_tolerance = 1e-5;
        control.warm_start = true;
        const auto result = solve_model_h_2d(grid, a, b, {zero, 1}, {{ta, 1}, {tb, 1}, {ts, 1}}, control);
        // Exact single-CV equilibrium with constant water cp=4182:
        // m*cp*(350 - Ta) = hv*vol*(Ta - Ts), Ts = 0.5*(Ta + Tb), m*cp*(Tb - 300) = hv*vol*(Ts - Tb).
        const double cap = ma[0] * 4182., h = hv[0] * dx[0] * dy[0];
        const double expected_ta = 350. - 25. * h / (cap + h);
        const double expected_tb = 300. + 25. * h / (cap + h);
        const double expected_ts = 325.;
        require(result.stop == TemperatureStop::budget_exhausted && result.iterations == 1
                && result.audit_available && result.audit.boundary_complete
                && std::abs(ta[0] - expected_ta) <= 1e-11 && std::abs(tb[0] - expected_tb) <= 1e-11
                && std::abs(ts[0] - expected_ts) <= 1e-11
                && std::abs(result.audit.telescoping_error) <= 1e-11
                && result.factorizations == 1 && result.total_krylov_steps > 0,
                "single-CV water model-h coupled Newton arithmetic failed");
        require_throws<std::invalid_argument>([&] {
            solve_model_h_2d(grid, a, b, {ta, 1}, {{ta, 1}, {tb, 1}, {ts, 1}}, control);
        }, "aliased model-h input was accepted");

        // Variable-cp air/water on 1-step budget must produce strictly nonzero linearization_defect,
        // and converge with near-zero defect on full budget.
        const ModelHFluid2D air_a{Fluid::air, {zero, 1}, {hv, 1}, {ma, 2}, {my, 2}, {0, 600.}};
        ta[0] = 320.; tb[0] = 300.; ts[0] = 310.;
        const auto short_air = solve_model_h_2d(grid, air_a, b, {zero, 1}, {{ta, 1}, {tb, 1}, {ts, 1}}, control);
        require(short_air.audit_available && short_air.audit.sides[0].defect_max > 0.
                && std::isfinite(short_air.audit.sides[0].defect_max),
                "variable-cp 1-step coupled run lost nonzero linearization_defect");
        auto full_ctrl = control;
        full_ctrl.max_iterations = 20;
        full_ctrl.q_relative_tolerance = 1e-10;
        full_ctrl.temperature_tolerance = 1e-10;
        ta[0] = 320.; tb[0] = 300.; ts[0] = 310.;
        const auto conv_air = solve_model_h_2d(grid, air_a, b, {zero, 1}, {{ta, 1}, {tb, 1}, {ts, 1}}, full_ctrl);
        require(conv_air.stop == TemperatureStop::converged && conv_air.audit_available
                && conv_air.audit.passed && conv_air.audit.sides[0].defect_max < 1e-10,
                "variable-cp coupled run did not converge with vanishing linearization_defect");

        // Step-limit (0.5) halving exercise: 1 step with step_limit=0.5 takes half Newton step.
        auto half_ctrl = control;
        half_ctrl.step_limit = 0.5;
        ta[0] = 350.; tb[0] = 300.; ts[0] = 325.;
        const auto half_res = solve_model_h_2d(grid, a, b, {zero, 1}, {{ta, 1}, {tb, 1}, {ts, 1}}, half_ctrl);
        require(half_res.linear_steps.size() == 1 && half_res.linear_steps[0].alpha == 0.5
                && std::abs(ta[0] - 0.5 * (350. + expected_ta)) <= 1e-11,
                "2D step_limit=0.5 Newton step failed");

        // At the model reference temperature h(300 K)=0.
        mb[0] = mb[1] = -.45543864961988384;
        ta[0] = 350.; tb[0] = 300.; ts[0] = 325.;
        auto strict_control = control;
        strict_control.strict_energy_balance = true;
        PhysicalHeatLedger ledger;
        const auto strict = solve_model_h_2d(grid, a, b, {zero, 1}, {{ta, 1}, {tb, 1}, {ts, 1}}, strict_control, {}, &ledger);
        const double b_out = -mb[0] * 4182. * (tb[0] - 300.);
        const double b_balance = hv[0] * dx[0] * dy[0] * (ts[0] - tb[0]) - b_out;
        require(strict.physical_audit_available && ledger.boundary_complete
                && ledger.advective_out[1][1][0] == 0.
                && std::abs(ledger.advective_out[1][0][0] - b_out) <= 5e-12
                && std::abs(ledger.residual[1][0] - b_balance) <= 5e-12,
                "strict actual enthalpy power lost its zero reference");

        // Zero enthalpy power does not mean zero mass inflow: unknown inflow must hand back immediately.
        auto unknown_b = b;
        unknown_b.boundary.direction = 0;
        ta[0] = tb[0] = ts[0] = 300.;
        auto isothermal_a = a;
        isothermal_a.boundary.inlet_temperature = 300.;
        const auto unknown = solve_model_h_2d(grid, isothermal_a, unknown_b, {zero, 1},
            {{ta, 1}, {tb, 1}, {ts, 1}}, strict_control, {}, &ledger);
        require(unknown.physical_audit_available && !ledger.boundary_complete
                && unknown.iterations == 1 && unknown.linear_steps.empty()
                && ledger.advective_out[1][1][0] == 0.,
                "zero enthalpy power hid unknown mass inflow");
    }

    // 2. Affine exact steady state (nonuniform x reverse, prescribed B).
    for (bool nonuniform : {false, true})
    for (bool reverse : {false, true}) {
        double widths[]{nonuniform ? .125 : .25, nonuniform ? .375 : .25};
        double transverse[]{1.}, inactive[]{0., 0.}, exchange[]{4182., 4182.};
        const double mass = reverse ? -1. / 64. : 1. / 64.;
        double signed_mass[]{mass, mass, mass}, no_x[]{0., 0., 0.}, no_y[]{0., 0., 0., 0.};
        const double center[]{.5 * widths[0], widths[0] + .5 * widths[1]};
        double fluid[2], reservoir[2], solid[2];
        for (std::size_t p = 0; p < 2; ++p) {
            fluid[p] = 300. + 16. * center[p];
            solid[p] = fluid[p] + 16. * mass;
            reservoir[p] = fluid[p] + 32. * mass;
        }
        const GridView pair{2, 1, 1, {widths, 2}, {transverse, 1}, {transverse, 1}};
        const ModelHFluid2D flowing{Fluid::water, {inactive, 2}, {exchange, 2},
            {signed_mass, 3}, {no_y, 4}, {reverse ? 1 : 0, reverse ? 308. : 300.}};
        const ModelHFluid2D prescribed{Fluid::water, {inactive, 2}, {exchange, 2},
            {no_x, 3}, {no_y, 4}, {1, 300.}};
        double fixed[2]{reservoir[0], reservoir[1]};
        ModelHControl2D strict_control{};
        strict_control.max_iterations = 5;
        strict_control.warm_start = true;
        strict_control.strict_energy_balance = true;
        PhysicalHeatLedger ledger;
        const auto affine = solve_model_h_2d(pair, flowing, prescribed, {inactive, 2},
            {{fluid, 2}, {reservoir, 2}, {solid, 2}}, strict_control, {fixed, 2}, &ledger);
        require(affine.physical_audit_available && ledger.boundary_complete
                && ledger.advective_out[0][0][0] == 0.
                && std::abs(ledger.advective_out[0][1][0] - mass * 4182. * 8.) <= 1e-11,
                "strict affine endpoint face power differs");
        for (std::size_t p = 0; p < 2; ++p) {
            require(std::abs(fluid[p] - (300. + 16. * center[p])) <= 1e-12
                    && std::abs(ledger.residual[0][p]) <= 1e-11
                    && reservoir[p] == fixed[p],
                    "strict affine two-cell steady state changed");
        }
    }

    // 3. Single-cell coupled diffusion with prescribed B and reused storage.
    {
        double dx[]{.01}, dy[]{.01}, dz[]{1.}, zero[]{0.}, hv[]{2000.}, no_m[]{0., 0.};
        double conductivity = .25, prescribed_t = 310.;
        const GridView grid{1, 1, 1, {dx, 1}, {dy, 1}, {dz, 1}};
        ModelHFluid2D diffusing{Fluid::water, {&conductivity, 1}, {hv, 1}, {no_m, 2}, {no_m, 2}, {0, 350.}};
        ModelHFluid2D reservoir{Fluid::water, {zero, 1}, {hv, 1}, {no_m, 2}, {no_m, 2}, {1, 300.}};
        ModelHControl2D strict_control{};
        strict_control.max_iterations = 5;
        strict_control.q_relative_tolerance = 1e-12;
        strict_control.temperature_tolerance = 1e-12;
        strict_control.warm_start = true;
        strict_control.strict_energy_balance = true;
        const auto check_diffusion = [&] {
            double ta[]{320.}, tb[]{300.}, ts[]{340.};
            const double h = hv[0] * (dx[0] * dy[0]), inlet = 2. * conductivity * dy[0] / dx[0];
            // Exact coupled steady state: Ts = 0.5*(Ta + Tb), inlet*(350 - Ta) = h*(Ta - Ts) = 0.5*h*(Ta - Tb).
            const double exact_a = (inlet * 350. + 0.5 * h * prescribed_t) / (inlet + 0.5 * h);
            const double exact_s = 0.5 * (exact_a + prescribed_t);
            const auto res = solve_model_h_2d(grid, diffusing, reservoir, {zero, 1},
                {{ta, 1}, {tb, 1}, {ts, 1}}, strict_control, {&prescribed_t, 1});
            require(res.stop == TemperatureStop::converged
                    && std::abs(ta[0] - exact_a) <= 1e-11 && std::abs(ts[0] - exact_s) <= 1e-11
                    && tb[0] == prescribed_t,
                    "2D diffusion or prescribed temperature steady state failed");
        };
        check_diffusion();
        conductivity = .5; check_diffusion();
        dx[0] = .025; check_diffusion();
        prescribed_t = 305.; check_diffusion();
    }

    // 4. Compatible isolated zero-flow/zero-K fixture (zero budget and positive budget).
    for (bool strict : {false, true}) {
        double dx[]{.5, .5}, dy[]{1.}, dz[]{1.}, zero[]{0., 0.}, hv[]{2., 2.};
        double mx[3]{}, my[4]{};
        double ta[]{350., 350.}, tb[]{300., 300.}, ts[]{325., 325.};
        const GridView grid{2, 1, 1, {dx, 2}, {dy, 1}, {dz, 1}};
        const ModelHFluid2D a{Fluid::air, {zero, 2}, {hv, 2}, {mx, 3}, {my, 4}, {0, 350.}};
        const ModelHFluid2D b{Fluid::water, {zero, 2}, {hv, 2}, {mx, 3}, {my, 4}, {1, 300.}};
        ModelHControl2D zctrl{};
        zctrl.max_iterations = 0; zctrl.warm_start = true; zctrl.strict_energy_balance = strict;
        PhysicalHeatLedger ledger;
        const auto zres = solve_model_h_2d(grid, a, b, {zero, 2}, {{ta, 2}, {tb, 2}, {ts, 2}}, zctrl, {}, &ledger);
        require(zres.stop == TemperatureStop::budget_exhausted && zres.iterations == 0 && std::isnan(zres.q_b),
                "2D zero-budget return contract failed");
        if (strict) require(!zres.physical_audit_available, "2D zero-budget strict call published physical audit");
        ModelHControl2D pctrl = zctrl; pctrl.max_iterations = 1;
        const auto pres = solve_model_h_2d(grid, a, b, {zero, 2}, {{ta, 2}, {tb, 2}, {ts, 2}}, pctrl, {}, &ledger);
        require(pres.iterations == 1 && std::isfinite(ta[0]) && std::abs(ta[0] - ts[0]) < 1e-10
                && std::abs(tb[0] - ts[0]) < 1e-10,
                "2D compatible isolated equilibrium failed");
    }

    check_two_cell_diffusion();
    check_exact_2d_jacobian_and_policy();
    std::printf("model-h 2D independent caller: coupled GMRES, exact J_SOU, audit, linearization defect, affine and alias guard passed\n");
    return 0;
}
