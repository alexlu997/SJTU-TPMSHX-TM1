#include "tpmshx/preparation_case.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using std::fabs;
using std::isfinite;
namespace p = tpmshx::preparation;

#define CHECK(test) do { if (!(test)) { std::fprintf(stderr, "3D preparation case smoke failed at line %d\n", __LINE__); return 1; } } while (0)

namespace {

p::CaseInput3D base_input() {
    p::CaseInput3D value{};
    value.grid.lengths = {.12, .06, .04};
    value.grid.counts = {4, 4, 2};
    value.grid.max_cells = 2000000;
    value.grid.port_wall_refine = false;
    value.geometry = {tpmshx::Topology::gyroid, 6., .4, 16., 0.};
    tpmshx::grid::Port port_a{0, true, {{{0., 0., std::nullopt, std::nullopt}, {0., 0., std::nullopt, std::nullopt}}}};
    tpmshx::grid::Port port_b{3, true, {{{0., 0., std::nullopt, std::nullopt}, {0., 0., std::nullopt, std::nullopt}}}};
    value.sides[0] = {tpmshx::Fluid::air, 5., 420., 2e5, port_a, std::nullopt};
    value.sides[1] = {tpmshx::Fluid::air, 4., 310., 2e5, port_b, std::nullopt};
    value.geometry_mode = 0;
    value.df_mode = 0;
    return value;
}

struct AbortSignal {};

struct CallbackLog {
    std::size_t events = 0;
    std::size_t host_calls = 0;
    std::size_t ranges = 0;
    std::size_t notices = 0;
    bool abort_on_first_host = false;
};

void on_event(void* ctx, const p::PreparationEvent&) {
    ++static_cast<CallbackLog*>(ctx)->events;
}

void on_host(void* ctx, std::uint32_t, std::uint32_t) {
    auto& log = *static_cast<CallbackLog*>(ctx);
    ++log.host_calls;
    if (log.abort_on_first_host) throw AbortSignal{};
}

void on_range(void* ctx, const p::PreparationRange&, bool, std::optional<double>) {
    ++static_cast<CallbackLog*>(ctx)->ranges;
}

void on_notice(void* ctx, std::uint32_t, std::uint32_t, double, const std::string&) {
    ++static_cast<CallbackLog*>(ctx)->notices;
}

p::PreparationCallbacks make_callbacks(CallbackLog& log) {
    return {on_event, &log, on_host, on_range, on_notice, nullptr};
}

int check_uniform_and_offset() {
    auto cfg = base_input();
    CallbackLog log;
    const auto cb = make_callbacks(log);
    const auto out = p::prepare_flow_case_3d({cfg, std::nullopt}, {}, cb, p::CaseScope3D::spatial_v4);
    const std::size_t cells = out.prepared.widths[0].size() * out.prepared.widths[1].size() * out.prepared.widths[2].size();
    CHECK(cells == 32);
    CHECK(out.prepared.cell_length.size() == cells && out.prepared.total_porosity.size() == cells);
    CHECK(out.prepared.permeability.size() == cells && out.prepared.forchheimer.size() == cells);
    CHECK(out.prepared.solid_conductivity.size() == cells);
    CHECK(out.prepared.uniform_geometry.geometry.epsilon_a == out.prepared.side_porosity[0]);
    CHECK(out.prepared.thermal_sides.split_a == 0.5 && !out.prepared.thermal_sides.sides.has_value());
    CHECK(log.host_calls >= 1 && log.ranges >= 1);

    // Max-cells cap rejection.
    auto capped = base_input();
    capped.grid.max_cells = 31;
    bool cap_rejected = false;
    try {
        (void)p::prepare_flow_case_3d({capped, std::nullopt}, {}, {}, p::CaseScope3D::spatial_v4);
    } catch (const std::exception& err) {
        cap_rejected = std::string(err.what()).find("exceeds the 31-cell cap") != std::string::npos;
    }
    CHECK(cap_rejected);

    // Capacities and resolved targets match prepared velocity exactly.
    const auto caps = p::prepare_inlet_mass_capacities_3d(cfg, {}, {}, p::CaseScope3D::spatial_v4);
    CHECK(caps.have_capacities && caps.capacities[0] > 0. && caps.capacities[1] > 0.);
    const std::array<double, 2> targets{0.01, 0.02};
    const std::array<double, 2> expected_speeds{targets[0] / caps.capacities[0], targets[1] / caps.capacities[1]};
    const auto resolved = p::resolve_inlet_flow_3d({cfg, targets}, {}, {}, p::CaseScope3D::spatial_v4);
    CHECK(resolved.speeds[0] == expected_speeds[0] && resolved.speeds[1] == expected_speeds[1]);
    const auto prepared_mass = p::prepare_flow_case_3d({cfg, targets}, {}, {}, p::CaseScope3D::spatial_v4);
    CHECK(prepared_mass.prepared.input.sides[0].velocity_m_s == resolved.speeds[0]);
    CHECK(prepared_mass.prepared.input.sides[1].velocity_m_s == resolved.speeds[1]);

    // Offset levelset splits side porosities cleanly.
    cfg.geometry.delta_levelset = 0.1;
    const auto offset = p::prepare_flow_case_3d({cfg, std::nullopt}, {}, {}, p::CaseScope3D::spatial_v4);
    const double split = offset.prepared.thermal_sides.split_a;
    CHECK(split > 0. && split < 1. && split != 0.5 && offset.prepared.thermal_sides.sides.has_value());
    CHECK(offset.prepared.side_b_porosity.size() == cells);
    for (std::size_t i = 0; i < cells; ++i) {
        CHECK(offset.prepared.side_porosity[i] == offset.prepared.total_porosity[i] * split);
        CHECK(offset.prepared.side_b_porosity[i] == offset.prepared.total_porosity[i] * (1. - split));
    }

    // Callback abort unwinds cleanly.
    CallbackLog abort_log;
    abort_log.abort_on_first_host = true;
    bool aborted = false;
    try {
        (void)p::prepare_flow_case_3d({base_input(), std::nullopt}, {}, make_callbacks(abort_log),
                                      p::CaseScope3D::spatial_v4);
    } catch (const AbortSignal&) {
        aborted = true;
    }
    CHECK(aborted && abort_log.host_calls == 1);
    return 0;
}

int check_continuous_xy_and_xyz() {
    auto cfg = base_input();
    cfg.geometry_mode = 1;
    p::ContinuousControls3D ctrl{};
    ctrl.nx = 3;
    ctrl.ny = 3;
    ctrl.order = 2;
    ctrl.symmetric_y = true;
    ctrl.cell_bounds_mm = {4., 8.};
    ctrl.wall_bounds_mm = {.3, .6};
    ctrl.decision_mm.assign(12, 6.0);
    for (std::size_t i = 6; i < 12; ++i) ctrl.decision_mm[i] = .45;
    cfg.continuous = ctrl;
    const auto xy = p::prepare_flow_case_3d({cfg, std::nullopt});
    CHECK(xy.prepared.area_density.size() == 32 && xy.prepared.thermal_porosity.size() == 32);

    // 3D XYZ controls.
    ctrl.nz = 2;
    ctrl.decision_mm.assign(24, 6.0);
    for (std::size_t i = 12; i < 24; ++i) ctrl.decision_mm[i] = .45;
    cfg.continuous = ctrl;
    cfg.grid.lengths = {.182, .042, .042};
    cfg.geometry.cell_length_mm = 7.;
    cfg.geometry.wall_thickness_mm = .6;
    cfg.df_mode = 1;
    cfg.sides[0].temperature_K = 350.;
    cfg.sides[0].velocity_m_s = 14.;
    cfg.sides[1].fluid = tpmshx::Fluid::water;
    cfg.sides[1].temperature_K = 320.;
    cfg.sides[1].velocity_m_s = .12;
    const p::PreparationOptions allow{std::nullopt, true, false};
    const auto xyz = p::prepare_flow_case_3d({cfg, std::nullopt}, allow);
    CHECK(xyz.prepared.area_density.size() == 32 && isfinite(xyz.prepared.area_density[0]));
    CHECK(!xyz.prepared.sides[0].drag_evidence.transfer_policy.empty());
    CHECK(!xyz.prepared.sides[1].drag_evidence.transfer_policy.empty());
    return 0;
}

int check_spatial_grid_cells() {
    auto cfg = base_input();
    cfg.geometry_mode = 2;
    cfg.grid_cells = {
        {{0., 1., 0., .5}, 6.0, 0.4},
        {{0., 1., .5, 1.}, 7.0, 0.5},
    };
    const auto out = p::prepare_flow_case_3d({cfg, std::nullopt}, {}, {}, p::CaseScope3D::spatial_v4);
    CHECK(out.prepared.area_density.size() == 32 && out.prepared.hydraulic_diameter.size() == 32);
    CHECK(out.prepared.thermal_porosity.size() == 32);
    return 0;
}

int check_per_cell_hx_transfer() {
    const double l_vals[]{7.0, 8.0};
    const double t_vals[]{0.6, 0.3};
    const auto sf = p::gyroid_air_hx_sf_batch({l_vals, 2}, {t_vals, 2});
    CHECK(sf.size() == 2 && std::abs(sf[0] - 2.849716742132993) < 1e-4 && sf[1] > 1.9 && sf[1] < 2.1);

    const auto drag = p::fixed_df(1, 7.0, 0.45);
    const auto p_ref = p::df_compressible(1, 7.0, 0.45, 10.0, 420.0, 150000.0, 2.3e-5, 0.182, true);
    const auto p_slice = p::df_compressible_slice_step(1.0 / drag.K, drag.cF, 10.0, 420.0, 150000.0, 2.3e-5, 0.182, true);
    CHECK(!p_slice.no_positive_outlet && std::abs(p_slice.dP_Pa - p_ref.dP_Pa) <= 1e-12 * std::abs(p_ref.dP_Pa));

    auto cfg = base_input();
    cfg.grid.lengths = {0.5, 0.12, 0.08};
    cfg.geometry.topology = tpmshx::Topology::gyroid;
    cfg.geometry.cell_length_mm = 8.0;
    cfg.geometry.wall_thickness_mm = 0.45;
    cfg.sides[0].fluid = tpmshx::Fluid::air;
    cfg.sides[0].velocity_m_s = 8.0;
    cfg.sides[0].port.ends[0] = {0.06, 0.12, std::nullopt, std::nullopt};
    cfg.sides[0].port.ends[1] = {0.06, 0.12, std::nullopt, std::nullopt};
    cfg.sides[1].fluid = tpmshx::Fluid::water;
    cfg.sides[1].velocity_m_s = 0.20;
    cfg.sides[1].port.ends[0] = {0.35, 0.10, std::nullopt, std::nullopt};
    cfg.sides[1].port.ends[1] = {0.15, 0.10, std::nullopt, std::nullopt};
    cfg.geometry_mode = 1;
    cfg.df_mode = 1;
    cfg.continuous = p::ContinuousControls3D{
        3, 1, std::nullopt, 2, false, {8.0, 8.0}, {0.3, 0.6},
        {8.0, 8.0, 8.0, 0.3, 0.45, 0.6},
    };
    const p::PreparationOptions opt{std::nullopt, true, false, true};
    const auto out = p::prepare_flow_case_3d({cfg, std::nullopt}, opt, {}, p::CaseScope3D::symmetric_v3);
    CHECK(out.prepared.sides[0].forchheimer_scale_field.size() == 32);
    CHECK(out.prepared.sides[1].forchheimer_scale_field.empty());
    CHECK(out.prepared.sides[0].drag_evidence.scale_forchheimer_mode == "field");
    CHECK(out.prepared.sides[0].drag_evidence.geometry_application == "graded-t-per-cell-rule-c");
    CHECK(out.prepared.sides[0].drag_evidence.transfer_policy.empty());

    auto expect_throws_msg = [](auto&& fn, const char* expected) -> bool {
        try {
            fn();
        } catch (const std::exception& err) {
            return std::string(err.what()).find(expected) != std::string::npos;
        }
        return false;
    };
    CHECK(expect_throws_msg([&] {
        (void)p::gyroid_air_hx_sf_batch({l_vals, 2}, {t_vals, 1});
    }, "matching extents"));
    const double nan_val = std::numeric_limits<double>::quiet_NaN();
    const double bad_t[]{0.6, nan_val};
    CHECK(expect_throws_msg([&] {
        (void)p::gyroid_air_hx_sf_batch({l_vals, 2}, {bad_t, 2});
    }, "outside the fixed sCO2 CFD grid"));

    // Valid 2D control succeeds without per_cell_hx_transfer, then fails with the 3D-only error when enabled.
    p::CaseInput2D cfg2{};
    cfg2.grid = {.182, .042, 8, 6, false};
    cfg2.geometry = {tpmshx::Topology::gyroid, 7.0, 0.6, 16.0, 0.0};
    cfg2.sides[0] = {tpmshx::Fluid::air, 10.0, 420.0, 150000.0, {0, .021, .042, .021, .042, false}, std::nullopt};
    cfg2.sides[1] = {tpmshx::Fluid::water, 0.20, 300.0, 120000.0, {3, .091, .182, .091, .182, false}, std::nullopt};
    cfg2.physical_depth_m = .042;
    cfg2.geometry_mode = 0;
    cfg2.df_mode = 1;
    const p::PreparationOptions opt_off{std::nullopt, true, false, false};
    const auto out2_ok = p::prepare_flow_case_2d({cfg2, std::nullopt}, opt_off, {});
    CHECK(out2_ok.prepared.grid.nx > 0 && out2_ok.prepared.grid.dx.size() == out2_ok.prepared.grid.nx);
    CHECK(expect_throws_msg([&] {
        (void)p::prepare_flow_case_2d({cfg2, std::nullopt}, opt, {});
    }, "per_cell_hx_transfer is supported only for 3D continuous Gyroid air/water experimental cases"));

    CHECK(expect_throws_msg([&] {
        auto bad = cfg;
        bad.geometry.topology = tpmshx::Topology::diamond;
        (void)p::prepare_flow_case_3d({bad, std::nullopt}, opt, {}, p::CaseScope3D::symmetric_v3);
    }, "per_cell_hx_transfer requires Gyroid with air (A) and water (B)"));
    CHECK(expect_throws_msg([&] {
        auto bad = cfg;
        bad.df_mode = 0;
        (void)p::prepare_flow_case_3d({bad, std::nullopt}, opt, {}, p::CaseScope3D::symmetric_v3);
    }, "per_cell_hx_transfer requires df_mode='experimental'"));
    CHECK(expect_throws_msg([&] {
        auto bad = cfg;
        bad.sides[1].fluid = tpmshx::Fluid::co2;
        (void)p::prepare_flow_case_3d({bad, std::nullopt}, opt, {}, p::CaseScope3D::symmetric_v3);
    }, "per_cell_hx_transfer requires Gyroid with air (A) and water (B)"));
    // Shift scalar cell_length_mm by 5e-10 mm (leaving L_bounds and controls valid) to hit the 1e-12 mm uniform-L guard.
    CHECK(expect_throws_msg([&] {
        auto bad = cfg;
        bad.geometry.cell_length_mm = 8.0 - 5e-10;
        (void)p::prepare_flow_case_3d({bad, std::nullopt}, opt, {}, p::CaseScope3D::symmetric_v3);
    }, "per_cell_hx_transfer requires uniform L_bounds matching geometry.L_cell_mm"));

    // Graded-L mode (per_cell=true, allow_nonuniform_cell_length=true, allow_coupled_lt_sensitivity=false).
    const p::PreparationOptions opt_l{std::nullopt, true, false, true, true, false};
    const p::PreparationOptions opt_lt{std::nullopt, true, false, true, true, true};
    auto cfg_l = cfg;
    cfg_l.geometry.cell_length_mm = 7.0;
    cfg_l.geometry.wall_thickness_mm = 0.45;
    cfg_l.continuous = p::ContinuousControls3D{
        3, 1, std::nullopt, 2, false, {6.0, 8.0}, {0.45, 0.45},
        {6.0, 7.0, 8.0, 0.45, 0.45, 0.45},
    };
    const auto out_l = p::prepare_flow_case_3d({cfg_l, std::nullopt}, opt_l, {}, p::CaseScope3D::symmetric_v3);
    CHECK(out_l.prepared.sides[0].forchheimer_scale_field.size() == 32);
    CHECK(out_l.prepared.sides[0].drag_evidence.geometry_extrapolation);
    CHECK(out_l.prepared.sides[0].drag_evidence.geometry_application == "graded-l-per-cell-rule-c");

    // Exact (7.0, 0.6) under graded-L and coupled modes must NOT forge geometry_extrapolation or geometry_application.
    auto cfg_76 = cfg;
    cfg_76.grid.lengths = {.182, .042, .042};
    cfg_76.geometry.cell_length_mm = 7.0;
    cfg_76.geometry.wall_thickness_mm = 0.6;
    cfg_76.sides[0].port.ends[0] = {.021, .042, std::nullopt, std::nullopt};
    cfg_76.sides[0].port.ends[1] = {.021, .042, std::nullopt, std::nullopt};
    cfg_76.sides[1].port.ends[0] = {.154, .042, std::nullopt, std::nullopt};
    cfg_76.sides[1].port.ends[1] = {.028, .042, std::nullopt, std::nullopt};
    cfg_76.continuous = p::ContinuousControls3D{
        3, 1, std::nullopt, 2, false, {7.0, 7.0}, {0.6, 0.6},
        {7.0, 7.0, 7.0, 0.6, 0.6, 0.6},
    };
    for (const auto& opt_cur : {opt_l, opt_lt}) {
        const auto out_76 = p::prepare_flow_case_3d({cfg_76, std::nullopt}, opt_cur, {}, p::CaseScope3D::symmetric_v3);
        CHECK(!out_76.prepared.sides[0].drag_evidence.geometry_extrapolation);
        CHECK(out_76.prepared.sides[0].drag_evidence.geometry_application.empty());
    }

    // Constant-L graded-L away from (7.0, 0.6) must label graded-l-per-cell-rule-c.
    auto cfg_l_const = cfg_76;
    cfg_l_const.geometry.wall_thickness_mm = 0.55;
    cfg_l_const.continuous = p::ContinuousControls3D{
        3, 1, std::nullopt, 2, false, {7.0, 7.0}, {0.55, 0.55},
        {7.0, 7.0, 7.0, 0.55, 0.55, 0.55},
    };
    const auto out_l_const = p::prepare_flow_case_3d({cfg_l_const, std::nullopt}, opt_l, {}, p::CaseScope3D::symmetric_v3);
    CHECK(out_l_const.prepared.sides[0].drag_evidence.geometry_extrapolation);
    CHECK(out_l_const.prepared.sides[0].drag_evidence.geometry_application == "graded-l-per-cell-rule-c");

    // Symmetric-y mean(L_ctrl) uses stored independent half controls.
    auto cfg_sym = cfg_l;
    cfg_sym.geometry.cell_length_mm = 6.5;
    cfg_sym.continuous = p::ContinuousControls3D{
        1, 3, std::nullopt, 2, true, {6.0, 7.0}, {0.45, 0.45},
        {6.0, 7.0, 0.45, 0.45},
    };
    const auto out_sym = p::prepare_flow_case_3d({cfg_sym, std::nullopt}, opt_l, {}, p::CaseScope3D::symmetric_v3);
    CHECK(out_sym.prepared.sides[0].drag_evidence.geometry_application == "graded-l-per-cell-rule-c");

    // Preflight warning formats L=[min, max]mm when L varies.
    auto cfg_warn = cfg_l;
    cfg_warn.sides[0].velocity_m_s = 22.0;
    cfg_warn.sides[0].temperature_K = 300.0;
    cfg_warn.sides[0].pressure_Pa = 450000.0;
    const auto out_warn = p::prepare_flow_case_3d({cfg_warn, std::nullopt}, opt_l, {}, p::CaseScope3D::symmetric_v3);
    bool found_l_range_warn = false;
    for (const auto& w : out_warn.prepared.evidence.warnings) {
        if (w.find("L=[") != std::string::npos && w.find("]mm") != std::string::npos) {
            found_l_range_warn = true;
            break;
        }
    }
    CHECK(found_l_range_warn);

    // Coupled (L, t) sensitivity mode: non-uniform and degenerate cases emit graded-lt-sensitivity.
    auto cfg_lt = cfg_l;
    cfg_lt.geometry.cell_length_mm = 7.0;
    cfg_lt.geometry.wall_thickness_mm = 0.45;
    cfg_lt.continuous = p::ContinuousControls3D{
        3, 1, std::nullopt, 2, false, {6.0, 8.0}, {0.35, 0.55},
        {6.0, 7.0, 8.0, 0.35, 0.45, 0.55},
    };
    const auto out_lt = p::prepare_flow_case_3d({cfg_lt, std::nullopt}, opt_lt, {}, p::CaseScope3D::symmetric_v3);
    CHECK(out_lt.prepared.sides[0].drag_evidence.geometry_application == "graded-lt-sensitivity");
    const auto out_lt_degen = p::prepare_flow_case_3d({cfg_l_const, std::nullopt}, opt_lt, {}, p::CaseScope3D::symmetric_v3);
    CHECK(out_lt_degen.prepared.sides[0].drag_evidence.geometry_application == "graded-lt-sensitivity");

    // Graded-L negative checks: uniform-t lock (5e-10 mm), mean(L_ctrl) mismatch, illegal option combos in 2D and 3D.
    CHECK(expect_throws_msg([&] {
        auto bad = cfg_l;
        bad.geometry.wall_thickness_mm = 0.45 - 5e-10;
        (void)p::prepare_flow_case_3d({bad, std::nullopt}, opt_l, {}, p::CaseScope3D::symmetric_v3);
    }, "allow_nonuniform_cell_length requires uniform t_bounds matching geometry.t_wall_mm"));
    CHECK(expect_throws_msg([&] {
        auto bad = cfg_l;
        bad.geometry.cell_length_mm = 7.1;
        (void)p::prepare_flow_case_3d({bad, std::nullopt}, opt_l, {}, p::CaseScope3D::symmetric_v3);
    }, "allow_nonuniform_cell_length requires geometry.L_cell_mm equal to mean(L_ctrl)"));

    // L1: compensated summation keeps 21x21x21 = 9261 constant 6.9 mm controls within 1e-12 mm of 6.9 mm.
    {
        auto cfg_kahan = cfg_l;
        cfg_kahan.geometry.cell_length_mm = 6.9;
        cfg_kahan.geometry.wall_thickness_mm = 0.45;
        std::vector<double> dec(9261 * 2, 0.45);
        std::fill_n(dec.begin(), 9261, 6.9);
        cfg_kahan.continuous = p::ContinuousControls3D{
            21, 21, 21, 1, false, {6.9, 6.9}, {0.45, 0.45}, std::move(dec),
        };
        const auto out_kahan = p::prepare_flow_case_3d({cfg_kahan, std::nullopt}, opt_l, {}, p::CaseScope3D::symmetric_v3);
        CHECK(out_kahan.prepared.sides[0].drag_evidence.geometry_application == "graded-l-per-cell-rule-c");
    }

    const p::PreparationOptions opt_bad_l{std::nullopt, true, false, false, true, false};
    const p::PreparationOptions opt_bad_lt1{std::nullopt, true, false, false, false, true};
    const p::PreparationOptions opt_bad_lt2{std::nullopt, true, false, true, false, true};
    const p::PreparationOptions opt_bad_lt3{std::nullopt, true, false, false, true, true};
    for (const auto& bad_opt : {opt_bad_l, opt_bad_lt1, opt_bad_lt3}) {
        CHECK(expect_throws_msg([&] {
            (void)p::prepare_flow_case_2d({cfg2, std::nullopt}, bad_opt, {});
        }, "allow_nonuniform_cell_length and allow_coupled_lt_sensitivity require per_cell_hx_transfer"));
    }
    const std::array<std::pair<p::PreparationOptions, const char*>, 4> bad_3d_opts{{
        {opt_bad_l, "require per_cell_hx_transfer=true"},
        {opt_bad_lt1, "require per_cell_hx_transfer=true"},
        {opt_bad_lt2, "allow_coupled_lt_sensitivity requires allow_nonuniform_cell_length=true"},
        {opt_bad_lt3, "require per_cell_hx_transfer=true"},
    }};
    for (const auto& entry : bad_3d_opts) {
        const auto& bad_opt = entry.first;
        const auto& expected_msg = entry.second;
        CHECK(expect_throws_msg([&] {
            (void)p::prepare_case_3d(cfg_l, bad_opt, {}, p::CaseScope3D::symmetric_v3);
        }, expected_msg));
        CHECK(expect_throws_msg([&] {
            (void)p::prepare_inlet_mass_capacities_3d(cfg_l, bad_opt, {}, p::CaseScope3D::symmetric_v3);
        }, expected_msg));
        // Must reject illegal options even when explicit_targets and stored mass flows are empty.
        CHECK(expect_throws_msg([&] {
            (void)p::resolve_inlet_flow_3d({cfg_l, std::nullopt}, bad_opt, {}, p::CaseScope3D::symmetric_v3);
        }, expected_msg));
        CHECK(expect_throws_msg([&] {
            (void)p::prepare_flow_case_3d({cfg_l, std::nullopt}, bad_opt, {}, p::CaseScope3D::symmetric_v3);
        }, expected_msg));
    }
    return 0;
}

}  // namespace

int main() {
    try {
        if (check_uniform_and_offset()) return 1;
        if (check_continuous_xy_and_xyz()) return 1;
        if (check_spatial_grid_cells()) return 1;
        if (check_per_cell_hx_transfer()) return 1;
    } catch (const std::exception& err) {
        std::fprintf(stderr, "3D preparation case smoke uncaught: %s\n", err.what());
        return 1;
    }
    std::puts("3D preparation C++ smoke: uniform, offset, continuous XY/XYZ, spatial grid and callbacks passed");
    return 0;
}
