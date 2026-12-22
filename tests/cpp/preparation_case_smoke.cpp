#include "tpmshx/preparation_case.hpp"
#include "../../native/preprocess/scalar_cache.hpp"
#include "../../native/preprocess/sigmoid_preparation.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using std::fabs;
using std::isfinite;
namespace p = tpmshx::preparation;

#define CHECK(test) do { if (!(test)) { std::fprintf(stderr, "2D preparation case smoke failed at line %d\n", __LINE__); return 1; } } while (0)

namespace {

p::CaseInput2D base_input() {
    p::CaseInput2D value{};
    value.grid = {.12, .06, 8, 6};
    value.geometry = {tpmshx::Topology::diamond, 6., .4, 16., 0.};
    value.sides[0] = {tpmshx::Fluid::air, 5., 450., 2e5, {0, .03, .02, .03, .02, false}, std::nullopt};
    value.sides[1] = {tpmshx::Fluid::air, 4., 310., 2e5, {2, .03, .02, .03, .02, false}, std::nullopt};
    value.physical_depth_m = .04;
    value.geometry_mode = 0;
    value.df_mode = 0;
    return value;
}

struct AbortSignal {};

struct CallbackLog {
    std::size_t events = 0;
    std::size_t host_calls = 0;
    std::size_t grid_calls = 0;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> host_stages;
    std::size_t ranges = 0;
    std::size_t cached_ranges = 0;
    std::size_t notices = 0;
    bool abort_on_first_event = false;
    bool abort_on_grid = false;
};

void on_event(void* ctx, const p::PreparationEvent&) {
    auto& log = *static_cast<CallbackLog*>(ctx);
    ++log.events;
    if (log.abort_on_first_event) throw AbortSignal{};
}

void on_host(void* ctx, std::uint32_t stage, std::uint32_t side) {
    auto& log = *static_cast<CallbackLog*>(ctx);
    ++log.host_calls;
    log.host_stages.emplace_back(stage, side);
    if (log.abort_on_grid && stage == 3) throw AbortSignal{};
}

void on_grid(void* ctx) {
    auto& log = *static_cast<CallbackLog*>(ctx);
    ++log.grid_calls;
    log.host_stages.emplace_back(3u, 2u);
    if (log.abort_on_grid) throw AbortSignal{};
}

void on_range(void* ctx, const p::PreparationRange&, bool cached, std::optional<double>) {
    auto& log = *static_cast<CallbackLog*>(ctx);
    ++log.ranges;
    if (cached) ++log.cached_ranges;
}

void on_notice(void* ctx, std::uint32_t, std::uint32_t, double, const std::string&) {
    auto& log = *static_cast<CallbackLog*>(ctx);
    ++log.notices;
}

p::PreparationCallbacks make_callbacks(CallbackLog& log) {
    return {on_event, &log, on_host, on_range, on_notice, on_grid};
}

int check_uniform_and_callbacks() {
    auto cfg = base_input();
    cfg.offset_scope = true;
    const p::PreparationOptions allow{std::nullopt, true, false};
    CallbackLog log;
    const auto cb = make_callbacks(log);
    const auto out = p::prepare_flow_case_2d({cfg, std::nullopt}, allow, cb);
    CHECK(out.prepared.grid.nx == 8 && out.prepared.grid.ny == 6);
    const std::size_t cells = out.prepared.grid.nx * out.prepared.grid.ny;
    CHECK(out.prepared.cell_length.size() == cells);
    CHECK(out.prepared.total_porosity.size() == cells);
    CHECK(out.prepared.solid_conductivity.size() == cells);
    CHECK(out.prepared.sides[0].properties.rho > 0. && out.prepared.sides[1].properties.rho > 0.);
    CHECK(log.host_calls == 1 && log.grid_calls == 1 && log.host_stages.size() == 2);
    CHECK(log.host_stages[0] == std::make_pair(0u, 2u) && log.host_stages[1] == std::make_pair(3u, 2u));
    CHECK(log.ranges >= 1);

    // Native 2D port half-window check rejects asymmetric zero/positive widths.
    auto bad_port = base_input();
    bad_port.sides[0].port.inlet_width_m = 0.02;
    bad_port.sides[0].port.outlet_width_m = 0.0;
    bool half_window_rejected = false;
    try {
        (void)p::prepare_flow_case_2d({bad_port, std::nullopt}, allow);
    } catch (const std::exception& err) {
        half_window_rejected = std::string(err.what()).find("both be positive") != std::string::npos;
    }
    CHECK(half_window_rejected);

    auto uniform_cfg = base_input();
    uniform_cfg.grid = {.12, .06, 32, 32};
    uniform_cfg.sides[0].port = {0, .03, .06, .03, .06, false};
    uniform_cfg.sides[1].port = {2, .06, .12, .06, .12, false};
    uniform_cfg.offset_scope = true;
    const auto uniform_out = p::prepare_flow_case_2d({uniform_cfg, std::nullopt}, allow);
    CHECK(uniform_out.prepared.grid.nx == 32 && uniform_out.prepared.grid.ny == 32);
    for (double dx : uniform_out.prepared.grid.dx) CHECK(dx == .12 / 32);
    for (double dy : uniform_out.prepared.grid.dy) CHECK(dy == .06 / 32);

    // Abort from callback unwinds cleanly.
    CallbackLog abort_log;
    abort_log.abort_on_grid = true;
    const auto abort_cb = make_callbacks(abort_log);
    bool aborted = false;
    try {
        (void)p::prepare_flow_case_2d({cfg, std::nullopt}, allow, abort_cb);
    } catch (const AbortSignal&) {
        aborted = true;
    }
    CHECK(aborted && abort_log.grid_calls == 1);

    // Capacity query and mass-flow resolution make no host calls and keep exact speed equality.
    auto mass_cfg = base_input();
    CallbackLog cap_log;
    const auto caps = p::prepare_inlet_mass_capacities_2d(mass_cfg, allow, make_callbacks(cap_log));
    CHECK(caps.have_capacities && caps.capacities[0] > 0. && caps.capacities[1] > 0.);
    CHECK(cap_log.host_calls == 0);
    const std::array<double, 2> targets{0.01, 0.02};
    const std::array<double, 2> expected_speeds{targets[0] / caps.capacities[0], targets[1] / caps.capacities[1]};
    CallbackLog res_log;
    const auto resolved = p::resolve_inlet_flow_2d({mass_cfg, targets}, allow, make_callbacks(res_log));
    CHECK(res_log.host_calls == 0);
    CHECK(resolved.speeds[0] == expected_speeds[0] && resolved.speeds[1] == expected_speeds[1]);
    const auto prepared_mass = p::prepare_flow_case_2d({mass_cfg, targets}, allow);
    CHECK(prepared_mass.prepared.sides[0].inlet.velocity_m_s == expected_speeds[0]);
    CHECK(prepared_mass.prepared.sides[1].inlet.velocity_m_s == expected_speeds[1]);
    return 0;
}

int check_fluids_and_cache() {
    const p::PreparationOptions allow{std::nullopt, true, false};
    p::clear_scalar_cache(TPMSHX_PREPARATION_CACHE_INLET);
    p::clear_scalar_cache(TPMSHX_PREPARATION_CACHE_GEOMETRY);
    auto cfg = base_input();
    cfg.offset_scope = true;
    CallbackLog log1;
    (void)p::prepare_flow_case_2d({cfg, std::nullopt}, allow, make_callbacks(log1));
    const auto first_info = p::scalar_cache_info(TPMSHX_PREPARATION_CACHE_INLET);
    CHECK(first_info.misses >= 2);
    CallbackLog log2;
    (void)p::prepare_flow_case_2d({cfg, std::nullopt}, allow, make_callbacks(log2));
    const auto second_info = p::scalar_cache_info(TPMSHX_PREPARATION_CACHE_INLET);
    CHECK(second_info.hits > first_info.hits && log2.cached_ranges >= 1);

    // Water, sCO2, CO2 dual-fluid cases.
    for (auto fluid_b : {tpmshx::Fluid::water, tpmshx::Fluid::sco2, tpmshx::Fluid::co2}) {
        auto fcfg = base_input();
        fcfg.offset_scope = true;
        fcfg.sides[1].fluid = fluid_b;
        fcfg.sides[1].temperature_K = (fluid_b == tpmshx::Fluid::water) ? 310. : 340.;
        fcfg.sides[1].pressure_Pa = (fluid_b == tpmshx::Fluid::water) ? 2e5 : 9e6;
        const auto out = p::prepare_flow_case_2d({fcfg, std::nullopt}, allow);
        CHECK(isfinite(out.prepared.sides[1].properties.rho) && out.prepared.sides[1].properties.rho > 0.);
        CHECK(out.prepared.evidence.co2_geometry == (fluid_b == tpmshx::Fluid::co2));
    }
    return 0;
}

int check_continuous() {
    const p::PreparationOptions allow{std::nullopt, true, false};
    auto cfg = base_input();
    cfg.geometry_mode = 1;
    cfg.geometry.topology = tpmshx::Topology::gyroid;
    p::ContinuousControls2D ctrl{};
    ctrl.nx = 3;
    ctrl.ny = 3;
    ctrl.order = 2;
    ctrl.symmetric_y = true;
    ctrl.cell_bounds_mm = {4., 8.};
    ctrl.wall_bounds_mm = {.3, .6};
    ctrl.decision_mm.assign(12, 5.5);
    for (std::size_t i = 6; i < 12; ++i) ctrl.decision_mm[i] = .45;
    cfg.continuous = ctrl;
    const auto out = p::prepare_flow_case_2d({cfg, std::nullopt}, allow);
    const std::size_t cells = out.prepared.grid.nx * out.prepared.grid.ny;
    CHECK(out.prepared.area_density.size() == cells);
    CHECK(out.prepared.hydraulic_diameter.size() == cells);
    CHECK(out.prepared.design_pore_porosity.size() == cells);
    CHECK(out.prepared.fluid_conductivity[0].size() == cells);
    CHECK(out.prepared.sides[0].permeability.size() == cells);
    return 0;
}

int check_zoned_and_stripe() {
    const p::PreparationOptions allow{std::nullopt, true, false};
    p::ZonedFlowRequest2D req{};
    req.input.input = base_input();
    req.input.input.geometry_mode = 2;
    req.input.input.offset_scope = true;
    req.input.kind = 0;
    req.input.axis = 0;
    req.input.regions = {
        {"zone_0", {0., .5, 0., 0.}, 6., .4},
        {"zone_1", {.5, 1., 0., 0.}, 7., .5},
    };
    req.input.spatial_model = p::SpatialModel2D{16., true, false};
    req.explicit_targets = std::array<double, 2>{0.01, 0.02};
    const auto zoned_flow = p::resolve_zoned_inlet_flow_2d(req, allow);
    const auto stripe = p::prepare_stripe_flow_case_2d(req, allow);
    const std::size_t cells = stripe.zoned.prepared.prepared.grid.nx * stripe.zoned.prepared.prepared.grid.ny;
    CHECK(stripe.zoned.prepared.zone_id.size() == cells);
    CHECK(stripe.zoned.prepared.zone_id[0] == 0 && stripe.zoned.prepared.zone_id[cells - 1] == 1);
    CHECK(stripe.zoned.prepared.thermal_porosity.size() == cells);
    CHECK(stripe.zoned.prepared.volumetric_transfer[0].size() == cells);
    for (std::size_t c = 0; c < cells; ++c) {
        CHECK(isfinite(stripe.zoned.prepared.design_pore_porosity[c]) && stripe.zoned.prepared.design_pore_porosity[c] > 0.);
        CHECK(isfinite(stripe.zoned.prepared.volumetric_transfer[0][c]) && stripe.zoned.prepared.volumetric_transfer[0][c] > 0.);
    }
    CHECK(stripe.zoned.prepared.prepared.sides[0].inlet.velocity_m_s == zoned_flow.flow.speeds[0]);
    CHECK(stripe.zoned.prepared.prepared.sides[1].inlet.velocity_m_s == zoned_flow.flow.speeds[1]);
    CHECK(!stripe.zoned.prepared.prepared.thermal_sides.has_value());
    CHECK(stripe.zoned.prepared.prepared.sides[0].row_permeability.size() == stripe.zoned.prepared.prepared.grid.nx);
    CHECK(stripe.zoned.prepared.prepared.sides[0].permeability.empty());
    CHECK(stripe.region_hydraulic_radii_m.size() == 2);
    CHECK(stripe.region_hydraulic_radii_m[0] > 0. && stripe.region_hydraulic_radii_m[1] > 0.);

    // Rectangle zoned case fails prepare_stripe_flow_case_2d but succeeds prepare_zoned_flow_case_2d.
    req.input.kind = 1;
    req.input.axis = 0;
    req.input.regions = {
        {"rect_0", {0., 1., 0., .5}, 6., .4},
        {"rect_1", {0., 1., .5, 1.}, 7., .5},
    };
    bool threw = false;
    try {
        (void)p::prepare_stripe_flow_case_2d(req, allow);
    } catch (const std::invalid_argument& err) {
        threw = std::string(err.what()).find("stripe regions") != std::string::npos;
    }
    CHECK(threw);
    const auto rect = p::prepare_zoned_flow_case_2d(req, allow);
    CHECK(rect.prepared.zone_id.size() == cells);

    auto no_pore = req;
    no_pore.input.regions = {{"no_pore", {0., 1., 0., 1.}, 2., 1.}};
    bool no_pore_threw = false;
    try {
        (void)p::prepare_zoned_flow_case_2d(no_pore, allow);
    } catch (const std::invalid_argument& err) {
        no_pore_threw = std::string(err.what()) ==
            "Wall thickness must satisfy 2*t < L, with usable pore space (t=1.0mm, L=2.0mm)";
    }
    CHECK(no_pore_threw);
    return 0;
}

int check_sigmoid_resume() {
    const p::PreparationOptions allow{std::nullopt, true, false};
    p::clear_scalar_cache(TPMSHX_PREPARATION_CACHE_SIGMOID);
    p::ZonedFlowRequest2D req{};
    req.input.input = base_input();
    req.input.input.geometry.topology = tpmshx::Topology::gyroid;
    req.input.input.geometry_mode = 2;
    req.input.input.offset_scope = true;
    req.input.kind = 1;
    req.input.axis = 0;
    req.input.spatial_model = p::SpatialModel2D{16., true, true};
    req.input.regions = {{"sig_all", {0., 1., 0., 1.}, 6., .45}};
    p::SigmoidInput2D sig{};
    sig.controls.decision_mm.resize(36);
    for (std::size_t i = 0; i < 18; ++i) {
        sig.controls.decision_mm[i * 2] = 6.0;
        sig.controls.decision_mm[i * 2 + 1] = 0.45;
    }
    sig.controls.inlet_transition = .2;
    sig.controls.outlet_transition = .2;
    req.input.sigmoid = sig;

    auto pending = p::start_zoned(req, p::ZonedOperation::prepare, allow, {}, true);
    CHECK(!pending.requested_axes.cell_mm.empty() && !pending.requested_axes.wall_mm.empty());

    // Build synthetic matching LUT arrays (fast, avoids expensive 256^3 voxelization in smoke).
    const auto& cell_ax = pending.requested_axes.cell_mm;
    const auto& wall_ax = pending.requested_axes.wall_mm;
    const std::size_t n = cell_ax.size() * wall_ax.size();
    std::vector<double> por(n, 0.72), area(n, 500.0);

    // Wrong topology rejected without consuming pending.
    bool wrong_topo = false;
    try {
        (void)p::resolve_sigmoid_resume_raw(
            pending, tpmshx::Topology::diamond, 256,
            {cell_ax.data(), cell_ax.size()}, {wall_ax.data(), wall_ax.size()},
            {por.data(), por.size()}, {area.data(), area.size()}, 1, 1);
    } catch (const std::invalid_argument&) {
        wrong_topo = true;
    }
    CHECK(wrong_topo && !pending.requested_axes.cell_mm.empty());

    // Wrong resolution rejected without consuming pending.
    bool wrong_res = false;
    try {
        (void)p::resolve_sigmoid_resume_raw(
            pending, tpmshx::Topology::gyroid, 128,
            {cell_ax.data(), cell_ax.size()}, {wall_ax.data(), wall_ax.size()},
            {por.data(), por.size()}, {area.data(), area.size()}, 1, 1);
    } catch (const std::invalid_argument&) {
        wrong_res = true;
    }
    CHECK(wrong_res);

    // Nonfinite value rejected.
    por[0] = NAN;
    bool nonfinite = false;
    try {
        (void)p::resolve_sigmoid_resume_raw(
            pending, tpmshx::Topology::gyroid, 256,
            {cell_ax.data(), cell_ax.size()}, {wall_ax.data(), wall_ax.size()},
            {por.data(), por.size()}, {area.data(), area.size()}, 1, 1);
    } catch (const std::invalid_argument&) {
        nonfinite = true;
    }
    CHECK(nonfinite);
    por[0] = 0.72;

    // Matching raw resume succeeds and finishes the sigmoid case.
    pending.table = p::resolve_sigmoid_resume_raw(
        pending, tpmshx::Topology::gyroid, 256,
        {cell_ax.data(), cell_ax.size()}, {wall_ax.data(), wall_ax.size()},
        {por.data(), por.size()}, {area.data(), area.size()}, 1, 1);
    const auto finished = p::finish_zoned(std::move(pending), {});
    CHECK(!finished.prepared.thermal_porosity.empty());
    CHECK(isfinite(finished.prepared.thermal_porosity[0]));
    return 0;
}

int check_offset() {
    const p::PreparationOptions allow{std::nullopt, true, false};
    auto cfg = base_input();
    cfg.geometry.topology = tpmshx::Topology::gyroid;
    cfg.geometry.delta_levelset = 0.1;
    cfg.offset_scope = true;
    const auto out = p::prepare_flow_case_2d({cfg, std::nullopt}, allow);
    CHECK(out.prepared.split_a > 0. && out.prepared.split_a < 1. && out.prepared.split_a != 0.5);
    CHECK(out.prepared.thermal_sides.has_value());
    for (std::size_t side = 0; side < 2; ++side) {
        const auto& g = (*out.prepared.thermal_sides)[side];
        CHECK(isfinite(g.area) && g.area > 0.);
        CHECK(isfinite(g.diameter) && g.diameter > 0.);
        CHECK(isfinite(g.reference_area) && g.reference_area > 0.);
        CHECK(isfinite(g.reference_diameter) && g.reference_diameter > 0.);
    }
    return 0;
}

}  // namespace

int main() {
    try {
        if (check_uniform_and_callbacks()) return 1;
        if (check_fluids_and_cache()) return 1;
        if (check_continuous()) return 1;
        if (check_zoned_and_stripe()) return 1;
        if (check_sigmoid_resume()) return 1;
        if (check_offset()) return 1;
    } catch (const std::exception& err) {
        std::fprintf(stderr, "2D preparation case smoke uncaught: %s\n", err.what());
        return 1;
    }
    std::puts("2D preparation C++ smoke: uniform, fluids, cache, continuous, zoned, stripe, sigmoid resume and offset passed");
    return 0;
}
