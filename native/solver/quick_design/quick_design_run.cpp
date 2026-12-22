#include "quick_design/quick_design_stage.hpp"
#include "thermal/closure_evidence_c_views.hpp"
#include "thermal/closure_ranges.hpp"
#include "stage/execution_report.hpp"
#include "stage/stage_records.hpp"
#include "stage/buffer_checks.hpp"
#include "tpmshx/diagnostic_codes.hpp"
#include "stage/stage_algorithms.hpp"

namespace tpmshx::stages {
namespace {
constexpr const char* names[]{"Ta","Tb","Ts","ucA","vcA","wcA","ucB","vcB","wcB",
    "K_ffA","K_ffB","K_ss","h_vA","h_vB","eps"};
constexpr const char* units[]{"K","K","K","m/s","m/s","m/s","m/s","m/s","m/s",
    "W/(m K)","W/(m K)","W/(m K)","W/(m3 K)","W/(m3 K)","1"};

unsigned select(const std::string& name, std::initializer_list<std::string_view> choices, const char* error) {
    const auto found = std::find(choices.begin(), choices.end(), name);
    if (found == choices.end()) throw std::invalid_argument(error);
    return static_cast<unsigned>(found - choices.begin());
}

std::vector<double> copy(ArrayView<const double> source, std::size_t expected) {
    solver::buffers::require_buffer(source.data, source.size);
    if (source.size != expected) throw std::invalid_argument("quick-design prepared array has the wrong extent");
    return {source.data, source.data + source.size};
}

std::vector<QuickRange> pass_ranges(const QuickDesignPassSide& pass, Fluid fluid, Topology topology,
                                    std::size_t index, std::size_t side) {
    std::vector<RangeObservation> samples;
    const auto* stage = index ? "design-mean-pass" : "design-inlet-pass";
    const auto add = [&](RangeObservation row, double scalar) {
        observe_range_value(row, scalar, 0);
        samples.push_back(std::move(row));
    };
    const auto properties = [&](const char* context, double temperature) {
        const auto property = [&](const char* name) {
            add(closure_ranges::property(fluid, name, side, "property", context, "scalar", {}), temperature);
        };
        if (fluid == Fluid::water) property("density");
        property("viscosity"); property("conductivity"); property("cp");
    };
    if (fluid == Fluid::air || fluid == Fluid::water) properties(stage, pass.evaluation_temperature);
    if (fluid == Fluid::water)
        properties("design-nu-representative-pr", model_coefficients::water_nu_reference_state[0]);
    add(closure_ranges::nu(fluid, topology, side, "nu", stage, "scalar", {}), pass.reynolds);

    std::vector<tpmshx_range_observation_v1> views;
    for (const auto& sample : samples) views.push_back(range_observation_view(sample));
    StageRangeRecords records;
    records.capture(views.data(), views.size());
    std::vector<QuickRange> output;
    for (std::size_t i = 0; i < samples.size(); ++i) {
        const auto& row = records.rows[i];
        output.push_back({std::move(samples[i]), row.label, row.quantity, row.unit, row.source_count});
    }
    return output;
}

void execute(SavedQuickCase& input, QuickRun& run) {
    const auto topology = static_cast<Topology>(select(input.topology, {"Diamond","Gyroid"},
        "unsupported quick-design topology"));
    constexpr auto model_error = "unsupported quick-design arrangement or property model";
    const auto arrangement = static_cast<QuickDesignArrangement>(select(input.arrangement, {"cross","counter"}, model_error));
    const auto properties = static_cast<QuickDesignProperties>(select(input.property_mode, {"const","mean"}, model_error));
    const bool cross = arrangement == QuickDesignArrangement::cross;
    if (input.direction != (cross ? 2u : 1u))
        throw std::invalid_argument("quick-design flow direction disagrees with arrangement");
    for (std::size_t i = 0; i < 2; ++i)
        input.sides[i].fluid = static_cast<Fluid>(select(input.fluids[i], {"air","water","sco2"}, "unsupported quick-design fluid"));

    auto& grid = input.grid;
    const bool plane = grid.nz == 1;
    const auto tol = input.tolerance;
    if (!std::isfinite(tol) || tol <= 0.) throw std::invalid_argument("quick-design tol must be finite and positive");
    auto& control = input.control;
    control.q_relative_tolerance = input.relative_tolerance ? *input.relative_tolerance :
        (plane ? std::min(tol*2e-3,1e-3) : std::max(tol*10.,1e-4));
    control.chunk_iterations = input.chunk.value_or(plane ? 500u : 250u);
    const std::size_t count = solver::buffers::product(solver::buffers::product(grid.nx, grid.ny), grid.nz);
    if (!count) throw std::invalid_argument("quick-design state disagrees with prepared grid");

    // The driver reads a fixed copy during progress and cancellation callbacks.
    auto dx = copy(grid.dx, grid.nx), dy = copy(grid.dy, grid.ny), dz = copy(grid.dz, grid.nz);
    grid.dx = {dx.data(), dx.size()}; grid.dy = {dy.data(), dy.size()}; grid.dz = {dz.data(), dz.size()};
    auto& geometry = input.geometry;
    auto& fields = run.fields;
    for (std::size_t i = 0; i < fields.size(); ++i) {
        fields[i].name = names[i];
        fields[i].unit = units[i];
    }
    auto& epsilon = fields[14].values;
    auto& solid = fields[11].values;
    epsilon = copy(geometry.epsilon, count);
    solid = copy(geometry.k_ss, count);
    auto epsilon_a = copy(geometry.epsilon_a, count);
    geometry.epsilon = {epsilon.data(), count};
    geometry.epsilon_a = {epsilon_a.data(), count};
    geometry.k_ss = {solid.data(), count};
    for (std::size_t i = 0; i < 3; ++i) {
        if (control.warm_start) fields[i].values = copy(input.initial[i], count);
        else fields[i].values.assign(count, 0.);
    }
    auto models = quick_models(input);
    const TemperatureStateView state{{fields[0].values.data(),count},{fields[1].values.data(),count},{fields[2].values.data(),count}};
    solve_quick(input, topology, arrangement, properties, state, run);
    if (run.status) return;
    const auto& raw = run.raw;
    if (raw.stop == TemperatureStop::cancelled) { run.fail(6, "Solver cancelled by user"); return; }
    const std::size_t expected = properties == QuickDesignProperties::mean ? 2 : 1;
    if (raw.stop > TemperatureStop::budget_exhausted || raw.completed_passes != expected)
        throw std::runtime_error("native Quick Design returned an invalid pass/status contract");
    Report::List passes, notices;
    for (std::size_t i = 0; i < raw.completed_passes; ++i) {
        const auto& pass = raw.passes[i];
        passes.emplace_back(Report::Object{{"pass",i ? "mean" : "inlet"},{"converged",pass.thermal.stop == TemperatureStop::converged},
            {"delegated_to_2d",plane}});
        for (std::size_t side = 0; side < 2; ++side)
            run.ranges[i][side] = pass_ranges(pass.sides[side], input.sides[side].fluid, topology, i, side);
    }
    const auto& last = raw.passes[raw.completed_passes-1];
    if (raw.stop != TemperatureStop::converged)
        notices.emplace_back(Report::Object{{"code",diagnostic::quick_thermal_budget},{"stage","final_thermal"},
            {"source",Report::List{"thermal_pass"}},{"pass",raw.completed_passes > 1 ? "mean" : "inlet"},
            {"stop",static_cast<unsigned>(raw.stop)},{"iterations",last.thermal.iterations}});
    const auto& a = last.sides[0];
    const auto& b = last.sides[1];
    const double uniform[]{a.speed,0.,0.,cross ? 0. : -b.speed,cross ? b.speed : 0.,0.,a.conductivity,b.conductivity};
    for (std::size_t i = 0; i < 8; ++i) fields[i+3].values.assign(count, uniform[i]);
    fields[12].values.assign(count, a.hv);
    fields[13].values.assign(count, b.hv);
    run.algorithm = raw.used_coupled_temperature ? "quick_fv_cc2d_tminmod_newton_gmres_ilut_v1" :
        temperature_algorithm(plane ? TPMSHX_TEMPERATURE_CC_2D : TPMSHX_TEMPERATURE_CC_3D);
    auto settings = effective_settings(input, run, std::move(models));
    run.report = result::stage::json(Report::Object{{"effective_settings",std::move(settings)},
        {"passes",std::move(passes)},{"notices",std::move(notices)}});
}
}  // namespace

void QuickRun::run(SavedQuickCase& input) {
    try {
        execute(input, *this);
    } catch (const std::invalid_argument& problem) {
        fail(1, problem.what());
    } catch (const std::exception& problem) {
        fail(5, problem.what());
    } catch (...) {
        fail(5, "unknown quick-design stage failure");
    }
}
}  // namespace tpmshx::stages
