#include "solver_plane_input.hpp"

#include <nanobind/stl/string.h>
#include <algorithm>
#include <limits>
#include <type_traits>

namespace tpmshx::bindings {
namespace {
nb::tuple group(nb::handle value, size_t size) {
    auto row = nb::cast<nb::tuple>(value, false);
    if (row.size() != size) throw nb::value_error("invalid number of saved 2D values");
    return row;
}

template<class T> T number(nb::handle value) {
    if (PyBool_Check(value.ptr())) throw nb::type_error("Boolean input is not a physical value");
    return nb::cast<T>(value, false);
}

template<class T, size_t N> void numbers(nb::handle value, T (&out)[N]) {
    auto row = group(value, N);
    for (size_t i = 0; i < N; ++i) out[i] = number<T>(row[i]);
}
}

stages::PlaneExperiment plane_experiment(nb::dict data) {
    stages::PlaneExperiment spec{};
    spec.topology = number<uint32_t>(data["topology"]);
    spec.geometry_mode = number<uint32_t>(data["mode"]);
    auto domain = nb::cast<nb::tuple>(data["domain"], false);
    if (domain.size() != 2 && domain.size() != 3) throw nb::value_error("invalid experimental domain");
    spec.domain_count = static_cast<uint32_t>(domain.size());
    for (size_t i = 0; i < domain.size(); ++i) spec.domain_m[i] = number<double>(domain[i]);
    spec.cell_length_mm = number<double>(data["cell"]);
    spec.wall_thickness_mm = number<double>(data["wall"]);
    spec.delta_levelset = number<double>(data["delta"]);
    numbers(data["fluids"], spec.fluids);
    auto flags = group(data["configured"], 2);
    for (size_t i = 0; i < 2; ++i) spec.configured_flow[i] = nb::cast<bool>(flags[i], false);
    numbers(data["velocity"], spec.velocity_m_s);
    return spec;
}

tpmshx_preparation_text_v1 PlaneInput::text(nb::handle value) {
    const auto& s = strings.emplace_back(nb::cast<std::string>(value, false));
    return {s.c_str(), s.size()};
}

tpmshx_preparation_array_v1 PlaneInput::array(nb::handle value) {
    auto a = nb::cast<Input>(value, false);
    if (reinterpret_cast<uintptr_t>(a.data()) % alignof(double))
        throw nb::value_error("saved 2D arrays must be aligned");
    owners.append(value);
    return {a.data(), a.size()};
}

tpmshx_preparation_sco2_nu_v2 PlaneInput::nu(nb::handle value) {
    auto row = group(value, 5), alpha = group(row[1], 2);
    tpmshx_preparation_sco2_nu_v2 selection{};
    selection.mode = nb::cast<bool>(row[0], false);
    for (size_t i = 0; i < 2; ++i) {
        selection.have_alpha[i] = !alpha[i].is_none();
        if (selection.have_alpha[i]) selection.alpha[i] = number<double>(alpha[i]);
    }
    selection.parameter_version = text(row[2]);
    selection.source = text(row[3]);
    selection.applicability = text(row[4]);
    return selection;
}

void PlaneInput::side(nb::dict data, size_t i) {
    auto& s = prepared.sides[i];
    auto& grid = saved.flow_grid[i];
    s.inlet.fluid = number<uint32_t>(data["fluid"]);
    s.inlet.port.direction = number<int32_t>(data["direction"]);
    s.inlet.port.uniform_inlet = nb::cast<bool>(data["uniform"], false);
    grid.direction = number<uint32_t>(data["grid_direction"]);
    numbers(data["bounds"], grid.bounds);
    std::copy_n(grid.bounds, 2, s.inlet_bounds);
    std::copy_n(grid.bounds + 2, 2, s.outlet_bounds);
    auto state = group(data["state"], 5);
    s.inlet.temperature_K = number<double>(state[0]);
    s.inlet.pressure_Pa = number<double>(state[1]);
    s.inlet.velocity_m_s = number<double>(state[2]);
    s.properties.mu = number<double>(state[3]);
    s.properties.fluid_conductivity_W_mK = number<double>(state[4]);
    auto drag = group(data["drag"], 4);
    s.drag_evidence.scale_permeability = number<double>(drag[0]);
    s.drag_evidence.scale_forchheimer = number<double>(drag[1]);
    s.seed_permeability_m2 = number<double>(drag[2]);
    s.seed_forchheimer_per_m = number<double>(drag[3]);
    auto axes = group(data["axes"], 2), rows = group(data["rows"], 2), local = group(data["local"], 2);
    grid.cross = array(axes[0]);
    grid.stream = array(axes[1]);
    s.row_permeability = array(rows[0]);
    s.row_forchheimer = array(rows[1]);
    if (!local[0].is_none()) s.permeability = array(local[0]);
    if (!local[1].is_none()) s.forchheimer = array(local[1]);
    auto openings = group(data["openings"], 4);
    s.inlet_geometry = array(openings[0]);
    s.outlet_geometry = array(openings[1]);
    s.inlet_profile = array(openings[2]);
    s.outlet_profile = array(openings[3]);
}

void PlaneInput::range(nb::dict data) {
    auto& r = ranges.emplace_back();
    auto& source = sources.emplace_back();
    for (nb::handle item : nb::cast<nb::tuple>(data["source"], false)) source.push_back(text(item));
    r.source = source.data();
    r.source_count = source.size();
    auto& shape = shapes.emplace_back();
    for (nb::handle item : nb::cast<nb::tuple>(data["shape"], false)) shape.push_back(number<size_t>(item));
    r.shape = shape.data();
    r.rank = shape.size();
    r.side = text(data["side"]);
    r.stage = text(data["stage"]);
    r.layout = text(data["layout"]);
    r.quantity = text(data["quantity"]);
    r.unit = text(data["unit"]);
    numbers(data["bounds"], r.bounds);
    captured.push_back(nb::cast<bool>(data["captured"], false));
    if (!captured.back()) return;
    auto counts = group(data["counts"], 4);
    auto& sample = r.sample;
    sample.low = number<size_t>(counts[0]);
    sample.high = number<size_t>(counts[1]);
    sample.size = number<size_t>(counts[2]);
    sample.nonfinite = number<size_t>(counts[3]);
    if (data.contains("minimum")) {
        auto lo = group(data["minimum"], 2), hi = group(data["maximum"], 2);
        sample.have_finite = 1;
        sample.minimum = number<double>(lo[0]);
        sample.minimum_index = number<size_t>(lo[1]);
        sample.maximum = number<double>(hi[0]);
        sample.maximum_index = number<size_t>(hi[1]);
    }
}

void PlaneInput::options(nb::dict data) {
    const auto count = [&](const char* key) -> tpmshx_stage_size_option_v1 {
        return data.contains(key) ? tpmshx_stage_size_option_v1{1, number<size_t>(data[key])} : tpmshx_stage_size_option_v1{};
    };
    const auto scalar = [&](const char* key) -> tpmshx_stage_double_option_v1 {
        return data.contains(key) ? tpmshx_stage_double_option_v1{1, number<double>(data[key])} : tpmshx_stage_double_option_v1{};
    };
    auto& o = request;
    o.max_iter_simple = count("max_iter_simple");
    o.max_outer_ltne = count("max_outer_ltne");
    o.energy_iterations = count("ltne_enthalpy_outer");
    o.energy_sweeps = count("ltne_enthalpy_nsweep");
    o.outer_tol_K = scalar("outer_tol_K");
    o.simple_velocity_relaxation = scalar("simple_velocity_relaxation");
    o.mom_tol = scalar("mom_tol");
    o.mass_local_tol = scalar("mass_local_tol");
    o.mass_global_tol = scalar("mass_global_tol");
    o.solid_seed_K = scalar("solid_seed_K");
    o.energy_omega = scalar("ltne_enthalpy_omega");
    o.energy_update_tolerance = scalar("ltne_enthalpy_tol");
    o.energy_coupled_tolerance = scalar("ltne_enthalpy_coupled_energy_tol");
    o.energy_equation_tolerance = scalar("ltne_enthalpy_equation_energy_tol");
    if (data.contains("pressure_shooting")) {
        o.have_pressure_shooting = 1;
        o.pressure_shooting = nb::cast<bool>(data["pressure_shooting"], false);
    }
    if (data.contains("convergence_mode")) o.convergence_mode = text(data["convergence_mode"]).data;
    if (data.contains("envelope_mode")) o.envelope_mode = text(data["envelope_mode"]).data;
    if (data.contains("energy")) {
        auto pair = group(data["energy"], 2);
        energy = {number<uint32_t>(pair[0]), number<double>(pair[1])};
        o.energy = &energy;
    }
    if (data.contains("model_h")) {
        auto h = group(data["model_h"], 3);
        o.model_h = {number<size_t>(h[0]), number<double>(h[1]), number<double>(h[2])};
    }
    if (data.contains("require_enthalpy_update_on_temperature"))
        o.require_enthalpy_update_on_temperature = nb::cast<bool>(data["require_enthalpy_update_on_temperature"], false);
}

PlaneInput::PlaneInput(nb::dict data, nb::dict settings) {
    saved.prepared = &prepared;
    auto& p = prepared;
    p.abi_version = p.input.abi_version = TPMSHX_PREPARATION_CASE_ABI_VERSION;
    p.struct_size = sizeof(p);
    p.input.struct_size = sizeof(p.input);
    auto widths = group(data["widths"], 2);
    p.dx = array(widths[0]);
    p.dy = array(widths[1]);
    p.nx = p.dx.size;
    p.ny = p.dy.size;
    p.input.topology = number<uint32_t>(data["topology"]);
    p.input.geometry_mode = number<uint32_t>(data["mode"]);
    p.input.df_mode = number<uint32_t>(data["df_mode"]);
    p.input.delta_levelset = number<double>(data["delta"]);
    auto geo = group(data["geometry"], 7);
    p.cell_length_m = number<double>(geo[0]);
    p.wall_thickness_m = number<double>(geo[1]);
    p.epsilon = number<double>(geo[2]);
    p.hydraulic_radius_m = number<double>(geo[3]);
    p.area_density_per_m = number<double>(geo[4]);
    p.hydraulic_diameter_m = number<double>(geo[5]);
    p.split_a = number<double>(geo[6]);
    numbers(data["lengths"], saved.lengths_m);
    for (auto [key, value] : nb::cast<nb::dict>(data["design"], false)) {
        const std::string name = nb::cast<std::string>(key, false);
        const auto field = array(value);
        if (name == "L_field_m") p.cell_length = field;
        else if (name == "t_field_m") p.wall_thickness = field;
        else if (name == "eps_arr") p.total_porosity = field;
        else if (name == "K_ss_arr") p.solid_conductivity = field;
        else if (name == "r_h_arr") p.hydraulic_radius = field;
        else additional.push_back({text(key), field});
    }
    saved.additional_fields = additional.data();
    saved.additional_count = additional.size();
    if (!data["fields"].is_none()) {
        auto fields = group(data["fields"], 2);
        saved.area_density_per_m = array(fields[0]);
        saved.hydraulic_diameter_m = array(fields[1]);
    }
    if (!data["side_geometry"].is_none()) {
        auto sides = group(data["side_geometry"], 2);
        saved.have_side_geometry = 1;
        for (size_t i = 0; i < 2; ++i) numbers(sides[i], saved.side_geometry[i]);
    }
    if (!data["conductivity"].is_none()) {
        auto fields = group(data["conductivity"], 2);
        for (size_t i = 0; i < 2; ++i) saved.fluid_conductivity[i] = array(fields[i]);
    }
    auto sides = group(data["sides"], 2), models = group(data["models"], 4);
    for (size_t i = 0; i < 2; ++i) side(nb::cast<nb::dict>(sides[i], false), i);
    p.sco2_nu = nu(data["nu"]);
    for (size_t i = 0; i < 4; ++i) {
        auto model = group(models[i], 4);
        p.models[i].name = text(model[0]);
        p.models[i].version = text(model[1]);
        if (i < 2) {
            p.models[i].side = {i ? "B" : "A", 1};
            saved.resource_fluids[i] = text(model[2]);
            saved.resource_nu[i] = nu(model[3]);
        }
        if (i == 3) saved.resource_topology = text(model[2]);
    }
    for (nb::handle item : nb::cast<nb::tuple>(data["notices"], false)) notices.push_back(text(item));
    p.notices = notices.data();
    p.notice_count = notices.size();
    for (nb::handle item : nb::cast<nb::list>(data["ranges"], false)) range(nb::cast<nb::dict>(item, false));
    p.ranges = ranges.data();
    p.range_count = ranges.size();
    saved.range_captured = captured.data();
    saved.inlet_recorded = nb::cast<bool>(data["inlet_recorded"], false);
    if (!data["experiment"].is_none()) saved.experiment = plane_experiment(nb::cast<nb::dict>(data["experiment"], false));
    options(settings);
}
}  // namespace tpmshx::bindings
