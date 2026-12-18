#include "solver_volume_input.hpp"

#include <nanobind/stl/string.h>
#include <algorithm>
#include <cstdint>

namespace tpmshx::bindings {
namespace {
nb::tuple group(nb::handle value, size_t size) {
    auto row = nb::cast<nb::tuple>(value, false);
    if (row.size() != size) throw nb::value_error("invalid number of saved 3D values");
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
}  // namespace

tpmshx_preparation_text_v1 VolumeInputHolder::text(nb::handle value) {
    const auto& s = strings.emplace_back(nb::cast<std::string>(value, false));
    return {s.c_str(), s.size()};
}

tpmshx_preparation_array_v1 VolumeInputHolder::prep_array(nb::handle value) {
    if (!PyObject_CheckBuffer(value.ptr()))
        throw nb::type_error("saved 3D arrays must support the Python buffer protocol");
    PyObject* view = PyMemoryView_FromObject(value.ptr());
    if (!view) throw nb::python_error();
    auto holder = nb::steal<nb::object>(view);
    auto a = nb::cast<Input>(holder, false);
    if (reinterpret_cast<uintptr_t>(a.data()) % alignof(double))
        throw nb::value_error("saved 3D arrays must be aligned");
    const double* data = a.data();
    const size_t size = a.size();
    owners.append(std::move(holder));
    return {data, size};
}

stages::VolumeArray VolumeInputHolder::array(nb::handle value) {
    const auto a = prep_array(value);
    return {a.data, a.size};
}

tpmshx_preparation_sco2_nu_v2 VolumeInputHolder::nu(nb::handle value) {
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

void VolumeInputHolder::side(nb::dict data, size_t i) {
    auto& s = input.sides[i];
    s.fluid = number<uint32_t>(data["fluid"]);
    s.direction = number<uint32_t>(data["direction"]);
    numbers(data["solver_axes"], s.solver_axes);
    auto state = group(data["state"], 3);
    s.inlet_temperature = number<double>(state[0]);
    s.inlet_pressure = number<double>(state[1]);
    s.inlet_velocity = number<double>(state[2]);
    numbers(data["inlet_rectangle"], s.inlet_rectangle);
    numbers(data["outlet_rectangle"], s.outlet_rectangle);
    s.inlet_opening = array(data["inlet_opening"]);
    s.outlet_opening = array(data["outlet_opening"]);
    auto scales = group(data["scales"], 3);
    s.permeability_scale = number<double>(scales[0]);
    s.forchheimer_scale = number<double>(scales[1]);
    s.dispersion = number<double>(scales[2]);
    numbers(data["heat_transfer_geometry"], s.heat_transfer_geometry);
    if (data.contains("forchheimer_scale_field") && !data["forchheimer_scale_field"].is_none()) {
        const auto view = array(data["forchheimer_scale_field"]);
        scale_fields[i].assign(view.data, view.data + view.size);
        s.forchheimer_scale_field = {scale_fields[i].data(), scale_fields[i].size()};
    }
}

void VolumeInputHolder::axes(nb::dict data, size_t i) {
    auto& a = saved.axes[i];
    auto port_data = nb::cast<nb::dict>(data["port"], false);
    a.port.direction = number<int32_t>(port_data["direction"]);
    a.port.active = nb::cast<bool>(port_data["active"], false);
    auto ends = group(port_data["ends"], 2);
    for (size_t end = 0; end < 2; ++end) {
        auto row = group(ends[end], 4);
        for (size_t k = 0; k < 4; ++k) {
            if (!row[k].is_none()) {
                a.port.present[end][k] = 1;
                a.port.values[end][k] = number<double>(row[k]);
            }
        }
    }
    if (!a.port.active) return;
    a.reverse = number<int32_t>(data["reverse"]);
    numbers(data["solver_to_real"], a.solver_to_real);
    numbers(data["counts"], a.counts);
    numbers(data["solver_counts"], a.solver_counts);
    numbers(data["lengths"], a.lengths);
    numbers(data["solver_lengths"], a.solver_lengths);
    auto widths = group(data["widths"], 3);
    for (size_t d = 0; d < 3; ++d) a.widths[d] = prep_array(widths[d]);
}

void VolumeInputHolder::range(nb::dict data) {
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

void VolumeInputHolder::options(nb::dict data) {
    const auto count = [&](const char* key) -> tpmshx_stage_size_option_v1 {
        return data.contains(key) ? tpmshx_stage_size_option_v1{1, number<size_t>(data[key])} : tpmshx_stage_size_option_v1{};
    };
    const auto scalar = [&](const char* key) -> tpmshx_stage_double_option_v1 {
        return data.contains(key) ? tpmshx_stage_double_option_v1{1, number<double>(data[key])} : tpmshx_stage_double_option_v1{};
    };
    const auto flag_opt = [&](const char* key) -> stages::VolumeUintOption {
        if (!data.contains(key)) return {};
        nb::handle v = data[key];
        const uint32_t value = PyBool_Check(v.ptr()) ? static_cast<uint32_t>(nb::cast<bool>(v, false))
                                                     : nb::cast<uint32_t>(v, false);
        return {1, value};
    };
    const auto mode_opt = [&](const char* key) -> stages::VolumeUintOption {
        return data.contains(key) ? stages::VolumeUintOption{1, number<uint32_t>(data[key])} : stages::VolumeUintOption{};
    };
    auto& o = request;
    o.variable_rho_cp = flag_opt("variable_rho_cp");
    o.conservative = flag_opt("conservative");
    o.force_cell_centered = flag_opt("force_cell_centered");
    const bool true_h = input.solve_b && (input.sides[0].fluid >= 2 || input.sides[1].fluid >= 2);
    const bool var_rho_cp = o.variable_rho_cp.present ? (o.variable_rho_cp.value != 0) : true;
    const bool conservative = o.conservative.present ? (o.conservative.value != 0) : true;
    const bool force_cc = o.force_cell_centered.present ? (o.force_cell_centered.value != 0) : true;
    const bool uses_coupled_model_h = !true_h
        && (input.shape[2] == 1 || (var_rho_cp && input.solve_b && conservative) || (!conservative && force_cc));
    o.max_iter_simple = count("max_iter_simple");
    o.max_outer_ltne = count("max_outer_ltne");
    if (!uses_coupled_model_h) {
        o.thermal_iterations = count("thermal_iterations");
        o.thermal_relaxation = scalar("thermal_relaxation");
    }
    o.coarse_iterations = count("coarse_iterations");
    o.parallel_threshold = count("parallel_threshold");
    o.energy_iterations = count("energy_iterations");
    o.energy_sweeps = count("energy_sweeps");
    o.outer_tol_K = scalar("outer_tol_K");
    o.simple_velocity_relaxation = scalar("simple_velocity_relaxation");
    o.mom_tol = scalar("mom_tol");
    o.mass_local_tol = scalar("mass_local_tol");
    o.mass_global_tol = scalar("mass_global_tol");
    o.solid_seed_K = scalar("solid_seed_K");
    o.energy_omega = scalar("energy_omega");
    o.energy_update_tolerance = scalar("energy_update_tolerance");
    o.energy_coupled_tolerance = scalar("energy_coupled_tolerance");
    o.energy_equation_tolerance = scalar("energy_equation_tolerance");
    o.pressure_shooting = flag_opt("pressure_shooting");
    o.strict_mass_balance = flag_opt("strict_mass_balance");
    o.refined_port_energy = flag_opt("refined_port_energy");
    o.sco2_local_pressure_a = flag_opt("sco2_local_pressure_a");
    o.coarse_bootstrap = flag_opt("coarse_bootstrap");
    o.adaptive_pressure_tolerance = flag_opt("adaptive_pressure_tolerance");
    o.track_momentum = flag_opt("track_momentum");
    o.envelope_mode = mode_opt("envelope_mode");
    if (data.contains("convergence_mode")) o.convergence_mode = text(data["convergence_mode"]).data;
    if (data.contains("energy")) {
        auto pair = group(data["energy"], 2);
        energy = {number<uint32_t>(pair[0]), number<double>(pair[1])};
        o.energy = &energy;
    }
    if (data.contains("model_h")) {
        auto h = group(data["model_h"], 3);
        o.model_h = {number<size_t>(h[0]), number<double>(h[1]), number<double>(h[2])};
    }
    if (data.contains("require_enthalpy_update_on_temperature")) {
        nb::handle v = data["require_enthalpy_update_on_temperature"];
        o.require_enthalpy_update_on_temperature = PyBool_Check(v.ptr())
            ? static_cast<uint32_t>(nb::cast<bool>(v, false)) : nb::cast<uint32_t>(v, false);
    }
    if (data.contains("use_anderson")) {
        nb::handle v = data["use_anderson"];
        o.use_anderson = PyBool_Check(v.ptr()) ? static_cast<uint32_t>(nb::cast<bool>(v, false))
                                               : nb::cast<uint32_t>(v, false);
    }
}

VolumeInputHolder::VolumeInputHolder(nb::dict data, nb::dict settings) {
    saved.input = &input;
    numbers(data["shape"], input.shape);
    auto widths = group(data["widths"], 3);
    for (size_t d = 0; d < 3; ++d) input.widths[d] = array(widths[d]);
    auto fields = nb::cast<nb::dict>(data["fields"], false);
    input.epsilon = array(fields["epsilon"]);
    input.epsilon_a = array(fields["epsilon_a"]);
    input.epsilon_b = array(fields["epsilon_b"]);
    input.permeability = array(fields["permeability"]);
    input.forchheimer = array(fields["forchheimer"]);
    input.solid_conductivity = array(fields["solid_conductivity"]);
    input.cell_length = array(fields["cell_length"]);
    saved.wall_thickness_m = prep_array(fields["wall_thickness_m"]);
    input.area_density = array(fields["area_density"]);
    input.hydraulic_diameter = array(fields["hydraulic_diameter"]);
    auto ref = group(data["reference"], 5);
    input.reference_cell_length = number<double>(ref[0]);
    input.reference_hydraulic_diameter = number<double>(ref[1]);
    saved.nominal_cell_length_mm = number<double>(ref[2]);
    saved.nominal_wall_thickness_mm = number<double>(ref[3]);
    saved.nominal_porosity = number<double>(ref[4]);
    numbers(data["lengths"], saved.lengths_m);
    input.topology = number<uint32_t>(data["topology"]);
    input.spatial = nb::cast<bool>(data["spatial"], false);
    input.asymmetric = nb::cast<bool>(data["asymmetric"], false);
    input.solve_b = nb::cast<bool>(data["solve_b"], false);
    saved.df_mode = number<uint32_t>(data["df_mode"]);
    saved.design_mode = number<uint32_t>(data["design_mode"]);
    saved.have_z_controls = nb::cast<bool>(data["have_z_controls"], false);
    auto sides = group(data["sides"], 2);
    for (size_t i = 0; i < 2; ++i) side(nb::cast<nb::dict>(sides[i], false), i);
    auto axes_rows = group(data["axes"], 2);
    for (size_t i = 0; i < 2; ++i) axes(nb::cast<nb::dict>(axes_rows[i], false), i);
    auto src = group(data["sources"], 3);
    for (size_t i = 0; i < 3; ++i) input.sources[i] = array(src[i]);
    auto models = group(data["models"], 4);
    saved.sco2_nu = nu(data["nu"]);
    for (size_t i = 0; i < 4; ++i) {
        auto model = group(models[i], 4);
        saved.models[i].name = text(model[0]);
        saved.models[i].version = text(model[1]);
        if (i < 2) {
            saved.models[i].side = {i ? "B" : "A", 1};
            saved.resource_fluids[i] = text(model[2]);
            saved.resource_nu[i] = nu(model[3]);
        }
        if (i == 3) saved.resource_topology = text(model[2]);
    }
    for (nb::handle item : nb::cast<nb::tuple>(data["notices"], false)) notices.push_back(text(item));
    saved.notices = notices.data();
    saved.notice_count = notices.size();
    for (nb::handle item : nb::cast<nb::list>(data["ranges"], false)) range(nb::cast<nb::dict>(item, false));
    saved.preparation.ranges = ranges.data();
    saved.preparation.range_count = ranges.size();
    saved.range_captured = captured.data();
    saved.inlet_recorded = nb::cast<bool>(data["inlet_recorded"], false);
    options(settings);
}
}  // namespace tpmshx::bindings
