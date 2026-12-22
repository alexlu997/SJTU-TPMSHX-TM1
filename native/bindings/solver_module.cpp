#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>
#include "common/ndarray.hpp"
#include "../solver/quick_design/quick_design_stage.hpp"
#include "native_state_build.hpp"
#include <exception>
#include <memory>

namespace tpmshx::bindings {
using namespace nb::literals;
using stages::QuickRun;

namespace {
struct Callbacks {
    nb::handle cancel, progress;
    std::exception_ptr error;
    static bool cancelled(void* context) {
        auto& host = *static_cast<Callbacks*>(context);
        nb::gil_scoped_acquire lock;
        if (host.error) return true;
        try {
            return nb::cast<bool>(host.cancel());
        } catch (...) {
            host.error = std::current_exception();
            return true;
        }
    }
    static void notify(void* context, unsigned percent) {
        auto& host = *static_cast<Callbacks*>(context);
        nb::gil_scoped_acquire lock;
        if (!host.error) {
            try { host.progress(percent); }
            catch (...) { host.error = std::current_exception(); }
        }
    }
};

using Model = std::tuple<std::string, std::string, std::string, std::size_t>;
using Width = nb::ndarray<nb::numpy, const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Field = nb::ndarray<nb::numpy, const double, nb::ndim<3>, nb::c_contig, nb::device::cpu>;
using Labels5 = std::array<nb::bytes, 5>;

std::unique_ptr<QuickRun> run_quick(const Labels5& labels, const std::array<Width, 3>& widths,
    const std::array<Field, 3>& fixed, const std::vector<Field>& initial,
    const std::array<double, 6>& geometry, const std::array<std::array<double, 4>, 2>& sides,
    double tol, unsigned direction, std::size_t max_iterations, std::optional<std::size_t> chunk,
    double alpha, std::optional<double> qtol, const std::vector<Model>& models,
    nb::callable cancel, nb::callable progress) {
    stages::SavedQuickCase input{};
    const auto text = [&](size_t i) { return std::string(labels[i].c_str(), labels[i].size()); };
    input.topology = text(0); input.arrangement = text(1); input.property_mode = text(2);
    const auto view = [](const auto& a) { return ArrayView<const double>{a.data(), a.size()}; };
    input.grid = {widths[0].size(), widths[1].size(), widths[2].size(),
                  view(widths[0]), view(widths[1]), view(widths[2])};
    input.geometry = {geometry[0], geometry[1], geometry[2], geometry[3], geometry[4], geometry[5],
                      view(fixed[0]), view(fixed[1]), view(fixed[2])};
    const auto check_shape = [&](const Field& field) {
        for (size_t axis = 0; axis < 3; ++axis)
            if (field.shape(axis) != widths[axis].size()) throw nb::value_error("quick-design field disagrees with prepared grid");
    };
    for (const auto& field : fixed) check_shape(field);
    if (!initial.empty() && initial.size() != 3) throw nb::value_error("quick-design warm start disagrees with prepared grid");
    for (size_t i = 0; i < initial.size(); ++i) { check_shape(initial[i]); input.initial[i] = view(initial[i]); }
    for (size_t i = 0; i < 2; ++i) {
        input.fluids[i] = text(3+i);
        input.sides[i] = {Fluid{}, sides[i][0], sides[i][1], sides[i][2], sides[i][3]};
    }
    for (const auto& [name, version, fluid, count] : models)
        input.models.push_back({name, version, fluid, count});
    Callbacks host{cancel, progress, {}};
    input.tolerance = tol; input.direction = direction; input.chunk = chunk; input.relative_tolerance = qtol;
    input.control = {max_iterations, 0, 0., alpha, !initial.empty(), Callbacks::cancelled, Callbacks::notify, &host};
    auto run = std::make_unique<QuickRun>();
    {
        nb::gil_scoped_release release;
        run->run(input);
    }
    if (host.error) std::rethrow_exception(host.error);
    return run;
}

nb::list pass_data(const QuickRun& run) {
    nb::list rows;
    for (size_t i = 0; i < run.raw.completed_passes; ++i) {
        const auto& pass = run.raw.passes[i];
        nb::list sides;
        for (const auto& side : pass.sides) {
            const auto& p = side.properties;
            sides.append(nb::make_tuple(side.evaluation_temperature, p.rho, p.mu, p.k, p.cp, p.pr,
                side.reynolds, side.speed, side.hv, side.conductivity));
        }
        rows.append(nb::make_tuple(static_cast<unsigned>(pass.thermal.stop), pass.thermal.iterations, pass.thermal.residual, sides));
    }
    return rows;
}

nb::list field_data(const QuickRun& run) {
    nb::list rows;
    if (run.status) throw nb::value_error("Quick Design field data requires a completed run");
    for (const auto& field : run.fields) {
        // The Python result retains the two unchanged fields from the saved case.
        const std::string_view name = field.name;
        nb::object values = name == "eps" || name == "K_ss" ? nb::object(nb::none()) :
            nb::object(nb::bytes(field.values.data(), field.values.size() * sizeof(double)));
        rows.append(nb::make_tuple(field.name, field.unit, "last quick-design thermal pass", values));
    }
    return rows;
}

nb::list range_data(const QuickRun& run, size_t pass, size_t side) {
    nb::list rows;
    for (const auto& row : run.ranges.at(pass).at(side)) {
        const auto& s = row.sample;
        const auto source = row.source_count == 3 ? nb::make_tuple(s.view,s.model,s.topology) : nb::make_tuple(s.view,s.model);
        const auto key = nb::make_tuple(source, nb::tuple(), nb::make_tuple(s.side ? "B" : "A", s.stage, s.layout));
        const auto extremum = [&](double value) -> nb::object {
            if (!s.have_finite) return nb::none();
            return nb::make_tuple(value, nb::tuple());
        };
        rows.append(nb::make_tuple(key, nb::make_tuple(row.label, row.quantity, row.unit, nb::make_tuple(s.bounds[0],s.bounds[1]),
            extremum(s.minimum), extremum(s.maximum), s.low, s.high, s.size, s.nonfinite)));
    }
    return rows;
}
}  // namespace

void bind_plane(nb::module_& module);
void bind_volume(nb::module_& module);

void bind_solver(nb::module_& module) {
    bind_plane(module);
    bind_volume(module);
    module.attr("INTERFACE_VERSION") = 2;
    module.attr("BUILD_ID") = TPMSHX_STATE_BUILD_ID;
    nb::class_<QuickRun>(module, "QuickRun")
        .def_ro("status", &QuickRun::status)
        .def_prop_ro("message", [](const QuickRun& run) { return nb::bytes(run.message.data(), run.message.size()); })
        .def_prop_ro("water_failure", [](const QuickRun& run) {
            const auto& w = run.water_failure.value();
            nb::dict d;
            d["phase"] = w.phase; d["side"] = w.side; d["eos_failure"] = w.eos_failure;
            d["index"] = w.index; d["temperature_K"] = w.temperature; d["pressure_Pa"] = w.pressure;
            d["evaluation_K"] = w.evaluation; d["reynolds"] = w.reynolds; d["cause"] = nb::bytes(w.cause.data(), w.cause.size());
            return d;
        })
        .def_prop_ro("passes", &pass_data)
        .def_prop_ro("pressure", [](const QuickRun& run) {
            nb::list rows;
            for (const auto& p : run.raw.pressure) rows.append(nb::make_tuple(p.inlet, p.outlet, p.choked));
            return rows;
        })
        .def_prop_ro("fields", &field_data)
        .def("ranges", &range_data, "pass"_a.noconvert(), "side"_a.noconvert())
        .def_ro("algorithm", &QuickRun::algorithm)
        .def_ro("report", &QuickRun::report);
    module.def("run_quick", &run_quick, "labels"_a.noconvert(), "widths"_a.noconvert(), "fields"_a.noconvert(),
        "initial"_a.noconvert(), "geometry"_a.noconvert(), "sides"_a.noconvert(), "tol"_a.noconvert(),
        "direction"_a.noconvert(), "max_iterations"_a.noconvert(), "chunk"_a.none().noconvert(),
        "alpha"_a.noconvert(), "qtol"_a.none().noconvert(), "models"_a.noconvert(), "cancel"_a, "progress"_a);
}
}  // namespace tpmshx::bindings

NB_MODULE(_tm1_solver, module) {
    nanobind::set_leak_warnings(false);
    tpmshx::bindings::bind_solver(module);
}
