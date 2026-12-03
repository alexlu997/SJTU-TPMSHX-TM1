#include "preparation_common.hpp"
#include "../preprocess/sigmoid_preparation.hpp"

#include <algorithm>
#include <array>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace tpmshx::bindings {
namespace {
using namespace nb::literals;

struct CallbackAbort {};

nb::tuple pack_range(const prep::PreparationRange& range) {
    nb::list source;
    for (const auto& item : range.source) source.append(nb::cast(item));
    nb::list shape;
    for (const auto dim : range.shape) shape.append(nb::cast(dim));
    return nb::make_tuple(
        nb::tuple(source), range.side, range.stage, range.layout,
        range.label, range.quantity, range.unit,
        nb::make_tuple(range.bounds[0], range.bounds[1]),
        nb::tuple(shape),
        pack_range_sample(range.sample),
        pack_range_sample(range.last));
}

struct InletCallbacks {
    nb::object on_event;
    nb::object on_validate;
    nb::object on_range;
    nb::object on_notice;
    std::exception_ptr error;

    template<class Fn> void invoke(Fn&& fn) {
        nb::gil_scoped_acquire lock;
        if (error) throw CallbackAbort{};
        try {
            fn();
        } catch (...) {
            if (!error) error = std::current_exception();
            throw CallbackAbort{};
        }
    }

    static void emit_event(void* ctx, const prep::PreparationEvent& item) {
        auto& host = *static_cast<InletCallbacks*>(ctx);
        if (host.on_event.is_none()) return;
        host.invoke([&] {
            host.on_event(static_cast<std::uint32_t>(item.kind),
                          item.logger, item.message, item.floating_event);
        });
    }

    static void validate_host(void* ctx, std::uint32_t stage, std::uint32_t step) {
        auto& host = *static_cast<InletCallbacks*>(ctx);
        if (host.on_validate.is_none()) return;
        host.invoke([&] { host.on_validate(stage, step); });
    }

    static void observe_range(void* ctx, const prep::PreparationRange& range,
                              bool cached, std::optional<double> scalar) {
        auto& host = *static_cast<InletCallbacks*>(ctx);
        if (host.on_range.is_none()) return;
        host.invoke([&] {
            nb::object scalar_obj = scalar ? nb::cast(*scalar) : nb::none();
            host.on_range(pack_range(range), range.bounds_list, cached, scalar_obj);
        });
    }

    static void observe_notice(void* ctx, std::uint32_t kind, std::uint32_t side,
                               double value, const std::string& message) {
        auto& host = *static_cast<InletCallbacks*>(ctx);
        if (host.on_notice.is_none()) return;
        host.invoke([&] { host.on_notice(kind, side, value, message); });
    }

    prep::PreparationCallbacks sink() {
        return {
            on_event.is_none() ? nullptr : emit_event,
            this,
            on_validate.is_none() ? nullptr : validate_host,
            on_range.is_none() ? nullptr : observe_range,
            on_notice.is_none() ? nullptr : observe_notice,
            nullptr,
        };
    }
};

prep::Sco2NuSelection unpack_sco2_nu(nb::handle obj) {
    auto row = nb::cast<nb::tuple>(obj, false);
    if (row.size() != 5) throw nb::value_error("sco2_nu requires 5 fields");
    prep::Sco2NuSelection value;
    value.mode = strict_number<std::uint32_t>(row[0]);
    auto alphas = nb::cast<nb::tuple>(row[1], false);
    if (alphas.size() != 2) throw nb::value_error("sco2_nu alpha requires 2 values");
    for (std::size_t i = 0; i < 2; ++i) {
        if (!alphas[i].is_none()) value.alpha[i] = strict_number<double>(alphas[i]);
    }
    value.parameter_version = nb::cast<std::string>(row[2], false);
    value.source = nb::cast<std::string>(row[3], false);
    value.applicability = nb::cast<std::string>(row[4], false);
    return value;
}

prep::PreparationInletKey unpack_inlet_key(nb::handle obj) {
    auto row = nb::cast<nb::tuple>(obj, false);
    if (row.size() != 9) throw nb::value_error("inlet key requires 9 fields");
    prep::PreparationInletKey key{};
    key.geometry = {
        static_cast<tpmshx::Topology>(strict_number<std::uint32_t>(row[0])),
        strict_number<double>(row[1]),
        strict_number<double>(row[2]),
    };
    key.fluid = static_cast<tpmshx::Fluid>(strict_number<std::uint32_t>(row[3]));
    key.velocity_m_s = strict_number<double>(row[4]);
    key.temperature_K = strict_number<double>(row[5]);
    key.pressure_Pa = strict_number<double>(row[6]);
    if (!row[7].is_none()) key.sco2_nu = unpack_sco2_nu(row[7]);
    key.co2_geometry = strict_bool(row[8]);
    return key;
}

InletCallbacks unpack_callbacks(nb::handle obj) {
    InletCallbacks host{nb::none(), nb::none(), nb::none(), nb::none(), {}};
    if (obj.is_none()) return host;
    auto row = nb::cast<nb::tuple>(obj, false);
    if (row.size() != 4) throw nb::value_error("inlet callbacks require 4 entries");
    host.on_event = nb::borrow<nb::object>(row[0]);
    host.on_validate = nb::borrow<nb::object>(row[1]);
    host.on_range = nb::borrow<nb::object>(row[2]);
    host.on_notice = nb::borrow<nb::object>(row[3]);
    return host;
}

struct InletFailure {
    std::uint32_t kind = 0;
    std::uint32_t side = 2;
    bool have_property = false;
    prep::PropertyFailure property;
    std::vector<prep::PreparationFailureCause> causes;
};

nb::tuple pack_inlet_failure(const InletFailure& failure) {
    nb::list causes;
    for (const auto& item : failure.causes)
        causes.append(nb::make_tuple(item.kind, item.message));
    return nb::make_tuple(
        failure.kind, failure.side, failure.have_property,
        failure.have_property ? pack_property_failure(failure.property) : nb::none(),
        nb::tuple(causes));
}

template<class Work>
nb::tuple run_inlet_call(InletCallbacks& host, Work&& work) {
    using Value = std::invoke_result_t<Work&>;
    std::optional<Value> result;
    int status = 0;
    std::string message;
    InletFailure failure;
    {
        nb::gil_scoped_release release;
        try {
            result.emplace(work());
        } catch (const CallbackAbort&) {
            // Re-throw the captured Python exception after GIL re-acquisition.
        } catch (const tpmshx::geometry::ScalarGeometryError& problem) {
            status = 1;
            message = problem.what();
            failure.kind = 1;
            failure.have_property = true;
            failure.property.reason = static_cast<std::uint32_t>(problem.reason);
        } catch (const prep::PropertyError& problem) {
            status = problem.status;
            message = problem.what();
            failure.kind = problem.status == 3 ? 3u : 1u;
            failure.have_property = true;
            failure.property = problem.failure;
            if (problem.cause_offset != std::string::npos && problem.cause_offset < message.size())
                failure.causes.push_back({1u, message.substr(problem.cause_offset)});
        } catch (const prep::PreparationError& problem) {
            status = problem.status;
            message = problem.what();
            failure.kind = problem.kind;
            failure.side = problem.side;
            failure.have_property = problem.have_property;
            if (problem.have_property) {
                const auto& p = problem.property;
                failure.property = {p.reason, p.input, p.index, p.first_t_index, p.first_p_index,
                                    p.temperature, p.pressure, p.detail, p.fp};
            }
            failure.causes = problem.causes;
        } catch (const std::invalid_argument& problem) {
            status = 1;
            message = problem.what();
            failure.kind = 1;
        } catch (const std::bad_alloc&) {
            status = 2;
            message = "preparation allocation failed";
            failure.kind = 3;
        } catch (const std::exception& problem) {
            status = 3;
            message = problem.what();
            failure.kind = 3;
        }
    }
    if (host.error) std::rethrow_exception(host.error);
    if (status) return nb::make_tuple(status, message, pack_inlet_failure(failure), nb::none());
    return nb::make_tuple(0, message, nb::none(), nb::cast(std::move(*result)));
}

class SigmoidTable {
public:
    SigmoidTable(std::uint32_t topology, std::size_t resolution, prep::TableValue value)
        : topology_(topology), resolution_(resolution), value_(std::move(value)) {}

    void close() { value_.reset(); }

    const prep::CachedTable& require() const {
        if (!value_) throw nb::value_error("sigmoid table is closed");
        return *value_;
    }

    std::uint32_t topology() const {
        (void)require();
        return topology_;
    }

    std::size_t resolution() const {
        (void)require();
        return resolution_;
    }

    std::pair<std::uint32_t, std::uint32_t> fast_flags() const {
        const auto& lut = require().lut;
        return {lut.porosity_fast, lut.area_fast};
    }

    std::pair<std::size_t, std::size_t> shape() const {
        const auto& lut = require().lut;
        return {lut.cell_mm.size(), lut.wall_mm.size()};
    }

    void fill_axis(nb::handle index_obj, nb::handle descending_obj, nb::handle out_obj) const {
        const auto index = strict_number<std::size_t>(index_obj);
        if (index > 1) throw nb::value_error("sigmoid axis index must be 0 or 1");
        const bool descending = strict_bool(descending_obj);
        const auto out = DoubleWriteView::from(out_obj, "out");
        const auto& lut = require().lut;
        const auto& src = index == 0 ? lut.cell_mm : lut.wall_mm;
        if (out.size != src.size()) throw nb::value_error("sigmoid axis output extent is incorrect");
        if (descending) std::reverse_copy(src.begin(), src.end(), out.data);
        else std::copy(src.begin(), src.end(), out.data);
    }

    void fill_arrays(nb::handle out_porosity_obj, nb::handle out_area_obj) const {
        const auto out_p = DoubleWriteView::from(out_porosity_obj, "out_porosity");
        const auto out_a = DoubleWriteView::from(out_area_obj, "out_area");
        const auto& lut = require().lut;
        if (out_p.size != lut.porosity.size() || out_a.size != lut.area_density.size())
            throw nb::value_error("sigmoid array output extents are incorrect");
        if (buffers_overlap(out_p, out_a))
            throw nb::value_error("output buffer overlaps another operand");
        if (!lut.porosity.empty()) std::copy(lut.porosity.begin(), lut.porosity.end(), out_p.data);
        if (!lut.area_density.empty()) std::copy(lut.area_density.begin(), lut.area_density.end(), out_a.data);
    }

    nb::tuple file_field(nb::handle index_obj) const {
        const auto index = strict_number<std::size_t>(index_obj);
        if (index > 1) throw nb::value_error("sigmoid file field index must be 0 or 1");
        const auto& field = require().file_fields[index];
        return nb::make_tuple(field.dtype, nb::bytes(reinterpret_cast<const char*>(field.bytes.data()), field.bytes.size()));
    }

    nb::tuple sample(nb::handle x_obj, nb::handle y_obj, nb::handle out_eps_obj, nb::handle out_area_obj) const {
        const auto held = value_;
        if (!held) throw nb::value_error("sigmoid table is closed");
        const auto x = DoubleReadView::from(x_obj, "x");
        const auto y = DoubleReadView::from(y_obj, "y");
        const auto out_eps = DoubleWriteView::from(out_eps_obj, "out_epsilon");
        const auto out_area = DoubleWriteView::from(out_area_obj, "out_area");
        int status = 0;
        std::string message;
        {
            nb::gil_scoped_release release;
            try {
                if (x.size != out_eps.size || x.size != out_area.size)
                    throw std::invalid_argument("incorrect sigmoid query extent");
                reject_output_overlap(out_eps, out_area, x, y);
                reject_output_overlap(out_area, x, y);
                const auto& lut = held->lut;
                const auto sampled = prep::sample_sigmoid_table(
                    {lut.cell_mm.data(), lut.cell_mm.size()},
                    {lut.wall_mm.data(), lut.wall_mm.size()},
                    {lut.porosity.data(), lut.porosity.size()},
                    {lut.area_density.data(), lut.area_density.size()},
                    lut.porosity_fast, lut.area_fast, x.view(), y.view());
                if (x.size) {
                    std::copy(sampled[0].begin(), sampled[0].end(), out_eps.data);
                    std::copy(sampled[1].begin(), sampled[1].end(), out_area.data);
                }
            } catch (const std::invalid_argument& error) {
                status = 1;
                message = error.what();
            } catch (const std::bad_alloc&) {
                status = 2;
                message = "preparation allocation failed";
            } catch (const std::exception& error) {
                status = 3;
                message = error.what();
            }
        }
        return nb::make_tuple(status, message, nb::none());
    }

private:
    std::uint32_t topology_ = 0;
    std::size_t resolution_ = 0;
    prep::TableValue value_;
};
}  // namespace

void bind_preparation_inlet_lut(nb::module_& module) {
    module.def("query_inlet_properties", [](nb::handle key_obj, nb::handle diameter_obj,
                                            nb::handle epsilon_a_obj, nb::handle exact_co2_obj,
                                            nb::handle callbacks_obj) {
        prep::InletPropertyQuery request;
        request.inlet = unpack_inlet_key(key_obj);
        request.hydraulic_diameter_m = strict_number<double>(diameter_obj);
        request.epsilon_a = strict_number<double>(epsilon_a_obj);
        request.exact_co2_drag = strict_bool(exact_co2_obj);
        auto host = unpack_callbacks(callbacks_obj);
        const auto sink = host.sink();
        return run_inlet_call(host, [&] {
            return prep::query_inlet_properties(request, sink);
        });
    }, "key"_a, "hydraulic_diameter_m"_a, "epsilon_a"_a, "exact_co2_drag"_a, "callbacks"_a.none());

    module.def("query_cached_inlet", [](nb::handle key_obj, nb::handle callbacks_obj) {
        const auto key = unpack_inlet_key(key_obj);
        auto host = unpack_callbacks(callbacks_obj);
        const auto sink = host.sink();
        std::optional<prep::PreparationInletCache> cached;
        int status = 0;
        std::string message;
        InletFailure failure;
        {
            nb::gil_scoped_release release;
            try {
                cached.emplace(prep::query_cached_inlet(key, sink));
            } catch (const CallbackAbort&) {
                // Re-throw captured Python exception after GIL re-acquisition.
            } catch (const tpmshx::geometry::ScalarGeometryError& problem) {
                status = 1;
                message = problem.what();
                failure.kind = 1;
                failure.have_property = true;
                failure.property.reason = static_cast<std::uint32_t>(problem.reason);
            } catch (const prep::PropertyError& problem) {
                status = problem.status;
                message = problem.what();
                failure.kind = problem.status == 3 ? 3u : 1u;
                failure.have_property = true;
                failure.property = problem.failure;
                if (problem.cause_offset != std::string::npos && problem.cause_offset < message.size())
                    failure.causes.push_back({1u, message.substr(problem.cause_offset)});
            } catch (const prep::PreparationError& problem) {
                status = problem.status;
                message = problem.what();
                failure.kind = problem.kind;
                failure.side = problem.side;
                failure.have_property = problem.have_property;
                if (problem.have_property) {
                    const auto& p = problem.property;
                    failure.property = {p.reason, p.input, p.index, p.first_t_index, p.first_p_index,
                                        p.temperature, p.pressure, p.detail, p.fp};
                }
                failure.causes = problem.causes;
            } catch (const std::invalid_argument& problem) {
                status = 1;
                message = problem.what();
                failure.kind = 1;
            } catch (const std::bad_alloc&) {
                status = 2;
                message = "preparation allocation failed";
                failure.kind = 3;
            } catch (const std::exception& problem) {
                status = 3;
                message = problem.what();
                failure.kind = 3;
            }
        }
        if (host.error) std::rethrow_exception(host.error);
        if (status) return nb::make_tuple(status, message, pack_inlet_failure(failure), nb::none());
        const auto& g = cached->geometry;
        const auto& q = cached->properties;
        const auto geom = nb::make_tuple(g.epsilon, g.epsilon_a, g.epsilon_b,
                                         g.area_density, g.hydraulic_diameter);
        const std::array<double, 12> row{q.rho, q.mu, q.k_f, q.cp, q.pr, q.re, q.nu,
            q.permeability_m2, q.forchheimer_per_m, q.pressure_gradient_Pa_m,
            q.surface_transfer_W_m2K, q.fluid_conductivity_W_mK};
        nb::list ranges;
        for (const auto& r : cached->evidence.ranges)
            ranges.append(nb::make_tuple(pack_range(r), r.bounds_list));
        nb::list warnings;
        for (const auto& w : cached->evidence.warnings)
            warnings.append(nb::cast(w));
        return nb::make_tuple(0, message, nb::none(),
                              nb::make_tuple(geom, nb::cast(row), nb::tuple(ranges), nb::tuple(warnings)));
    }, "key"_a, "callbacks"_a.none());

    nb::class_<SigmoidTable>(module, "SigmoidTable")
        .def_prop_ro("topology", &SigmoidTable::topology)
        .def_prop_ro("resolution", &SigmoidTable::resolution)
        .def_prop_ro("fast_flags", &SigmoidTable::fast_flags)
        .def_prop_ro("shape", &SigmoidTable::shape)
        .def("close", &SigmoidTable::close)
        .def("fill_axis", &SigmoidTable::fill_axis, "index"_a, "descending"_a, "out"_a)
        .def("fill_arrays", &SigmoidTable::fill_arrays, "out_porosity"_a, "out_area"_a)
        .def("file_field", &SigmoidTable::file_field, "index"_a)
        .def("sample", &SigmoidTable::sample, "x"_a, "y"_a, "out_epsilon"_a, "out_area"_a);

    module.def("sigmoid_table", [](nb::handle op_obj, nb::handle topology_obj, nb::handle resolution_obj,
                                   nb::handle cell_obj, nb::handle wall_obj,
                                   nb::handle porosity_obj, nb::handle area_obj,
                                   nb::handle porosity_fast_obj, nb::handle area_fast_obj,
                                   nb::handle file_fields_obj) {
        const auto op = strict_number<std::uint32_t>(op_obj);
        const auto topology = strict_number<std::uint32_t>(topology_obj);
        const auto resolution = strict_number<std::size_t>(resolution_obj);
        const auto cell = DoubleReadView::from(cell_obj, "cell_mm");
        const auto wall = DoubleReadView::from(wall_obj, "wall_mm");
        const auto porosity = DoubleReadView::optional(porosity_obj, "porosity");
        const auto area = DoubleReadView::optional(area_obj, "area_density");
        const auto porosity_fast = strict_number<std::uint32_t>(porosity_fast_obj);
        const auto area_fast = strict_number<std::uint32_t>(area_fast_obj);
        std::optional<prep::TableFileFields> files;
        if (!file_fields_obj.is_none()) {
            auto seq = nb::cast<nb::tuple>(file_fields_obj, false);
            if (seq.size() != 2) throw nb::value_error("file_fields requires 2 entries");
            files.emplace();
            for (std::size_t i = 0; i < 2; ++i) {
                auto pair = nb::cast<nb::tuple>(seq[i], false);
                if (pair.size() != 2) throw nb::value_error("file field entry requires (dtype, bytes)");
                (*files)[i].dtype = nb::cast<std::string>(pair[0], false);
                auto raw = nb::cast<nb::bytes>(pair[1], false);
                if (raw.size()) {
                    const auto* ptr = reinterpret_cast<const unsigned char*>(raw.c_str());
                    (*files)[i].bytes.assign(ptr, ptr + raw.size());
                }
            }
        }
        prep::TableValue result;
        int status = 0;
        std::string message;
        {
            nb::gil_scoped_release release;
            try {
                result = prep::sigmoid_table(
                    static_cast<prep::LutOperation>(op),
                    static_cast<tpmshx::Topology>(topology),
                    resolution, cell.view(), wall.view(),
                    porosity.view(), area.view(),
                    porosity_fast, area_fast,
                    files ? &*files : nullptr);
            } catch (const std::invalid_argument& error) {
                status = 1;
                message = error.what();
            } catch (const std::bad_alloc&) {
                status = 2;
                message = "preparation allocation failed";
            } catch (const std::exception& error) {
                status = 3;
                message = error.what();
            }
        }
        if (status) return nb::make_tuple(status, message, nb::none());
        if (!result) return nb::make_tuple(0, message, nb::none());
        return nb::make_tuple(0, message, nb::cast(std::make_unique<SigmoidTable>(topology, resolution, std::move(result))));
    }, "operation"_a, "topology"_a, "resolution"_a, "cell_mm"_a, "wall_mm"_a,
       "porosity"_a.none(), "area_density"_a.none(), "porosity_fast"_a, "area_fast"_a,
       "file_fields"_a.none());

    module.def("sigmoid_sample", [](nb::handle cell_obj, nb::handle wall_obj,
                                    nb::handle porosity_obj, nb::handle area_obj,
                                    nb::handle porosity_fast_obj, nb::handle area_fast_obj,
                                    nb::handle x_obj, nb::handle y_obj,
                                    nb::handle out_eps_obj, nb::handle out_area_obj) {
        const auto cell = DoubleReadView::from(cell_obj, "cell_mm");
        const auto wall = DoubleReadView::from(wall_obj, "wall_mm");
        const auto porosity = DoubleReadView::from(porosity_obj, "porosity");
        const auto area = DoubleReadView::from(area_obj, "area_density");
        const auto porosity_fast = strict_number<std::uint32_t>(porosity_fast_obj);
        const auto area_fast = strict_number<std::uint32_t>(area_fast_obj);
        const auto x = DoubleReadView::from(x_obj, "x");
        const auto y = DoubleReadView::from(y_obj, "y");
        const auto out_eps = DoubleWriteView::from(out_eps_obj, "out_epsilon");
        const auto out_area = DoubleWriteView::from(out_area_obj, "out_area");
        int status = 0;
        std::string message;
        {
            nb::gil_scoped_release release;
            try {
                if (x.size != out_eps.size || x.size != out_area.size)
                    throw std::invalid_argument("incorrect sigmoid query extent");
                reject_output_overlap(out_eps, out_area, cell, wall, porosity, area, x, y);
                reject_output_overlap(out_area, cell, wall, porosity, area, x, y);
                const auto sampled = prep::sample_sigmoid_table(
                    cell.view(), wall.view(), porosity.view(), area.view(),
                    porosity_fast, area_fast, x.view(), y.view());
                if (x.size) {
                    std::copy(sampled[0].begin(), sampled[0].end(), out_eps.data);
                    std::copy(sampled[1].begin(), sampled[1].end(), out_area.data);
                }
            } catch (const std::invalid_argument& error) {
                status = 1;
                message = error.what();
            } catch (const std::bad_alloc&) {
                status = 2;
                message = "preparation allocation failed";
            } catch (const std::exception& error) {
                status = 3;
                message = error.what();
            }
        }
        return nb::make_tuple(status, message, nb::none());
    }, "cell_mm"_a, "wall_mm"_a, "porosity"_a, "area_density"_a,
       "porosity_fast"_a, "area_fast"_a, "x"_a, "y"_a, "out_epsilon"_a, "out_area"_a);
}

}  // namespace tpmshx::bindings
