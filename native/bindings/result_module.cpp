#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>

#include "common/arrays.hpp"
#include "common/result_call.hpp"
#include "result_evidence.hpp"
#include "tpmshx/result_balance.hpp"
#include "tpmshx/result_checks.hpp"
#include "tpmshx/result_metrics.hpp"

namespace tpmshx::bindings {
using namespace nb::literals;
namespace c = r::checks;
namespace b = r::balance;
namespace m = r::metrics;

template<class T, class... Args> void scalar(nb::module_& module, const char* name, T (*fn)(Args...)) {
    module.def(name, [fn](Args... args) {
        return primitive([&](r::Diagnostics&) { return fn(args...); });
    });
}

using Binary = r::arithmetic::Tensor (*)(const r::Array&, const r::Array&, r::Diagnostics&);
using Ternary = r::arithmetic::Tensor (*)(const r::Array&, const r::Array&, const r::Array&, r::Diagnostics&);

void output_array(nb::module_& module, const char* name, Binary fn) {
    module.def(name, [fn](const Input& a, const Input& b, const Output& out) {
        return primitive([&](r::Diagnostics& d) {
            fill(fn(View(a), View(b), d), out, false);
            return true;
        });
    }, "first"_a.noconvert(), "second"_a.noconvert(), "out"_a.noconvert());
}

void output_array(nb::module_& module, const char* name, Ternary fn) {
    module.def(name, [fn](const Input& a, const Input& b, const Input& c, const Output& out) {
        return primitive([&](r::Diagnostics& d) {
            fill(fn(View(a), View(b), View(c), d), out, false);
            return true;
        });
    }, "first"_a.noconvert(), "second"_a.noconvert(), "third"_a.noconvert(), "out"_a.noconvert());
}

template<class T, std::size_t N> nb::tuple values(const T (&source)[N]) {
    return nb::tuple(nb::cast(std::vector<T>(source, source + N)));
}

void bind_checks(nb::module_& module) {
    module.attr("saved_gate_names") = nb::tuple(nb::cast(c::saved_gate_names));
    scalar(module, "pressure_square", c::pressure_square);
    scalar(module, "outlet_pressure_squared", c::outlet_pressure_squared);
    scalar(module, "sound_speed", c::sound_speed);
    scalar(module, "mach_from_sound", c::mach_from_sound);
    scalar(module, "energy_ratio", c::energy_ratio);
    scalar(module, "pressure_flags", c::pressure_flags);
    scalar(module, "mach_limit_flags", c::mach_limit_flags);
    scalar(module, "box_density_length", c::box_density_length);
    scalar(module, "box_bulk_mass", c::box_bulk_mass);
    scalar(module, "box_solid_mass", c::box_solid_mass);
    scalar(module, "parameter_bounds", c::parameter_bounds);
    module.def("source_bounds", [](double lower, double upper) {
        return primitive([&](r::Diagnostics&) { return c::source_bounds(lower, upper); }, [](const auto& row) {
            return nb::make_tuple(nb::make_tuple(row.lower, row.upper), bool(row.positive), row.allowance_fraction);
        });
    });
    module.def("range_values", [](double lower, double upper, double low, double high, std::uint32_t hard) {
        return primitive([&](r::Diagnostics&) {
            if (hard > 1) throw std::invalid_argument("result flag must be zero or one");
            return c::range_values(lower, upper, low, high, hard != 0);
        },
            [](const auto& row) { return nb::make_tuple(row.relative_extrapolation, row.numerical_case, row.relative_present); });
    });
    module.def("collect_range", [](const Input& a, double lower, double upper) {
        return primitive([&](r::Diagnostics&) { return c::collect_range(View(a), lower, upper); }, [](const auto& s) {
            return nb::make_tuple(s.minimum, s.maximum, s.minimum_index, s.maximum_index,
                                  s.low, s.high, s.size, s.nonfinite, bool(s.have_finite));
        });
    }, "values"_a.noconvert(), "lower"_a, "upper"_a);
    module.def("scalar_samples", [](const Input& a, double lower, double upper) {
        return primitive([&](r::Diagnostics&) { return c::scalar_samples(View(a), lower, upper); }, [](const auto& s) {
            return nb::tuple(nb::cast(std::vector<std::size_t>(s.indices, s.indices + s.count)));
        });
    }, "values"_a.noconvert(), "lower"_a, "upper"_a);
    module.def("array_checks", [](const Input& a) {
        return primitive([&](r::Diagnostics&) { return c::array_checks(View(a)); },
            [](const auto& s) { return nb::make_tuple(bool(s.all_finite), bool(s.all_zero)); });
    }, "values"_a.noconvert());
    module.def("phase2a", [](std::uint32_t active_b, const std::array<std::optional<double>, 4>& ratios,
                             double source_a, double source_b, const Input& coupling, int ledger) {
        return primitive([&](r::Diagnostics&) {
            if (active_b > 1) throw std::invalid_argument("result flag must be zero or one");
            if (ledger < -1 || ledger > 1) throw std::invalid_argument("invalid physical ledger completeness");
            std::function<bool()> complete;
            if (ledger >= 0) complete = [&] { return ledger == 1; };
            return c::phase2a(active_b, ratios, source_a, source_b,
                [&] { return c::array_checks(View(coupling)).all_zero != 0; }, complete);
        }, [](const auto& result) {
            nb::list gates;
            for (std::size_t i = 0; i < result.gate_count; ++i)
                gates.append(nb::make_tuple(result.gates[i].label, bool(result.gates[i].passed)));
            return nb::make_tuple(gates, result.epsilon_ltne, result.source_residual,
                                  result.source_normalization, bool(result.coupling_checked));
        });
    }, "active_b"_a, "ratios"_a, "source_a"_a, "source_b"_a, "coupling"_a.noconvert(), "ledger"_a);
    module.def("final_condition", [](const std::array<double, 8>& v, bool converged, unsigned kind, double target,
                                     const std::array<double, 2>& limits, const std::array<std::array<double, 2>, 2>& re,
                                     double degeneration) {
        tpmshx_result_condition_v1 row{v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], converged, kind,
                                      target, {limits[0], limits[1]}, {{re[0][0], re[0][1]}, {re[1][0], re[1][1]}}, degeneration};
        return primitive([&](r::Diagnostics&) { return c::final_condition(row); }, [](const auto& result) {
            nb::list reasons;
            for (std::size_t i = 0; i < result.reason_count; ++i) reasons.append(result.reasons[i]);
            return nb::make_tuple(reasons, values(result.re_low), values(result.re_high),
                                  values(result.pressure_degraded), values(result.pressure_exceeded),
                                  values(result.nonfinite));
        });
    });
    module.def("field_temperature_floor", [](const Input& a, const Output& out) {
        return primitive([&](r::Diagnostics& d) { fill(c::field_temperature_floor(View(a), d), out, true); return true; });
    }, "temperature"_a.noconvert(), "out"_a.noconvert());
    module.def("field_sound_speed", [](const Input& a, double gamma, double gas, const Output& out) {
        return primitive([&](r::Diagnostics& d) { fill(c::field_sound_speed(View(a), gamma, gas, d), out, true); return true; });
    }, "temperature"_a.noconvert(), "gamma"_a, "gas_constant"_a, "out"_a.noconvert());
    module.def("field_mach_max", [](const Input& a, const Input& b) {
        return primitive([&](r::Diagnostics& d) { return c::field_mach_max(View(a), View(b), d); });
    }, "speed"_a.noconvert(), "sound"_a.noconvert());
    module.def("mach_limit_array_flags", [](double mach, const Input& limit) {
        return primitive([&](r::Diagnostics&) { return c::mach_limit_array_flags(mach, View(limit)); });
    }, "mach"_a, "limit"_a.noconvert());
    output_array(module, "box_density_length_array", c::box_density_length_array);
    output_array(module, "box_bulk_mass_array", c::box_bulk_mass_array);
    output_array(module, "box_solid_mass_array", c::box_solid_mass_array);
}

void bind_result(nb::module_& module) {
    module.attr("INTERFACE_VERSION") = 3;
    module.attr("BUILD_ID") = TPMSHX_BINDING_BUILD_ID;
    bind_checks(module);
    output_array(module, "pressure_ratio", m::pressure_ratio);
    output_array(module, "pressure_face", m::pressure_face);
    output_array(module, "capture_area_weights", m::capture_area_weights);
    module.def("capture_area", [](const Input& dx, const Input& dy) {
        return primitive([&](r::Diagnostics& d) { return m::capture_area(View(dx), View(dy), d); });
    }, "dx"_a.noconvert(), "dy"_a.noconvert());
    for (const auto& entry : {std::make_pair("zone_mean", b::zone_mean), std::make_pair("zone_std", b::zone_std)}) {
        module.def(entry.first, [fn = entry.second](const Input& a, const std::optional<Input>& weights) {
            return primitive([&](r::Diagnostics& d) {
                if (!weights) return fn(View(a), nullptr, d).value;
                const View source(*weights);
                const r::Array w(source.raw());
                return fn(View(a), &w, d).value;
            });
        }, "values"_a.noconvert(), "weights"_a.noconvert().none());
    }
    for (const auto& entry : {std::make_pair("zone_minimum", b::zone_minimum), std::make_pair("zone_maximum", b::zone_maximum)}) {
        module.def(entry.first, [fn = entry.second](const Input& a) {
            return primitive([&](r::Diagnostics&) { return fn(View(a)).value; });
        }, "values"_a.noconvert());
    }
    module.def("zone_spread", [](const Input& a) {
        return primitive([&](r::Diagnostics& d) { return b::zone_spread(View(a), d).value; });
    }, "values"_a.noconvert());
    module.def("zone_power_two", [](const Input& a, const Output& out) {
        return primitive([&](r::Diagnostics& d) { fill(b::zone_power_two(View(a), d), out, false); return true; });
    }, "values"_a.noconvert(), "out"_a.noconvert());
    output_array(module, "zone_speed_from_squared", b::zone_speed_from_squared);
    scalar(module, "zone_cv", b::zone_cv);
    module.def("zone_temperatures", [](const std::array<Input, 2>& widths, const std::array<Input, 3>& fields,
        const Labels& labels, std::size_t count, double length, double height, const Input& x, const Input& y) {
        const View wx(widths[0]), wy(widths[1]), ta(fields[0]), tb(fields[1]), ts(fields[2]);
        const r::RawArray raw_widths[]{wx.raw(), wy.raw()}, raw_fields[]{ta.raw(), tb.raw(), ts.raw()};
        const auto shape = dimensions(labels);
        const r::RawLabels raw_labels{labels.data(), shape.size(), shape.data()};
        std::vector<tpmshx_result_zone_temperatures_v1> rows(count);
        std::vector<double> xp(x.size()), yp(y.size());
        r::Diagnostics d{};
        Status status;
        char error[4096]{};
        {
            nb::gil_scoped_release release;
            status.code = r::stage::capture_zone_temperatures(raw_widths, &raw_labels, raw_fields,
                count, rows.data(), length, height, x.data(), xp.size(), xp.data(), y.data(), yp.size(), yp.data(),
                &d, error, sizeof(error));
        }
        status.cause = d.python_cause;
        status.error_number = d.error_number;
        status.message = error;
        nb::list stats;
        if (!status.code) {
            for (const auto& row : rows)
                stats.append(nb::make_tuple(row.cells, values(row.mean), values(row.deviation),
                                            values(row.minimum), values(row.maximum)));
        }
        return outcome(nb::make_tuple(stats, xp, yp), status, d);
    }, "widths"_a.noconvert(), "fields"_a.noconvert(), "labels"_a.noconvert(), "count"_a.noconvert(),
       "length"_a, "height"_a, "x"_a.noconvert(), "y"_a.noconvert());
    bind_evidence(module);
}
}  // namespace tpmshx::bindings

NB_MODULE(_tm1_result, module) {
    nanobind::set_leak_warnings(false);
    tpmshx::bindings::bind_result(module);
}
