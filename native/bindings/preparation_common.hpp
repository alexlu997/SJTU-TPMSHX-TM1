#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include "tpmshx/finite_volume.hpp"
#include "tpmshx/preparation_case.hpp"
#include "../preprocess/preparation_properties.hpp"
#include "../preprocess/scalar_cache.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace tpmshx::bindings {
namespace nb = nanobind;
namespace prep = tpmshx::preparation;

inline bool is_bool_object(nb::handle value) {
    if (PyBool_Check(value.ptr())) return true;
    if (PyFloat_CheckExact(value.ptr()) || PyLong_CheckExact(value.ptr())) return false;
    nb::handle cls = value.type();
    nb::str type_str = nb::type_name(cls);
    const char* name = type_str.c_str();
    if (std::strcmp(name, "bool") != 0 && std::strcmp(name, "bool_") != 0 &&
        std::strcmp(name, "numpy.bool") != 0 && std::strcmp(name, "numpy.bool_") != 0)
        return false;
    nb::object mod = nb::getattr(cls, "__module__", nb::none());
    return nb::isinstance<nb::str>(mod) && std::strcmp(nb::cast<nb::str>(mod).c_str(), "numpy") == 0;
}

template<class T> T strict_number(nb::handle value) {
    if (is_bool_object(value))
        throw nb::type_error("Boolean input is not a physical value");
    try {
        if constexpr (std::is_floating_point_v<T>) {
            if (PyFloat_Check(value.ptr()) || PyLong_Check(value.ptr()))
                return nb::cast<T>(value, true);
            return nb::cast<T>(value, false);
        } else {
            return nb::cast<T>(value, false);
        }
    } catch (const nb::cast_error&) {
        throw nb::type_error("expected a real number");
    }
}

inline bool strict_bool(nb::handle value) {
    if (!PyBool_Check(value.ptr()))
        throw nb::type_error("flag input must be a Python bool");
    return nb::cast<bool>(value, false);
}

template<class T> struct BufferView {
    using Array = nb::ndarray<nb::numpy, T, nb::c_contig, nb::device::cpu>;
    nb::object holder;
    T* data = nullptr;
    std::size_t size = 0;

    BufferView() = default;

    static BufferView from(nb::handle value, const char* label) {
        if (!PyObject_CheckBuffer(value.ptr()))
            throw nb::type_error((std::string(label) + " must support the Python buffer protocol").c_str());
        PyObject* view = PyMemoryView_FromObject(value.ptr());
        if (!view) throw nb::python_error();
        auto owned = nb::steal<nb::object>(view);
        if constexpr (!std::is_const_v<T>) {
            if (nb::cast<bool>(owned.attr("readonly"), false))
                throw nb::type_error((std::string(label) + " buffer is not writable").c_str());
        }
        Array arr;
        try {
            arr = nb::cast<Array>(owned, false);
        } catch (const nb::cast_error&) {
            throw nb::type_error((std::string(label) + " must be a contiguous matching-dtype buffer").c_str());
        }
        using Base = std::remove_const_t<T>;
        if (arr.size() && reinterpret_cast<std::uintptr_t>(arr.data()) % alignof(Base) != 0)
            throw nb::value_error((std::string(label) + " must be aligned").c_str());
        BufferView result;
        result.data = arr.data();
        result.size = arr.size();
        result.holder = std::move(owned);
        return result;
    }

    static BufferView optional(nb::handle value, const char* label) {
        if (value.is_none()) return {};
        return from(value, label);
    }

    ArrayView<const std::remove_const_t<T>> view() const { return {data, size}; }
    prep::PropertyInput prop_input() const { return {{data, size}}; }
};

using DoubleReadView = BufferView<const double>;
using DoubleWriteView = BufferView<double>;
using Uint32ReadView = BufferView<const std::uint32_t>;
using Int64WriteView = BufferView<std::int64_t>;

template<class A, class B>
inline bool buffers_overlap(const A& first, const B& second) {
    if (!first.size || !second.size) return false;
    const auto a0 = reinterpret_cast<std::uintptr_t>(first.data);
    const auto a1 = a0 + first.size * sizeof(*first.data);
    const auto b0 = reinterpret_cast<std::uintptr_t>(second.data);
    const auto b1 = b0 + second.size * sizeof(*second.data);
    return a0 < b1 && b0 < a1;
}

template<class Out, class... Others>
inline void reject_output_overlap(const Out& out, const Others&... others) {
    if ((buffers_overlap(out, others) || ...))
        throw std::invalid_argument("output buffer overlaps another operand");
}

template<class T>
inline nb::bytes bytes_from_vec(const std::vector<T>& values) {
    if (values.empty()) return nb::bytes("", 0);
    return nb::bytes(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(T));
}

inline std::vector<std::uint32_t> trim_events(const std::array<std::uint32_t, prep::property_event_count>& events) {
    std::size_t used = events.size();
    while (used && !events[used - 1]) --used;
    return {events.begin(), events.begin() + static_cast<std::ptrdiff_t>(used)};
}

inline std::vector<std::uint32_t> fp_events(const tpmshx_preparation_fp_failure_v1& fp) {
    if (fp.event_count > TPMSHX_PREPARATION_FP_EVENT_COUNT
        || fp.python_cause > TPMSHX_PREPARATION_TYPE_ERROR)
        throw std::runtime_error("invalid internal pressure failure diagnostics");
    return {fp.events, fp.events + fp.event_count};
}

inline nb::object pack_fp_failure(const tpmshx_preparation_fp_failure_v1& fp) {
    const auto events = fp_events(fp);
    return nb::make_tuple(fp.python_cause, nb::cast(events));
}

inline nb::object pack_property_failure(const prep::PropertyFailure& failure,
                                        const std::string& message = {},
                                        std::size_t cause_offset = std::string::npos) {
    const auto events = fp_events(failure.fp);
    nb::object cause = nb::none();
    if (cause_offset != std::string::npos && cause_offset < message.size())
        cause = nb::cast(message.substr(cause_offset));
    return nb::make_tuple(
        failure.reason, failure.input, failure.index, failure.first_t_index, failure.first_p_index,
        failure.temperature, failure.pressure, failure.detail,
        failure.fp.python_cause, nb::cast(events), cause);
}

inline nb::object pack_range_sample(const prep::PreparationRangeSample& sample) {
    return nb::make_tuple(
        sample.have_finite, sample.minimum, sample.maximum,
        sample.minimum_index, sample.maximum_index,
        sample.low, sample.high, sample.size, sample.nonfinite);
}

inline nb::tuple pack_range(const prep::PreparationRange& range) {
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

struct CallbackAbort {};

struct PreparationCallbacksHost {
    nb::object on_event = nb::none();
    nb::object on_validate = nb::none();
    nb::object on_range = nb::none();
    nb::object on_notice = nb::none();
    bool validate_grid_stage = false;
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
        auto& host = *static_cast<PreparationCallbacksHost*>(ctx);
        if (host.on_event.is_none()) return;
        host.invoke([&] {
            host.on_event(static_cast<std::uint32_t>(item.kind),
                          item.logger, item.message, item.floating_event);
        });
    }

    static void validate_host(void* ctx, std::uint32_t stage, std::uint32_t step) {
        auto& host = *static_cast<PreparationCallbacksHost*>(ctx);
        if (host.on_validate.is_none()) return;
        host.invoke([&] { host.on_validate(stage, step); });
    }

    static void validate_grid(void* ctx) {
        validate_host(ctx, 3u, 2u);
    }

    static void observe_range(void* ctx, const prep::PreparationRange& range,
                              bool cached, std::optional<double> scalar) {
        auto& host = *static_cast<PreparationCallbacksHost*>(ctx);
        if (host.on_range.is_none()) return;
        host.invoke([&] {
            nb::object scalar_obj = scalar ? nb::cast(*scalar) : nb::none();
            host.on_range(pack_range(range), range.bounds_list, cached, scalar_obj);
        });
    }

    static void observe_notice(void* ctx, std::uint32_t kind, std::uint32_t side,
                               double value, const std::string& message) {
        auto& host = *static_cast<PreparationCallbacksHost*>(ctx);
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
            (validate_grid_stage && !on_validate.is_none()) ? validate_grid : nullptr,
        };
    }
};

inline prep::Sco2NuSelection unpack_sco2_nu(nb::handle obj) {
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

inline PreparationCallbacksHost unpack_callbacks(nb::handle obj, bool allow_grid_stage = false) {
    PreparationCallbacksHost host;
    if (obj.is_none()) return host;
    auto row = nb::cast<nb::tuple>(obj, false);
    if (row.size() != 4 && row.size() != 5)
        throw nb::value_error("callbacks require 4 or 5 entries");
    host.on_event = nb::borrow<nb::object>(row[0]);
    host.on_validate = nb::borrow<nb::object>(row[1]);
    host.on_range = nb::borrow<nb::object>(row[2]);
    host.on_notice = nb::borrow<nb::object>(row[3]);
    if (row.size() == 5) {
        host.validate_grid_stage = strict_bool(row[4]);
        if (host.validate_grid_stage && host.on_validate.is_none())
            throw nb::value_error("validate_grid_stage requires validate_host_input");
        if (host.validate_grid_stage && !allow_grid_stage)
            throw nb::value_error("3D host callbacks cannot enable validate_grid_stage");
    }
    return host;
}

struct PreparationFailureInfo {
    std::uint32_t kind = 0;
    std::uint32_t side = 2;
    bool have_property = false;
    prep::PropertyFailure property{};
    std::vector<prep::PreparationFailureCause> causes;
};

inline nb::tuple pack_preparation_failure(const PreparationFailureInfo& failure) {
    nb::list causes;
    for (const auto& item : failure.causes)
        causes.append(nb::make_tuple(item.kind, item.message));
    return nb::make_tuple(
        failure.kind, failure.side, failure.have_property,
        failure.have_property ? pack_property_failure(failure.property) : nb::none(),
        nb::tuple(causes));
}

template<class Work>
inline int run_preparation_guarded(PreparationCallbacksHost& host, PreparationFailureInfo& failure,
                                   std::string& message, Work&& work) {
    int status = 0;
    {
        nb::gil_scoped_release release;
        try {
            work();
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
        } catch (const tpmshx::grid::ZeroDivision& problem) {
            status = 1;
            message = problem.what();
            failure.kind = 3;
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
    return status;
}

inline void copy_out(const std::vector<double>& source, const DoubleWriteView& target, const char* message) {
    if (source.size() != target.size) throw std::runtime_error(message);
    if (!source.empty()) std::copy(source.begin(), source.end(), target.data);
}

prep::TableValue extract_sigmoid_table(nb::handle obj, std::uint32_t& topology, std::size_t& resolution);

void bind_preparation_flow(nb::module_& module);
void bind_preparation_properties(nb::module_& module);
void bind_preparation_df(nb::module_& module);
void bind_preparation_inlet_lut(nb::module_& module);
void bind_preparation_cases(nb::module_& module);
void bind_preparation_quick(nb::module_& module);

}  // namespace tpmshx::bindings
