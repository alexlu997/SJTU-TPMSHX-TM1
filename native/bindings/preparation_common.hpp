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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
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

inline void copy_out(const std::vector<double>& source, const DoubleWriteView& target, const char* message) {
    if (source.size() != target.size) throw std::runtime_error(message);
    if (!source.empty()) std::copy(source.begin(), source.end(), target.data);
}

void bind_preparation_flow(nb::module_& module);
void bind_preparation_properties(nb::module_& module);
void bind_preparation_df(nb::module_& module);
void bind_preparation_inlet_lut(nb::module_& module);

}  // namespace tpmshx::bindings
