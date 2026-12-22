#pragma once

#include "common/ndarray.hpp"
#include "../solver/stage/stage_capture_2d.hpp"
#include "tpmshx/result_core.hpp"
#include "tpmshx/run_state.hpp"
#include <nanobind/stl/array.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <map>

namespace tpmshx::bindings {
template<class... Fields> nb::dict fields_dict(const Fields&... fields) {
    nb::dict row;
    ((row[fields.name_] = fields.value), ...);
    return row;
}

template<class T> nb::object scalar(const T* p) { return p ? nb::cast(*p) : nb::none(); }

template<class T> nb::tuple sequence(const T* values, size_t count) {
    nb::list out;
    for (size_t i = 0; i < count; ++i) out.append(values[i]);
    return nb::tuple(out);
}

template<class T, size_t N> nb::tuple sequence(const T (&values)[N]) { return sequence(values, N); }

template<class Fn> nb::list items(size_t count, Fn fn) {
    nb::list out;
    for (size_t i = 0; i < count; ++i) out.append(fn(i));
    return out;
}

struct PlaneArrays {
    nb::object frombuffer = nb::module_::import_("numpy").attr("frombuffer");
    using Key = std::pair<const double*, std::vector<size_t>>;
    std::map<Key, nb::object> arrays;
    std::map<std::pair<const double*, size_t>, nb::bytes> buffers;

    nb::object get(const tpmshx_result_array_v2& value) {
        const result::Array array(value);
        std::vector<size_t> shape;
        for (size_t i = 0; i < value.rank; ++i) shape.push_back(value.shape[i]);
        auto [it, inserted] = arrays.try_emplace({value.data, shape});
        if (inserted) {
            auto [buffer, fresh] = buffers.try_emplace({value.data, array.size()});
            if (fresh) buffer->second = nb::bytes(value.data, array.size() * sizeof(double));
            it->second = frombuffer(buffer->second, "float64").attr("reshape")(nb::cast(shape));
        }
        return it->second;
    }
    nb::object get(const tpmshx_result_array_v2* p) { return p ? get(*p) : nb::none(); }
    nb::object scalar_array(const double* p) { return p ? get(tpmshx_result_array_v2{p, 0, nullptr}) : nb::none(); }
    nb::object flat(const tpmshx_model_h_array_v1& a) {
        return a.size ? get(tpmshx_result_array_v2{a.data, 1, &a.size}) : nb::none();
    }
    template<size_t N> nb::list flats(const tpmshx_model_h_array_v1 (&a)[N]) {
        return items(N, [&](size_t i) { return flat(a[i]); });
    }
    nb::list group(const tpmshx_result_array_v2* a, size_t count) {
        return items(count, [&](size_t i) { return get(a[i]); });
    }
    nb::dict named(const tpmshx_stage_named_array_v1* a, size_t count) {
        nb::dict out;
        for (size_t i = 0; i < count; ++i) out[a[i].name] = get(a[i].value);
        return out;
    }
};
nb::dict plane_evidence(PlaneArrays&, const tpmshx_result_evidence_v1&);
nb::dict energy_settings(const tpmshx_energy_effective_settings_v1&);
nb::dict energy_result(const tpmshx_energy_result_v1&);
nb::dict enthalpy_view(const tpmshx_enthalpy_result_v1&);
nb::list closure_list(const tpmshx_stage_range_record_v1*, size_t);
RunStateRecord read_run_state(nb::dict);
nb::dict detach_run_state(const RunStateRecord&);
}  // namespace tpmshx::bindings
