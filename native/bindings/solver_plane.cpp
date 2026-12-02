#include "solver_plane_input.hpp"
#include "../solver/stage_capture_2d.hpp"
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>
#include <utility>

namespace tpmshx::bindings {
nb::dict detach_plane(stages::Capture2D&);
void bind_plane_queries(nb::module_&);
namespace {
using namespace nb::literals;

template<class Work> auto native(Work&& work) {
    nb::gil_scoped_release release;
    try {
        return work();
    } catch (const stages::PlaneError&) {
        throw;
    } catch (const std::invalid_argument& e) {
        throw stages::PlaneError(1, e.what());
    } catch (const std::exception& e) {
        throw stages::PlaneError(5, e.what());
    } catch (...) {
        throw stages::PlaneError(5, "unknown native 2D stage failure");
    }
}

template<class T> bool state_array(nb::handle value, RunStateValue& result) {
    using Array = nb::ndarray<nb::numpy, const T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
    Array a;
    if (!nb::try_cast(value, a, false)) return false;
    if (reinterpret_cast<uintptr_t>(a.data()) % alignof(T)) throw nb::value_error("native state array must be aligned");
    std::vector<T> v(a.size());
    std::copy_n(a.data(), a.size(), v.begin());
    result = std::move(v);
    return true;
}
}  // namespace

RunStateRecord read_run_state(nb::dict state) {
    RunStateRecord record;
    record.reserve(state.size());
    for (auto [key, value] : state) {
        if (!nb::isinstance<nb::str>(key)) throw nb::value_error("native state field names must be nonempty strings without NUL");
        auto name = nb::cast<std::string>(key, false);
        if (name.empty() || name.find('\0') != std::string::npos)
            throw nb::value_error("native state field names must be nonempty strings without NUL");
        RunStateValue data;
        if (nb::isinstance<nb::str>(value)) data = nb::cast<std::string>(value, false);
        else if (!state_array<double>(value, data) && !state_array<uint64_t>(value, data)
            && !state_array<int64_t>(value, data) && !state_array<unsigned char>(value, data))
            throw nb::value_error("native state arrays must have one dimension and an exact supported dtype");
        record.push_back({std::move(name), std::move(data)});
    }
    return record;
}

nb::dict detach_run_state(const RunStateRecord& record) {
    const auto frombuffer = nb::module_::import_("numpy").attr("frombuffer");
    constexpr const char* types[]{"float64", "uint64", "int64", "uint8"};
    nb::dict fields;
    for (const auto& f : record) {
        fields[f.name.c_str()] = std::visit([&](const auto& v) -> nb::object {
            using T = typename std::decay_t<decltype(v)>::value_type;
            if constexpr (std::is_same_v<T, char>) return nb::cast(v);
            else return frombuffer(nb::bytes(v.data(), v.size() * sizeof(T)), types[f.value.index()]).attr("copy")();
        }, f.value);
    }
    return fields;
}

namespace {

struct PlaneRun {
    std::unique_ptr<PlaneInput> input;
    nb::tuple callbacks;
    std::unique_ptr<stages::SavedPlaneRun> run;
    std::exception_ptr problem;
    bool busy{};

    struct Access {
        PlaneRun& owner;
        explicit Access(PlaneRun& r) : owner(r) {
            if (!r.run) throw nb::value_error("native run is closed");
            if (r.busy) throw nb::value_error("native run is active");
            r.busy = true;
        }
        ~Access() { owner.busy = false; }
    };

    static int TPMSHX_THERMAL_CALL cancelled(void* p) {
        auto& r = *static_cast<PlaneRun*>(p);
        nb::gil_scoped_acquire gil;
        if (r.problem) return 1;
        try { return nb::cast<bool>(r.callbacks[0]()); }
        catch (...) { r.problem = std::current_exception(); return 1; }
    }
    template<class... Args> void notify(size_t index, Args... args) {
        nb::gil_scoped_acquire gil;
        if (problem) return;
        try { callbacks[index](args...); }
        catch (...) { problem = std::current_exception(); }
    }
    static void TPMSHX_THERMAL_CALL progress(void* p, size_t done, size_t total) {
        static_cast<PlaneRun*>(p)->notify(1, done, total);
    }
    static void TPMSHX_THERMAL_CALL residual(void* p, size_t side, size_t iteration, double value) {
        static_cast<PlaneRun*>(p)->notify(2, side, iteration, value);
    }
    void check_callback() {
        if (problem) std::rethrow_exception(std::exchange(problem, {}));
    }
    template<class Work> auto execute(Work&& work) {
        try {
            auto value = native(std::forward<Work>(work));
            check_callback();
            return value;
        } catch (...) {
            check_callback();
            throw;
        }
    }

    PlaneRun(nb::dict saved, nb::dict options, const std::string& id, const std::optional<std::string>& tables,
        nb::int_ threads, nb::callable cancel, nb::callable notify_progress, nb::callable notify_residual, nb::object state)
        : input(std::make_unique<PlaneInput>(saved, options)),
          callbacks(nb::make_tuple(cancel, notify_progress, notify_residual)) {
        if (PyBool_Check(threads.ptr())) throw nb::type_error("native numeric input does not accept bool");
        stages::PlaneControl control{id.c_str(), tables ? tables->c_str() : nullptr, nb::cast<size_t>(threads, false),
            {cancelled, progress, residual, this}};
        std::optional<RunStateRecord> record;
        if (!state.is_none()) record = read_run_state(nb::cast<nb::dict>(state, false));
        run = execute([&] { return std::make_unique<stages::SavedPlaneRun>(input->saved, input->request, control,
            record ? &*record : nullptr); });
    }
    int phase() {
        Access access(*this);
        return static_cast<int>(run->phase());
    }
    int advance() {
        Access access(*this);
        return static_cast<int>(execute([&] { return run->advance(); }));
    }
    int drive(nb::object predicate) {
        Access access(*this);
        struct Probe {
            PlaneRun& owner;
            nb::handle callable;
            static int TPMSHX_THERMAL_CALL check(void* p) {
                auto& probe = *static_cast<Probe*>(p);
                nb::gil_scoped_acquire gil;
                if (probe.owner.problem) return -1;
                try { return nb::cast<bool>(probe.callable()); }
                catch (...) { probe.owner.problem = std::current_exception(); return -1; }
            }
        } probe{*this, predicate};
        const auto due = predicate.is_none() ? nullptr : &Probe::check;
        return execute([&] { return run->drive(due, &probe); });
    }
    nb::dict snapshot() {
        Access access(*this);
        return detach_run_state(execute([&] { return run->snapshot(); }));
    }
    nb::dict take_result() {
        Access access(*this);
        auto capture = execute([&] { return run->take_result(); });
        return detach_plane(*capture);
    }
    void close() {
        if (busy) throw nb::value_error("native run is active");
        run.reset();
        input.reset();
        callbacks.reset();
        problem = {};
    }
    static int traverse(PyObject* self, visitproc visit, void* arg) {
        Py_VISIT(Py_TYPE(self));
        if (nb::inst_ready(self)) {
            auto& r = *nb::inst_ptr<PlaneRun>(self);
            Py_VISIT(r.callbacks.ptr());
            if (r.input) Py_VISIT(r.input->owners.ptr());
        }
        return 0;
    }
    static int clear(PyObject* self) {
        if (nb::inst_ready(self)) nb::inst_ptr<PlaneRun>(self)->close();
        return 0;
    }
};
}  // namespace

void bind_plane(nb::module_& module) {
    using namespace nb::literals;
    auto error = nb::steal<nb::object>(PyErr_NewException("_tm1_solver.PlaneError", PyExc_RuntimeError, nullptr));
    module.attr("PlaneError") = error;
    nb::register_exception_translator([](const std::exception_ptr& problem, void* type) {
        try { std::rethrow_exception(problem); }
        catch (const stages::PlaneError& e) {
            nb::list causes;
            for (uint32_t i = 0; i < e.detail.cause_count; ++i)
                causes.append(nb::make_tuple(e.detail.causes[i].kind, e.detail.causes[i].message));
            PyErr_SetObject(static_cast<PyObject*>(type), nb::make_tuple(e.status, e.what(), e.detail.side, causes).ptr());
        }
    }, error.ptr());
    static PyType_Slot slots[]{{Py_tp_traverse, reinterpret_cast<void*>(PlaneRun::traverse)},
                               {Py_tp_clear, reinterpret_cast<void*>(PlaneRun::clear)}, {0, nullptr}};
    nb::class_<PlaneRun>(module, "Run2D", nb::type_slots(slots), nb::is_weak_referenceable())
        .def(nb::init<nb::dict, nb::dict, const std::string&, const std::optional<std::string>&, nb::int_,
                      nb::callable, nb::callable, nb::callable, nb::object>(),
            "saved"_a.noconvert(), "options"_a.noconvert(), "result_id"_a.noconvert(), "tables"_a.none().noconvert(),
            "threads"_a.noconvert(), "cancel"_a, "progress"_a, "residual"_a, "state"_a.none())
        .def_prop_ro("phase", &PlaneRun::phase)
        .def("advance", &PlaneRun::advance)
        .def("drive", &PlaneRun::drive, "checkpoint_due"_a.none() = nb::none())
        .def("snapshot", &PlaneRun::snapshot)
        .def("take_result", &PlaneRun::take_result)
        .def("close", &PlaneRun::close);
    module.def("admit_plane_experiment", [](nb::dict data) {
        const auto spec = plane_experiment(data);
        native([&] { stages::admit_plane_experiment(spec); });
    });
    module.def("plane_application_hv", &stages::plane_application_hv,
               "area"_a.noconvert(), "surface_htc"_a.noconvert());
    bind_plane_queries(module);
}
}  // namespace tpmshx::bindings
