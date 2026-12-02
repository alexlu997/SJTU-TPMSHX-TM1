#include "solver_volume_input.hpp"
#include "solver_plane_arrays.hpp"
#include "common/arrays.hpp"
#include "../solver/stage_capture_3d.hpp"
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>
#include <utility>

namespace tpmshx::bindings {
nb::dict detach_volume(stages::Capture3D&, bool emit_audit);

namespace {
using namespace nb::literals;

template<class Work> auto native_volume(Work&& work) {
    nb::gil_scoped_release release;
    try {
        return work();
    } catch (const stages::VolumeError&) {
        throw;
    } catch (const std::invalid_argument& e) {
        throw stages::VolumeError(1, e.what());
    } catch (const std::domain_error& e) {
        throw stages::VolumeError(3, e.what());
    } catch (const std::exception& e) {
        throw stages::VolumeError(4, e.what());
    } catch (...) {
        throw stages::VolumeError(4, "unknown native 3D stage failure");
    }
}

struct VolumeViews {
    std::vector<View> storage;
    std::vector<result::RawArray> raw;
    explicit VolumeViews(const std::vector<Input>& inputs) {
        for (const auto& a : inputs) storage.emplace_back(a);
        for (const auto& v : storage) raw.push_back(v.raw());
    }
};

bool check_volume_mesh(const std::array<Input, 3>& widths, const std::array<Input, 3>& edges,
    const std::array<double, 4>& geometry, const std::vector<Input>& fields, const std::vector<Input>& sides,
    const std::array<std::optional<std::array<int32_t, 6>>, 2>& axes) {
    if ((!fields.empty() && fields.size() != 3) || (!sides.empty() && sides.size() != 2)) return false;
    const VolumeViews w({widths[0], widths[1], widths[2]}), e({edges[0], edges[1], edges[2]}), f(fields), s(sides);
    tpmshx_stage_mesh_v1 m{};
    m.dimension = 3;
    std::copy(w.raw.begin(), w.raw.end(), m.widths);
    std::copy(e.raw.begin(), e.raw.end(), m.edges);
    std::copy(f.raw.begin(), f.raw.end(), m.fields);
    std::copy(s.raw.begin(), s.raw.end(), m.side_geometry);
    m.area_density = geometry[0];
    m.hydraulic_diameter = geometry[1];
    m.porosity = geometry[2];
    m.split_a = geometry[3];
    for (size_t i = 0; i < 2; ++i) {
        if (!axes[i]) continue;
        m.axis_present[i] = 1;
        std::copy(axes[i]->begin(), axes[i]->end(), m.axes[i]);
    }
    nb::gil_scoped_release release;
    return stages::prepare_solver_mesh(m);
}

struct VolumeRun {
    std::unique_ptr<VolumeInputHolder> input;
    nb::tuple callbacks;
    std::unique_ptr<stages::SavedVolumeRun> run;
    std::exception_ptr problem;
    bool busy{};

    struct Access {
        VolumeRun& owner;
        explicit Access(VolumeRun& r) : owner(r) {
            if (!r.run) throw nb::value_error("native run is closed");
            if (r.busy) throw nb::value_error("native run is active");
            r.busy = true;
        }
        ~Access() { owner.busy = false; }
    };

    static int TPMSHX_THERMAL_CALL cancelled(void* p) {
        auto& r = *static_cast<VolumeRun*>(p);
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
    static void TPMSHX_THERMAL_CALL progress(void* p, double percent) {
        static_cast<VolumeRun*>(p)->notify(1, percent);
    }
    static void TPMSHX_THERMAL_CALL outer(void* p, size_t done, size_t total) {
        static_cast<VolumeRun*>(p)->notify(2, done, total);
    }
    void check_callback() {
        if (problem) std::rethrow_exception(std::exchange(problem, {}));
    }
    template<class Work> auto execute(Work&& work) {
        try {
            auto value = native_volume(std::forward<Work>(work));
            check_callback();
            return value;
        } catch (...) {
            check_callback();
            throw;
        }
    }

    VolumeRun(nb::dict saved, nb::dict options, const std::string& id, const std::optional<std::string>& tables,
        nb::int_ threads, nb::callable cancel, nb::callable notify_progress, nb::callable notify_outer, nb::object state)
        : input(std::make_unique<VolumeInputHolder>(saved, options)),
          callbacks(nb::make_tuple(cancel, notify_progress, notify_outer)) {
        if (PyBool_Check(threads.ptr())) throw nb::type_error("native numeric input does not accept bool");
        stages::VolumeHostControl control{id.c_str(), tables ? tables->c_str() : nullptr, nb::cast<size_t>(threads, false),
            {cancelled, progress, outer, this}};
        std::optional<RunStateRecord> record;
        if (!state.is_none()) record = read_run_state(nb::cast<nb::dict>(state, false));
        run = execute([&] { return std::make_unique<stages::SavedVolumeRun>(input->saved, input->request, control,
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
            VolumeRun& owner;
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
    nb::dict take_result(bool emit_audit) {
        Access access(*this);
        auto capture = execute([&] { return run->take_result(); });
        return detach_volume(*capture, emit_audit);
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
            auto& r = *nb::inst_ptr<VolumeRun>(self);
            Py_VISIT(r.callbacks.ptr());
            if (r.input) {
                Py_VISIT(r.input->owners.ptr());
                for (PyObject* owner : r.input->dlpack_refs) Py_VISIT(owner);
            }
        }
        return 0;
    }
    static int clear(PyObject* self) {
        if (nb::inst_ready(self)) nb::inst_ptr<VolumeRun>(self)->close();
        return 0;
    }
};
}  // namespace

void bind_volume(nb::module_& module) {
    using namespace nb::literals;
    auto error = nb::steal<nb::object>(PyErr_NewException("_tm1_solver.VolumeError", PyExc_RuntimeError, nullptr));
    module.attr("VolumeError") = error;
    nb::register_exception_translator([](const std::exception_ptr& problem, void* type) {
        try { std::rethrow_exception(problem); }
        catch (const stages::VolumeError& e) {
            PyErr_SetObject(static_cast<PyObject*>(type), nb::make_tuple(e.status, e.what()).ptr());
        }
    }, error.ptr());
    static PyType_Slot slots[]{{Py_tp_traverse, reinterpret_cast<void*>(VolumeRun::traverse)},
                               {Py_tp_clear, reinterpret_cast<void*>(VolumeRun::clear)}, {0, nullptr}};
    nb::class_<VolumeRun>(module, "Run3D", nb::type_slots(slots), nb::is_weak_referenceable())
        .def(nb::init<nb::dict, nb::dict, const std::string&, const std::optional<std::string>&, nb::int_,
                      nb::callable, nb::callable, nb::callable, nb::object>(),
            "saved"_a.noconvert(), "options"_a.noconvert(), "result_id"_a.noconvert(), "tables"_a.none().noconvert(),
            "threads"_a.noconvert(), "cancel"_a, "progress"_a, "outer"_a, "state"_a.none())
        .def_prop_ro("phase", &VolumeRun::phase)
        .def("advance", &VolumeRun::advance)
        .def("drive", &VolumeRun::drive, "checkpoint_due"_a.none() = nb::none())
        .def("snapshot", &VolumeRun::snapshot)
        .def("take_result", &VolumeRun::take_result, "emit_audit"_a.noconvert() = false)
        .def("close", &VolumeRun::close);
    module.def("admit_volume_flow", [](nb::handle value) {
        const uint32_t flag = PyBool_Check(value.ptr()) ? static_cast<uint32_t>(nb::cast<bool>(value, false))
                                                        : nb::cast<uint32_t>(value, false);
        native_volume([&] { stages::admit_volume_flow(flag); });
    }, "use_anderson"_a);
    module.def("check_volume_mesh", &check_volume_mesh, "widths"_a.noconvert(), "edges"_a.noconvert(),
        "geometry"_a.noconvert(), "fields"_a.noconvert(), "sides"_a.noconvert(), "axes"_a.noconvert());
}
}  // namespace tpmshx::bindings
