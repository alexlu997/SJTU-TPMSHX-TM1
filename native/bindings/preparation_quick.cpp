#include "preparation_common.hpp"
#include "../preprocess/quick_design_prepare.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace tpmshx::bindings {
namespace {
using namespace nb::literals;

nb::tuple pack_quick_ranges(const std::vector<prep::QuickDesignRange>& ranges) {
    nb::list out;
    for (const auto& r : ranges) {
        out.append(nb::make_tuple(
            nb::bytes(r.label.data(), r.label.size()),
            r.side,
            nb::make_tuple(r.bounds[0], r.bounds[1]),
            r.temperature_K));
    }
    return nb::tuple(out);
}

nb::tuple pack_quick_pressures(const std::array<prep::DfPressure, 2>& pressures) {
    nb::list out;
    for (const auto& item : pressures) {
        nb::list events;
        for (const auto code : item.floating_events) events.append(nb::cast(code));
        out.append(nb::make_tuple(nb::tuple(events), item.no_positive_outlet, item.outlet_squared_Pa));
    }
    return nb::tuple(out);
}

nb::tuple pack_quick_drag(const prep::QuickDesignPressure& pressure) {
    nb::list sides;
    for (const auto& side : pressure.drag) {
        sides.append(nb::make_tuple(side.scale_F, side.campaign, side.scope, side.geometry_transfer));
    }
    return nb::make_tuple(nb::tuple(sides), pressure.stayed_smooth, pressure.drag_reason);
}

nb::tuple pack_quick_pressure(const prep::QuickDesignPressure& pressure) {
    return nb::make_tuple(
        nb::make_tuple(pressure.fractions[0], pressure.fractions[1]),
        pack_quick_ranges(pressure.ranges),
        nb::make_tuple(pressure.floating_events[0], pressure.floating_events[1],
                       pressure.floating_events[2], pressure.floating_events[3]),
        pack_quick_pressures(pressure.inlet_pressure),
        pack_quick_drag(pressure));
}

struct UnpackedQuickInput {
    prep::QuickDesignInput input;
    std::array<DoubleReadView, 3> initial_views;
};

UnpackedQuickInput unpack_quick_input(nb::handle values_obj, nb::handle topology_obj,
                                      nb::handle arrangement_obj, nb::handle property_mode_obj,
                                      nb::handle fluids_obj, nb::handle have_height_obj,
                                      nb::handle chi_obj, nb::handle strict_obj,
                                      nb::handle initial_obj, nb::handle df_mode_obj) {
    UnpackedQuickInput out;
    auto values = nb::cast<nb::tuple>(values_obj, false);
    if (values.size() != prep::quick_value_count)
        throw nb::value_error("quick-design values require 13 entries");
    for (std::size_t i = 0; i < prep::quick_value_count; ++i)
        out.input.values[i] = strict_number<double>(values[i]);
    out.input.topology = nb::cast<std::string>(topology_obj, false);
    out.input.arrangement = nb::cast<std::string>(arrangement_obj, false);
    out.input.property_mode = nb::cast<std::string>(property_mode_obj, false);
    auto fluids = nb::cast<nb::tuple>(fluids_obj, false);
    if (fluids.size() != 2) throw nb::value_error("quick-design fluids require 2 entries");
    for (std::size_t i = 0; i < 2; ++i)
        out.input.fluids[i] = nb::cast<std::string>(fluids[i], false);
    out.input.have_height = strict_bool(have_height_obj);
    if (!chi_obj.is_none()) out.input.chi = strict_number<double>(chi_obj);
    out.input.strict = strict_bool(strict_obj);
    if (!df_mode_obj.is_none()) out.input.df_mode = strict_number<std::uint32_t>(df_mode_obj);
    if (!initial_obj.is_none()) {
        auto pair = nb::cast<nb::tuple>(initial_obj, false);
        if (pair.size() != 2) throw nb::value_error("quick-design initial requires (shape, buffers)");
        auto shape = nb::cast<nb::tuple>(pair[0], false);
        if (shape.size() != 3) throw nb::value_error("quick-design initial shape requires 3 entries");
        for (std::size_t i = 0; i < 3; ++i)
            out.input.initial_shape[i] = strict_number<std::size_t>(shape[i]);
        auto bufs = nb::cast<nb::tuple>(pair[1], false);
        if (bufs.size() != 3) throw nb::value_error("quick-design initial buffers require 3 entries");
        for (std::size_t i = 0; i < 3; ++i) {
            out.initial_views[i] = DoubleReadView::from(bufs[i], "initial");
            out.input.initial[i] = out.initial_views[i].view();
        }
        out.input.warm_start = true;
    }
    return out;
}

class QuickPrepared {
public:
    explicit QuickPrepared(prep::QuickDesignPrepared value) : value_(std::move(value)) {}

    bool closed() const { return !value_; }
    void close() { value_.reset(); }

    const prep::QuickDesignPrepared& require() const {
        if (!value_) throw nb::value_error("quick prepared handle is closed");
        return *value_;
    }

    nb::tuple pressure_info() const {
        return pack_quick_pressure(require().pressure);
    }

    nb::tuple fractions() const {
        const auto& f = require().pressure.fractions;
        return nb::make_tuple(f[0], f[1]);
    }

    nb::tuple snapshot() const {
        const auto& v = require();
        nb::list axes;
        for (std::size_t i = 0; i < 3; ++i)
            axes.append(nb::make_tuple(bytes_from_vec(v.widths[i]), bytes_from_vec(v.edges[i])));
        const auto& c = v.controls;
        auto controls = nb::make_tuple(
            c.dir_b, c.ny, c.nz, c.max_iterations, c.alpha,
            c.q_relative_tolerance, c.chunk_iterations,
            c.have_q_relative_tolerance, c.have_chunk_iterations);
        return nb::make_tuple(
            nb::make_tuple(v.shape[0], v.shape[1], v.shape[2]),
            nb::tuple(axes),
            bytes_from_vec(v.epsilon),
            bytes_from_vec(v.epsilon_a),
            bytes_from_vec(v.solid_conductivity),
            controls,
            nb::make_tuple(v.pressure.fractions[0], v.pressure.fractions[1]),
            v.cell_length_m,
            v.wall_thickness_m,
            v.geometry.area_density,
            v.geometry.hydraulic_diameter);
    }

private:
    std::optional<prep::QuickDesignPrepared> value_;
};

template<class Work>
nb::tuple run_quick_call(Work&& work) {
    using Value = std::invoke_result_t<Work&>;
    std::optional<Value> result;
    int status = 0;
    std::uint32_t geometry_reason = 0;
    std::string message;
    struct VelocityDetail {
        std::string side;
        std::string fluid;
        double inlet_u = 0.;
        double lo = 0.;
        double hi = 0.;
    };
    std::optional<VelocityDetail> velocity_detail;
    {
        nb::gil_scoped_release release;
        try {
            result.emplace(work());
        } catch (const tpmshx::geometry::ScalarGeometryError& problem) {
            status = 1;
            geometry_reason = static_cast<std::uint32_t>(problem.reason);
            message = problem.what();
        } catch (const prep::QuickDesignDragVelocityError& problem) {
            status = 1;
            message = problem.what();
            velocity_detail = VelocityDetail{
                problem.side(), problem.fluid(), problem.inlet_u_mps(),
                problem.application_u_mps()[0], problem.application_u_mps()[1],
            };
        } catch (const prep::QuickDesignStateError& problem) {
            status = problem.status();
            message = problem.what();
        } catch (const tpmshx::grid::ZeroDivision& problem) {
            status = TPMSHX_PREPARATION_SCALAR_DIVISION;
            message = problem.what();
        } catch (const std::invalid_argument& problem) {
            status = 1;
            message = problem.what();
        } catch (const std::bad_alloc&) {
            status = 2;
            message = "preparation allocation failed";
        } catch (const std::exception& problem) {
            status = 3;
            message = problem.what();
        }
    }
    if (status) {
        nb::object detail = nb::none();
        if (velocity_detail) {
            detail = nb::make_tuple(
                std::string("df_velocity_window"),
                velocity_detail->side,
                velocity_detail->fluid,
                velocity_detail->inlet_u,
                velocity_detail->lo,
                velocity_detail->hi);
        }
        return nb::make_tuple(status, message, geometry_reason, detail);
    }
    if constexpr (std::is_same_v<Value, prep::QuickDesignPrepared>) {
        return nb::make_tuple(0, message, 0u, nb::cast(std::make_unique<QuickPrepared>(std::move(*result))));
    } else {
        return nb::make_tuple(0, message, 0u, pack_quick_pressure(*result));
    }
}

}  // namespace

void bind_preparation_quick(nb::module_& module) {
    nb::class_<QuickPrepared>(module, "QuickPrepared")
        .def_prop_ro("closed", &QuickPrepared::closed)
        .def("close", &QuickPrepared::close)
        .def("pressure_info", &QuickPrepared::pressure_info)
        .def_prop_ro("fractions", &QuickPrepared::fractions)
        .def("snapshot", &QuickPrepared::snapshot);

    module.def("prepare_quick_design",
        [](nb::handle values_obj, nb::handle topology_obj, nb::handle arrangement_obj,
           nb::handle property_mode_obj, nb::handle fluids_obj, nb::handle have_height_obj,
           nb::handle chi_obj, nb::handle strict_obj, nb::handle initial_obj, nb::handle df_mode_obj) {
            auto unpacked = unpack_quick_input(
                values_obj, topology_obj, arrangement_obj, property_mode_obj,
                fluids_obj, have_height_obj, chi_obj, strict_obj, initial_obj, df_mode_obj);
            return run_quick_call([&] { return prep::prepare_quick_design(unpacked.input); });
        },
        "values"_a, "topology"_a, "arrangement"_a, "property_mode"_a, "fluids"_a,
        "have_height"_a, "chi"_a.none(), "strict"_a, "initial"_a.none(), "df_mode"_a = 0);

    module.def("quick_pressure_fractions",
        [](nb::handle values_obj, nb::handle topology_obj, nb::handle arrangement_obj,
           nb::handle property_mode_obj, nb::handle fluids_obj, nb::handle have_height_obj,
           nb::handle chi_obj, nb::handle strict_obj, nb::handle df_mode_obj) {
            auto unpacked = unpack_quick_input(
                values_obj, topology_obj, arrangement_obj, property_mode_obj,
                fluids_obj, have_height_obj, chi_obj, strict_obj, nb::none(), df_mode_obj);
            return run_quick_call([&] { return prep::quick_pressure_fractions(unpacked.input); });
        },
        "values"_a, "topology"_a, "arrangement"_a, "property_mode"_a, "fluids"_a,
        "have_height"_a, "chi"_a.none(), "strict"_a, "df_mode"_a = 0);
}

}  // namespace tpmshx::bindings
