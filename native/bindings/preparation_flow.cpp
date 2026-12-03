#include "preparation_common.hpp"
#include "tpmshx/diagnostic_codes.hpp"
#include "tpmshx/grid.hpp"
#include "tpmshx/preparation_flow.hpp"

#include <array>
#include <limits>

namespace tpmshx::bindings {
namespace {
using namespace nb::literals;
namespace g = tpmshx::grid;

std::size_t checked_product(std::size_t first, std::size_t second) {
    if (second && first > std::numeric_limits<std::size_t>::max() / second)
        throw std::invalid_argument("preparation buffer extent overflows size_t");
    return first * second;
}

template<int DivisionStatus = tpmshx::diagnostic::flow_status::numeric_zero_division, class Work>
nb::tuple call_flow(Work&& work) {
    using Value = std::invoke_result_t<Work&>;
    using Stored = std::conditional_t<std::is_void_v<Value>, bool, Value>;
    std::optional<Stored> value;
    int status = 0;
    std::string message;
    {
        nb::gil_scoped_release release;
        try {
            if constexpr (std::is_void_v<Value>) {
                work();
                value.emplace(true);
            } else {
                value.emplace(work());
            }
        } catch (const g::ZeroDivision& error) {
            status = DivisionStatus;
            message = error.what();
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
    if constexpr (std::is_void_v<Value>) return nb::make_tuple(0, message, nb::none());
    else return nb::make_tuple(0, message, nb::cast(std::move(*value)));
}
}  // namespace

void bind_preparation_flow(nb::module_& module) {
    module.def("inlet_capacity_2d", [](nb::handle epsilon_obj, nb::handle opening_obj,
                                       nb::handle geometric_obj, nb::handle widths_obj,
                                       nb::handle density_obj, nb::handle depth_obj) {
        const auto e = DoubleReadView::from(epsilon_obj, "epsilon");
        const auto o = DoubleReadView::from(opening_obj, "opening");
        const auto a = DoubleReadView::from(geometric_obj, "geometric");
        const auto w = DoubleReadView::from(widths_obj, "widths");
        const double density = strict_number<double>(density_obj);
        const double depth = strict_number<double>(depth_obj);
        return call_flow([&] {
            if (e.size != o.size || e.size != a.size || e.size != w.size)
                throw std::invalid_argument("2D inlet buffer extents differ");
            return prep::inlet_capacity_2d(e.view(), o.view(), a.view(), w.view(), density, depth);
        });
    }, "epsilon"_a, "opening"_a, "geometric"_a, "widths"_a, "density"_a, "depth"_a);

    module.def("inlet_capacity_3d", [](nb::handle epsilon_obj, nb::handle shape_obj,
                                       nb::handle direction_obj, nb::handle widths1_obj,
                                       nb::handle widths2_obj, nb::handle opening_obj,
                                       nb::handle density_obj) {
        const auto e = DoubleReadView::from(epsilon_obj, "epsilon");
        const auto shape_seq = nb::cast<nb::tuple>(shape_obj, false);
        if (shape_seq.size() != 3)
            return nb::make_tuple(1, std::string("3D inlet shape needs three extents"), nb::none());
        const std::array<std::size_t, 3> shape{
            strict_number<std::size_t>(shape_seq[0]),
            strict_number<std::size_t>(shape_seq[1]),
            strict_number<std::size_t>(shape_seq[2]),
        };
        const auto direction = strict_number<std::int32_t>(direction_obj);
        const auto w1 = DoubleReadView::from(widths1_obj, "widths1");
        const auto w2 = DoubleReadView::from(widths2_obj, "widths2");
        const auto o = DoubleReadView::from(opening_obj, "opening");
        const double density = strict_number<double>(density_obj);
        return call_flow([&] {
            if (direction < 0 || direction > 5)
                throw std::invalid_argument("3D inlet direction must be in 0..5");
            const auto axes = g::axis_map(direction);
            if (!shape[0] || !shape[1] || !shape[2])
                throw std::invalid_argument("3D inlet shape is empty");
            if (e.size != checked_product(checked_product(shape[0], shape[1]), shape[2])
                || w1.size != shape[static_cast<std::size_t>(axes[0])]
                || w2.size != shape[static_cast<std::size_t>(axes[2])]
                || o.size != checked_product(w1.size, w2.size))
                throw std::invalid_argument("3D inlet buffer extents differ from the physical shape");
            return prep::inlet_capacity_3d(e.view(), shape, direction, w1.view(), w2.view(), o.view(), density);
        });
    }, "epsilon"_a, "shape"_a, "direction"_a, "widths1"_a, "widths2"_a, "opening"_a, "density"_a);

    module.def("inlet_speeds", [](nb::handle targets_obj, nb::handle capacities_obj) {
        const auto targets = DoubleReadView::from(targets_obj, "targets");
        const auto capacities = DoubleReadView::from(capacities_obj, "capacities");
        return call_flow([&] {
            if (targets.size != capacities.size)
                throw std::invalid_argument("inlet target and capacity counts differ");
            std::vector<double> result;
            result.reserve(targets.size);
            for (std::size_t i = 0; i < targets.size; ++i)
                result.push_back(prep::inlet_speed(targets.data[i], capacities.data[i]));
            return result;
        });
    }, "targets"_a, "capacities"_a);

    module.def("quick_design_sections", [](nb::handle epsilon_obj, nb::handle width_obj,
                                           nb::handle length_obj, nb::handle height_obj,
                                           nb::handle cross_obj) {
        const double epsilon = strict_number<double>(epsilon_obj);
        const double width = strict_number<double>(width_obj);
        const double length = strict_number<double>(length_obj);
        const double height = strict_number<double>(height_obj);
        const bool cross = strict_bool(cross_obj);
        return call_flow([&] {
            return prep::quick_design_sections(epsilon, width, length, height, cross);
        });
    }, "epsilon"_a, "width"_a, "length"_a, "height"_a, "cross"_a);

    module.def("quick_design_flow", [](nb::handle mass_flow_obj, nb::handle area_obj,
                                       nb::handle density_obj, nb::handle air_obj) {
        const double mass_flow = strict_number<double>(mass_flow_obj);
        const double area = strict_number<double>(area_obj);
        const double density = strict_number<double>(density_obj);
        const bool air = strict_bool(air_obj);
        return call_flow([&] {
            return prep::quick_design_flow(mass_flow, area, density, air);
        });
    }, "mass_flow"_a, "area"_a, "density"_a, "air"_a);

    module.def("relative_pressure", [](nb::handle pressure_drop_obj, nb::handle inlet_pressure_obj) {
        const double pressure_drop = strict_number<double>(pressure_drop_obj);
        const double inlet_pressure = strict_number<double>(inlet_pressure_obj);
        return call_flow([&] {
            return prep::relative_pressure(pressure_drop, inlet_pressure);
        });
    }, "pressure_drop"_a, "inlet_pressure"_a);

    module.def("design_temperature_target", [](nb::handle temperature_obj, nb::handle has_delta_obj,
                                               nb::handle delta_obj, nb::handle duty_obj,
                                               nb::handle mass_flow_obj, nb::handle heat_capacity_obj) {
        const double temperature = strict_number<double>(temperature_obj);
        const bool has_delta = strict_bool(has_delta_obj);
        const double delta = strict_number<double>(delta_obj);
        const double duty = strict_number<double>(duty_obj);
        const double mass_flow = strict_number<double>(mass_flow_obj);
        const double heat_capacity = strict_number<double>(heat_capacity_obj);
        return call_flow([&] {
            return prep::design_temperature_target(temperature, has_delta, delta, duty, mass_flow, heat_capacity);
        });
    }, "temperature"_a, "has_delta"_a, "delta"_a, "duty"_a, "mass_flow"_a, "heat_capacity"_a);

    module.def("design_cooling_proxy", [](nb::handle hot_obj, nb::handle cold_obj,
                                          nb::handle target_obj, nb::handle mass_flow_obj) {
        const double hot = strict_number<double>(hot_obj);
        const double cold = strict_number<double>(cold_obj);
        const double target = strict_number<double>(target_obj);
        const double mass_flow = strict_number<double>(mass_flow_obj);
        return call_flow([&] {
            return std::make_tuple(
                prep::design_cooling_proxy(hot, cold, target, mass_flow),
                prep::cooling_proxy_needs_target(hot, cold));
        });
    }, "hot"_a, "cold"_a, "target"_a, "mass_flow"_a);

    module.def("design_volume", [](nb::handle width_obj, nb::handle height_obj, nb::handle length_obj) {
        const double width = strict_number<double>(width_obj);
        const double height = strict_number<double>(height_obj);
        const double length = strict_number<double>(length_obj);
        return call_flow([&] {
            return prep::design_volume(width, height, length);
        });
    }, "width"_a, "height"_a, "length"_a);

    module.def("closure_geometry_ratio", [](nb::handle diameter_obj, nb::handle cell_obj, nb::handle out_obj) {
        const auto d = DoubleReadView::from(diameter_obj, "diameter");
        const auto l = DoubleReadView::from(cell_obj, "cell");
        const auto out = DoubleWriteView::from(out_obj, "out");
        return call_flow<3>([&] {
            if (d.size != l.size)
                throw std::invalid_argument("closure ratio input extents differ");
            if (out.size != d.size)
                throw std::invalid_argument("closure ratio output extent is incorrect");
            reject_output_overlap(out, d, l);
            const auto result = prep::closure_geometry_ratio(d.view(), l.view());
            copy_out(result, out, "closure ratio output extent is incorrect");
        });
    }, "diameter"_a, "cell"_a, "out"_a);

    module.def("collect_range", [](nb::handle values_obj, nb::handle lower_obj, nb::handle upper_obj) {
        const auto values = DoubleReadView::from(values_obj, "values");
        const double lower = strict_number<double>(lower_obj);
        const double upper = strict_number<double>(upper_obj);
        std::optional<prep::PreparationRangeSample> sample;
        int status = 0;
        std::string message;
        {
            nb::gil_scoped_release release;
            try {
                sample.emplace(prep::collect_range(values.view(), lower, upper));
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
        return nb::make_tuple(0, message, pack_range_sample(*sample));
    }, "values"_a, "lower"_a, "upper"_a);
}

}  // namespace tpmshx::bindings
