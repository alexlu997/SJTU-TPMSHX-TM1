#include "preparation_common.hpp"
#include "tpmshx/preparation_df.hpp"
#include "../preprocess/preparation_df_fields.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <optional>
#include <tuple>
#include <vector>

namespace tpmshx::bindings {
namespace {
using namespace nb::literals;

std::size_t checked_product(std::size_t first, std::size_t second) {
    if (second && first > std::numeric_limits<std::size_t>::max() / second)
        throw std::invalid_argument("preparation DF buffer extent overflows size_t");
    return first * second;
}

template<class Work>
nb::tuple call_df(Work&& work) {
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

template<class Work>
nb::tuple call_df_fp(Work&& work) {
    using Value = std::invoke_result_t<Work&>;
    std::optional<Value> value;
    int status = 0;
    std::string message;
    tpmshx_preparation_fp_failure_v1 fp{};
    {
        nb::gil_scoped_release release;
        try {
            value.emplace(work());
        } catch (const prep::PropertyError& error) {
            status = error.status;
            message = error.what();
            fp = error.failure.fp;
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
    if (status) {
        try {
            return nb::make_tuple(status, message, pack_fp_failure(fp), nb::none());
        } catch (const std::exception& error) {
            return nb::make_tuple(3, std::string(error.what()), pack_fp_failure({}), nb::none());
        }
    }
    return nb::make_tuple(0, message, nb::none(), nb::cast(std::move(*value)));
}

nb::tuple pack_selection(const prep::DfSelection& value) {
    return nb::make_tuple(
        value.branch, value.campaign, value.scope, value.flags,
        value.scale_K, value.scale_F,
        nb::make_tuple(value.application_u[0], value.application_u[1]),
        nb::make_tuple(value.calibration_u[0], value.calibration_u[1]),
        nb::make_tuple(value.runtime_u[0], value.runtime_u[1]));
}

prep::DfSelection unpack_selection(nb::handle obj) {
    auto row = nb::cast<nb::tuple>(obj, false);
    if (row.size() != 9) throw nb::value_error("correction selection requires 9 fields");
    prep::DfSelection value{};
    value.branch = strict_number<std::uint32_t>(row[0]);
    value.campaign = strict_number<std::uint32_t>(row[1]);
    value.scope = strict_number<std::uint32_t>(row[2]);
    value.flags = strict_number<std::uint32_t>(row[3]);
    value.scale_K = strict_number<double>(row[4]);
    value.scale_F = strict_number<double>(row[5]);
    const auto pair = [](nb::handle item, double (&dst)[2]) {
        auto values = nb::cast<nb::tuple>(item, false);
        if (values.size() != 2) throw nb::value_error("selection velocity pair requires 2 values");
        dst[0] = strict_number<double>(values[0]);
        dst[1] = strict_number<double>(values[1]);
    };
    pair(row[6], value.application_u);
    pair(row[7], value.calibration_u);
    pair(row[8], value.runtime_u);
    return value;
}

auto pack_pressure(const prep::DfPressure& result) {
    std::array<std::uint32_t, prep::property_event_count> events{};
    std::copy(std::begin(result.floating_events), std::end(result.floating_events), events.begin());
    return std::make_tuple(result.dP_Pa, result.outlet_squared_Pa,
                           result.no_positive_outlet != 0, trim_events(events));
}

template<class Pair>
void publish_pairs(const std::vector<Pair>& values, const DoubleWriteView& k, const DoubleWriteView& f) {
    for (std::size_t i = 0; i < values.size(); ++i) {
        k.data[i] = values[i].K;
        f.data[i] = values[i].cF;
    }
}
}  // namespace

void bind_preparation_df(nb::module_& module) {
    module.def("df_fixed", [](nb::handle topology_obj, nb::handle length_obj, nb::handle wall_obj,
                              nb::handle out_k_obj, nb::handle out_f_obj) {
        const auto topology = strict_number<std::uint32_t>(topology_obj);
        const auto length = DoubleReadView::from(length_obj, "length");
        const auto wall = DoubleReadView::from(wall_obj, "wall");
        const auto out_k = DoubleWriteView::from(out_k_obj, "out_k");
        const auto out_f = DoubleWriteView::from(out_f_obj, "out_f");
        return call_df([&] {
            if (length.size != wall.size) throw std::invalid_argument("fixed DF input extents differ");
            if (out_k.size != length.size || out_f.size != length.size)
                throw std::invalid_argument("fixed DF output extents are incorrect");
            reject_output_overlap(out_k, out_f, length, wall);
            reject_output_overlap(out_f, length, wall);
            const auto result = prep::fixed_df_batch(topology, length.view(), wall.view());
            publish_pairs(result, out_k, out_f);
        });
    }, "topology"_a, "length"_a, "wall"_a, "out_k"_a, "out_f"_a);

    module.def("df_incompressible", [](nb::handle topology_obj, nb::handle length_obj, nb::handle wall_obj,
                                       nb::handle speed_obj, nb::handle density_obj, nb::handle viscosity_obj,
                                       nb::handle channel_obj) {
        const auto topology = strict_number<std::uint32_t>(topology_obj);
        const double length = strict_number<double>(length_obj);
        const double wall = strict_number<double>(wall_obj);
        const double speed = strict_number<double>(speed_obj);
        const double density = strict_number<double>(density_obj);
        const double viscosity = strict_number<double>(viscosity_obj);
        const double channel = strict_number<double>(channel_obj);
        return call_df_fp([&] {
            return pack_pressure(prep::df_incompressible(topology, length, wall, speed, density, viscosity, channel));
        });
    }, "topology"_a, "length"_a, "wall"_a, "speed"_a, "density"_a, "viscosity"_a, "channel"_a);

    module.def("df_compressible", [](nb::handle topology_obj, nb::handle length_obj, nb::handle wall_obj,
                                     nb::handle flux_obj, nb::handle temperature_obj, nb::handle pressure_obj,
                                     nb::handle viscosity_obj, nb::handle channel_obj, nb::handle strict_obj) {
        const auto topology = strict_number<std::uint32_t>(topology_obj);
        const double length = strict_number<double>(length_obj);
        const double wall = strict_number<double>(wall_obj);
        const double flux = strict_number<double>(flux_obj);
        const double temperature = strict_number<double>(temperature_obj);
        const double pressure = strict_number<double>(pressure_obj);
        const double viscosity = strict_number<double>(viscosity_obj);
        const double channel = strict_number<double>(channel_obj);
        const bool strict = strict_bool(strict_obj);
        return call_df_fp([&] {
            return pack_pressure(prep::df_compressible(topology, length, wall, flux, temperature,
                                                       pressure, viscosity, channel, strict));
        });
    }, "topology"_a, "length"_a, "wall"_a, "flux"_a, "temperature"_a, "pressure"_a,
       "viscosity"_a, "channel"_a, "strict"_a);

    module.def("df_compressible_slice_step", [](nb::handle inv_k_obj, nb::handle eff_cf_obj,
                                                nb::handle flux_obj, nb::handle temperature_obj,
                                                nb::handle pressure_obj, nb::handle viscosity_obj,
                                                nb::handle slice_obj, nb::handle strict_obj) {
        const double inv_k = strict_number<double>(inv_k_obj);
        const double eff_cf = strict_number<double>(eff_cf_obj);
        const double flux = strict_number<double>(flux_obj);
        const double temperature = strict_number<double>(temperature_obj);
        const double pressure = strict_number<double>(pressure_obj);
        const double viscosity = strict_number<double>(viscosity_obj);
        const double slice_length = strict_number<double>(slice_obj);
        const bool strict = strict_bool(strict_obj);
        return call_df_fp([&] {
            return pack_pressure(prep::df_compressible_slice_step(
                inv_k, eff_cf, flux, temperature, pressure, viscosity, slice_length, strict));
        });
    }, "inv_k"_a, "eff_cf"_a, "flux"_a, "temperature"_a, "pressure"_a,
       "viscosity"_a, "slice_length"_a, "strict"_a);

    module.def("df_gyroid_air_hx_sf", [](nb::handle length_obj, nb::handle wall_obj, nb::handle out_obj) {
        const auto length = DoubleReadView::from(length_obj, "length");
        const auto wall = DoubleReadView::from(wall_obj, "wall");
        const auto out = DoubleWriteView::from(out_obj, "out");
        return call_df([&] {
            if (length.size != wall.size || out.size != length.size)
                throw std::invalid_argument("Gyroid air HX scale buffer extents differ");
            reject_output_overlap(out, length, wall);
            const auto result = prep::gyroid_air_hx_sf_batch(length.view(), wall.view());
            copy_out(result, out, "Gyroid air HX scale output extent is incorrect");
        });
    }, "length"_a, "wall"_a, "out"_a);

    module.def("df_pressure_gradient", [](nb::handle density_obj, nb::handle viscosity_obj, nb::handle speed_obj,
                                          nb::handle permeability_obj, nb::handle inertial_obj, nb::handle out_obj) {
        const auto density = DoubleReadView::from(density_obj, "density");
        const auto viscosity = DoubleReadView::from(viscosity_obj, "viscosity");
        const auto speed = DoubleReadView::from(speed_obj, "speed");
        const auto permeability = DoubleReadView::from(permeability_obj, "permeability");
        const auto inertial = DoubleReadView::from(inertial_obj, "inertial");
        const auto out = DoubleWriteView::from(out_obj, "out");
        return call_df_fp([&] {
            if (out.size != density.size)
                throw std::invalid_argument("pressure-gradient output extent is incorrect");
            reject_output_overlap(out, density, viscosity, speed, permeability, inertial);
            const auto result = prep::df_pressure_gradient(density.prop_input(), viscosity.prop_input(),
                                                           speed.prop_input(), permeability.prop_input(),
                                                           inertial.prop_input());
            if (result.values.size() != out.size)
                throw std::runtime_error("pressure-gradient result extent is incorrect");
            if (!result.values.empty()) std::copy(result.values.begin(), result.values.end(), out.data);
            return trim_events(result.events);
        });
    }, "density"_a, "viscosity"_a, "speed"_a, "permeability"_a, "inertial"_a, "out"_a);

    module.def("df_experiment_scope", [](nb::handle topology_obj, nb::handle fluid_a_obj, nb::handle fluid_b_obj,
                                         nb::handle geometry_mode_obj, nb::handle symmetric_obj,
                                         nb::handle cell_obj, nb::handle wall_obj, nb::handle length_obj,
                                         nb::handle height_obj, nb::handle depth_obj, nb::handle dimension_obj) {
        const auto topology = strict_number<std::uint32_t>(topology_obj);
        const auto fluid_a = strict_number<std::uint32_t>(fluid_a_obj);
        const auto fluid_b = strict_number<std::uint32_t>(fluid_b_obj);
        const auto geometry_mode = strict_number<std::uint32_t>(geometry_mode_obj);
        const bool symmetric = strict_bool(symmetric_obj);
        const double cell = strict_number<double>(cell_obj);
        const double wall = strict_number<double>(wall_obj);
        const double length = strict_number<double>(length_obj);
        const double height = strict_number<double>(height_obj);
        const double depth = strict_number<double>(depth_obj);
        const auto dimension = strict_number<std::size_t>(dimension_obj);
        if (dimension > 3) throw nb::value_error("experiment scope dimension must be 0..3");
        nb::gil_scoped_release release;
        const double domain[]{length, height, depth};
        return prep::df_experiment_scope(topology, fluid_a, fluid_b, geometry_mode, symmetric,
                                         cell, wall, {domain, dimension});
    }, "topology"_a, "fluid_a"_a, "fluid_b"_a, "geometry_mode"_a, "symmetric"_a,
       "cell"_a, "wall"_a, "length"_a, "height"_a, "depth"_a, "dimension"_a);

    module.def("df_correction_select", [](nb::handle topology_obj, nb::handle fluid_obj, nb::handle transfer_obj,
                                          nb::handle length_obj, nb::handle wall_obj, nb::handle velocity_obj,
                                          nb::handle has_velocity_obj, nb::handle hx_design_obj) {
        const auto topology = strict_number<std::uint32_t>(topology_obj);
        const auto fluid = strict_number<std::uint32_t>(fluid_obj);
        const bool transfer = strict_bool(transfer_obj);
        const auto length = DoubleReadView::from(length_obj, "length");
        const auto wall = DoubleReadView::from(wall_obj, "wall");
        const bool has_velocity = strict_bool(has_velocity_obj);
        const bool hx_design = strict_bool(hx_design_obj);
        const auto velocity = DoubleReadView::optional(velocity_obj, "velocity");
        std::optional<prep::DfSelection> selected;
        int status = 0;
        std::string message;
        {
            nb::gil_scoped_release release;
            try {
                if (!has_velocity && velocity.size)
                    throw std::invalid_argument("missing velocity has a nonempty buffer");
                selected.emplace(prep::df_select(topology, fluid, transfer, length.view(), wall.view(),
                                                 velocity.view(), has_velocity, hx_design));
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
        return nb::make_tuple(0, message, pack_selection(*selected));
    }, "topology"_a, "fluid"_a, "transfer"_a, "length"_a, "wall"_a, "velocity"_a.none(), "has_velocity"_a,
       "hx_design"_a = false);

    module.def("df_correction_scales", [](nb::handle topology_obj, nb::handle selection_obj,
                                          nb::handle length_obj, nb::handle wall_obj,
                                          nb::handle out_k_obj, nb::handle out_f_obj) {
        const auto topology = strict_number<std::uint32_t>(topology_obj);
        const auto selection = unpack_selection(selection_obj);
        const auto length = DoubleReadView::from(length_obj, "length");
        const auto wall = DoubleReadView::from(wall_obj, "wall");
        const auto out_k = DoubleWriteView::from(out_k_obj, "out_k");
        const auto out_f = DoubleWriteView::from(out_f_obj, "out_f");
        return call_df([&] {
            if (length.size != wall.size) throw std::invalid_argument("correction scale input extents differ");
            if (out_k.size != length.size || out_f.size != length.size)
                throw std::invalid_argument("correction scale output extents are incorrect");
            reject_output_overlap(out_k, out_f, length, wall);
            reject_output_overlap(out_f, length, wall);
            if (selection.branch > 1 || selection.scope > 1 || selection.campaign > 3
                || (selection.flags & ~TPMSHX_DF_FLAG_MASK) != 0)
                throw std::invalid_argument("correction selection is invalid");
            const auto result = prep::df_scales(topology, selection, length.view(), wall.view());
            publish_pairs(result, out_k, out_f);
        });
    }, "topology"_a, "selection"_a, "length"_a, "wall"_a, "out_k"_a, "out_f"_a);

    module.def("df_apply_scale", [](nb::handle base_obj, nb::handle scale_obj,
                                    nb::handle prepared_obj, nb::handle out_obj) {
        const auto base = DoubleReadView::from(base_obj, "base");
        const auto scale = DoubleReadView::from(scale_obj, "scale");
        const bool prepared = strict_bool(prepared_obj);
        const auto out = DoubleWriteView::from(out_obj, "out");
        return call_df([&] {
            if (base.size != scale.size || out.size != base.size)
                throw std::invalid_argument("DF scale buffer extents differ");
            reject_output_overlap(out, base, scale);
            const auto result = prep::df_apply_scale(base.view(), scale.view(), prepared);
            copy_out(result, out, "DF scale output extent is incorrect");
        });
    }, "base"_a, "scale"_a, "prepared"_a, "out"_a);

    module.def("df_summarize", [](nb::handle values_obj, nb::handle scalar_obj) {
        const auto values = DoubleReadView::from(values_obj, "values");
        const bool scalar = strict_bool(scalar_obj);
        return call_df([&] {
            if (scalar && values.size != 1)
                throw std::invalid_argument("scalar summary needs exactly one value");
            const auto result = prep::df_summary(values.view(), scalar);
            return std::make_tuple(result.minimum, result.maximum, result.scalar != 0);
        });
    }, "values"_a, "scalar"_a);

    module.def("df_co2_factors", []() {
        return call_df([] {
            const auto result = prep::df_co2_factors();
            return std::make_tuple(result.K, result.cF);
        });
    });

    module.def("df_quick_side_selection", [](nb::handle topology_obj, nb::handle fluid_obj,
                                             nb::handle cell_obj, nb::handle wall_obj) {
        const auto topology = strict_number<std::uint32_t>(topology_obj);
        const auto fluid = strict_number<std::uint32_t>(fluid_obj);
        const double cell = strict_number<double>(cell_obj);
        const double wall = strict_number<double>(wall_obj);
        return call_df([&] {
            const auto s = prep::df_quick_side_selection(topology, fluid, cell, wall);
            return std::make_tuple(s.supported, s.geometry_transfer, s.scale_F, s.campaign, s.scope, s.reason);
        });
    }, "topology"_a, "fluid"_a, "cell"_a, "wall"_a);

    module.def("df_project_rows", [](nb::handle nx_obj, nb::handle ny_obj,
                                     nb::handle length_obj, nb::handle wall_obj,
                                     nb::handle l_col_obj, nb::handle t_col_obj,
                                     nb::handle direction_obj, nb::handle target_count_obj,
                                     nb::handle dx_obj, nb::handle dy_obj, nb::handle widths_obj,
                                     nb::handle out_l_obj, nb::handle out_t_obj, nb::handle out_idx_obj) {
        const auto nx = strict_number<std::size_t>(nx_obj);
        const auto ny = strict_number<std::size_t>(ny_obj);
        const auto length = DoubleReadView::from(length_obj, "length");
        const auto wall = DoubleReadView::from(wall_obj, "wall");
        const bool l_col = strict_bool(l_col_obj);
        const bool t_col = strict_bool(t_col_obj);
        const auto direction = strict_number<std::uint32_t>(direction_obj);
        const auto target_count = strict_number<std::size_t>(target_count_obj);
        const auto dx = DoubleReadView::from(dx_obj, "dx");
        const auto dy = DoubleReadView::from(dy_obj, "dy");
        const auto widths = DoubleReadView::from(widths_obj, "widths");
        const auto out_l = DoubleWriteView::from(out_l_obj, "out_l");
        const auto out_t = DoubleWriteView::from(out_t_obj, "out_t");
        const auto out_idx = Int64WriteView::from(out_idx_obj, "out_idx");
        return call_df([&] {
            if (length.size != wall.size || length.size != checked_product(nx, ny)
                || ((dx.size || dy.size) && (dx.size != nx || dy.size != ny))
                || (widths.size && widths.size != target_count))
                throw std::invalid_argument("projection buffer extents differ from the physical axes");
            if (out_l.size != target_count || out_t.size != target_count || out_idx.size != target_count)
                throw std::invalid_argument("projection output extents are incorrect");
            reject_output_overlap(out_l, out_t, out_idx, length, wall, dx, dy, widths);
            reject_output_overlap(out_t, out_idx, length, wall, dx, dy, widths);
            reject_output_overlap(out_idx, length, wall, dx, dy, widths);
            const auto result = prep::df_project_rows(nx, ny, length.view(), wall.view(), l_col, t_col,
                                                      direction, target_count, dx.view(), dy.view(), widths.view());
            for (std::size_t i = 0; i < target_count; ++i) {
                out_l.data[i] = result.lengths[i];
                out_t.data[i] = result.walls[i];
                out_idx.data[i] = result.source_index[i];
            }
        });
    }, "nx"_a, "ny"_a, "length"_a, "wall"_a, "l_column_major"_a, "t_column_major"_a,
       "direction"_a, "target_count"_a, "dx"_a, "dy"_a, "widths"_a, "out_l"_a, "out_t"_a, "out_idx"_a);

    module.def("df_row_means", [](nb::handle rows_obj, nb::handle cols_obj,
                                  nb::handle permeability_obj, nb::handle inertial_obj,
                                  nb::handle k_col_obj, nb::handle f_col_obj,
                                  nb::handle out_k_obj, nb::handle out_f_obj) {
        const auto rows = strict_number<std::size_t>(rows_obj);
        const auto cols = strict_number<std::size_t>(cols_obj);
        const auto permeability = DoubleReadView::from(permeability_obj, "permeability");
        const auto inertial = DoubleReadView::from(inertial_obj, "inertial");
        const bool k_col = strict_bool(k_col_obj);
        const bool f_col = strict_bool(f_col_obj);
        const auto out_k = DoubleWriteView::from(out_k_obj, "out_k");
        const auto out_f = DoubleWriteView::from(out_f_obj, "out_f");
        return call_df([&] {
            if (permeability.size != inertial.size || permeability.size != checked_product(rows, cols))
                throw std::invalid_argument("DF row-mean buffer extent is incorrect");
            if (out_k.size != cols || out_f.size != cols)
                throw std::invalid_argument("DF row-mean output extents are incorrect");
            reject_output_overlap(out_k, out_f, permeability, inertial);
            reject_output_overlap(out_f, permeability, inertial);
            const auto result = prep::df_row_means(rows, cols, permeability.view(), inertial.view(), k_col, f_col);
            publish_pairs(result, out_k, out_f);
        });
    }, "rows"_a, "columns"_a, "permeability"_a, "inertial"_a, "k_column_major"_a, "f_column_major"_a,
       "out_k"_a, "out_f"_a);
}

}  // namespace tpmshx::bindings
