#include "quick_design_prepare.hpp"

#include "tpmshx/geometry.hpp"
#include "tpmshx/grid.hpp"
#include "tpmshx/model_coefficients.hpp"
#include "tpmshx/preparation_types.hpp"
#include "tpmshx/preparation_df.hpp"
#include "tpmshx/preparation_df_data.hpp"
#include "tpmshx/preparation_flow.hpp"
#include "preparation_properties.hpp"
#include "scalar_cache.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <limits>
#include <locale>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tpmshx::preparation {
namespace {
namespace p = tpmshx::preparation;
namespace g = tpmshx::grid;
namespace geo = tpmshx::geometry;
namespace data = tpmshx::model_coefficients;

std::size_t checked_product(std::size_t a, std::size_t b) {
    if (a && b > std::numeric_limits<std::size_t>::max() / a)
        throw std::invalid_argument("array extent overflows size_t");
    return a * b;
}

std::uint32_t parse_topology(const std::string& x) {
    if (x == "Diamond") return 0;
    if (x == "Gyroid") return 1;
    throw std::invalid_argument("TPMS geometry supports Diamond and Gyroid only");
}

std::uint32_t parse_fluid(std::string x) {
    const auto first = x.find_first_not_of(" \t\r\n\f\v");
    const auto last = x.find_last_not_of(" \t\r\n\f\v");
    x = first == std::string::npos ? std::string{} : x.substr(first, last - first + 1);
    std::transform(x.begin(), x.end(), x.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (x == "air") return 0;
    if (x == "water") return 1;
    if (x == "sco2") return 2;
    if (x == "co2") return 3;
    throw std::invalid_argument("unknown quick-design fluid; known: air, co2, sco2, water");
}

QuickDesignControls make_controls(bool cross) {
    if (cross) {
        return {
            data::quick_design_cross_dir_b,
            data::quick_design_cross_ny,
            data::quick_design_cross_nz,
            data::quick_design_cross_maxit,
            data::quick_design_cross_alpha,
            data::quick_design_cross_qtol.value_or(0.),
            data::quick_design_cross_chunk.value_or(0),
            data::quick_design_cross_qtol.has_value(),
            data::quick_design_cross_chunk.has_value(),
        };
    }
    return {
        data::quick_design_counter_dir_b,
        data::quick_design_counter_ny,
        data::quick_design_counter_nz,
        data::quick_design_counter_maxit,
        data::quick_design_counter_alpha,
        data::quick_design_counter_qtol.value_or(0.),
        data::quick_design_counter_chunk.value_or(0),
        data::quick_design_counter_qtol.has_value(),
        data::quick_design_counter_chunk.has_value(),
    };
}

std::string format_general(double value) {
    std::ostringstream stream;
    stream.imbue(std::locale::classic());
    stream << value;
    return stream.str();
}

// Combine the ordered events of one stage into one word. Keep the first operation code.
void combine_events(std::uint32_t& target, const std::array<std::uint32_t, p::property_event_count>& events) {
    for (const auto event : events) {
        if (!event) continue;
        if (!(target & 0xff00u)) target |= event & 0xff00u;
        target |= event & 0xfu;
    }
}

struct Engine {
    QuickDesignInput input;
    QuickDesignPrepared result{};
    // Order for each side: rho, mu, k, cp, Pr.
    std::array<std::array<double, 5>, 2> properties{};
    std::array<double, 4> sections{};
    std::array<std::uint32_t, 2> fluids{};
    std::uint32_t tp = 0;

    explicit Engine(const QuickDesignInput& source) : input(source) {
        if (!input.have_height) input.values[quick_value_height] = input.values[quick_value_span];
    }

    void validate_full() {
        if (input.warm_start) {
            for (std::size_t side = 0; side < 3; ++side) {
                const auto source = input.initial[side];
                if (source.size && !source.data)
                    throw std::invalid_argument("nonempty buffer requires a non-null pointer");
                for (std::size_t n = 0; n < source.size; ++n) {
                    if (!std::isfinite(source.data[n]))
                        throw std::invalid_argument("design external warm start contains a non-finite temperature");
                }
            }
        }
        const auto& arrangement = input.arrangement;
        const auto& mode = input.property_mode;
        if ((arrangement != "cross" && arrangement != "counter") || (mode != "const" && mode != "mean"))
            throw std::invalid_argument("unsupported quick-design arrangement or property model");
        constexpr const char* names[]{"l", "t", "s", "Lx", "height", "k_s", "tol", "mdot_h", "mdot_c",
                                      "T_in_h", "T_in_c", "P_in_h", "P_in_c"};
        for (std::size_t n = 0; n < quick_value_count; ++n) {
            if (!(std::isfinite(input.values[n]) && input.values[n] > 0.))
                throw std::invalid_argument(std::string("quick-design ") + names[n] + " must be finite and positive");
        }
        result.controls = make_controls(arrangement == "cross");
        result.shape[0] = data::quick_design_nx;
        result.shape[1] = result.controls.ny;
        result.shape[2] = result.controls.nz;
        if (input.warm_start) {
            for (std::size_t n = 0; n < 3; ++n) {
                if (input.initial_shape[n] != result.shape[n] || input.initial[n].size != cells())
                    throw std::invalid_argument("quick-design warm start must match the prepared grid");
                result.initial[n].assign(input.initial[n].data, input.initial[n].data + input.initial[n].size);
            }
        }
    }

    std::size_t cells() const {
        return checked_product(checked_product(result.shape[0], result.shape[1]), result.shape[2]);
    }

    void prepare_geometry(bool full) {
        tp = parse_topology(input.topology);
        result.geometry = p::cached_geometry(static_cast<tpmshx::Topology>(tp),
            input.values[quick_value_cell], input.values[quick_value_wall], data::quick_design_geometry_resolution);
        material(false, full);
    }

    // The final solid field uses chi=1. The nominal call checks the selected chi.
    double material(bool final_field, bool full = true) {
        const double k_s = full ? input.values[quick_value_conductivity] : data::quick_design_k_s;
        const auto chi = final_field ? std::optional<double>{1.} : input.chi;
        const auto model = geo::calibration(static_cast<tpmshx::Topology>(tp));
        return geo::solid_conductivity(model.solid_tortuosity, result.geometry.epsilon, k_s, chi);
    }

    void grid() {
        constexpr std::size_t slots[]{quick_value_length, quick_value_span, quick_value_height};
        for (std::size_t axis = 0; axis < 3; ++axis) {
            result.widths[axis] = g::uniform(result.shape[axis], input.values[slots[axis]]);
            result.edges[axis] = g::cumulative_widths({result.widths[axis].data(), result.widths[axis].size()});
        }
    }

    [[noreturn]] void state_failure(const p::PropertyError& problem, std::uint32_t side) {
        std::string message = problem.what();
        if (problem.status == TPMSHX_PREPARATION_WATER_STATE) {
            const auto t = input.values[quick_value_temperature_a + side];
            const auto pressure = input.values[quick_value_pressure_a + side];
            message = "quick-design properties: water index=(), T=" + format_general(t)
                + " K, P_abs=" + format_general(pressure) + " Pa: " + message;
        }
        throw QuickDesignStateError(problem.status, message);
    }

    template<class Function> auto property_call(Function function, std::uint32_t side) {
        try {
            return function();
        } catch (const p::PropertyError& problem) {
            state_failure(problem, side);
        }
    }

    double eos_value(std::uint32_t side, std::uint32_t at, double t, double pressure) {
        constexpr const char* keys[]{"D", "V", "L", "C"};
        return property_call([&] {
            if (fluids[side] == 3) return p::cached_co2(t, pressure).at(at);
            return p::cached_sco2(keys[at], t, pressure);
        }, side);
    }

    void validate_air_pressures() {
        for (std::uint32_t side = 0; side < 2; ++side) {
            const auto fluid = parse_fluid(input.fluids[side]);
            const double pressure = input.values[quick_value_pressure_a + side];
            if (fluid == 0 && pressure >= data::air_max_pressure_pa)
                throw std::invalid_argument(std::string("Air ") + (side ? "cold" : "hot")
                    + " inlet pressure must be < " + data::air_max_pressure_limit);
        }
    }

    void prepare_properties(std::uint32_t side) {
        fluids[side] = parse_fluid(input.fluids[side]);
        const double t = input.values[quick_value_temperature_a + side];
        const double pressure = input.values[quick_value_pressure_a + side];
        if (fluids[side] == 1) property_call([&] { p::validate_water_pt({&t, 1}, {&pressure, 1}); return 0; }, side);
        if (fluids[side] == 3) property_call([&] { p::validate_co2_pt({&t, 1}, {&pressure, 1}); return 0; }, side);
        constexpr std::uint32_t air_getters[]{2, 0, 1, 3};
        for (std::uint32_t at = 0; at < 4; ++at) {
            if (fluids[side] < 2) {
                const auto getter = static_cast<p::Empirical>(fluids[side] ? 4 + at : air_getters[at]);
                if (const auto range = p::empirical_range(getter); range.label) {
                    result.pressure.ranges.push_back({range.label, side, {range.bounds[0], range.bounds[1]}, t});
                }
                const auto output = property_call([&] { return p::empirical(getter, {{&t, 1}}, {{&pressure, 1}}); }, side);
                combine_events(result.pressure.floating_events[side * 2], output.events);
                properties[side][at] = output.values.at(0);
            } else {
                properties[side][at] = eos_value(side, at, t, pressure);
            }
        }
        const auto& q = properties[side];
        const auto pr = property_call([&] { return p::prandtl({{&q[1], 1}}, {{&q[3], 1}}, {{&q[2], 1}}); }, side);
        combine_events(result.pressure.floating_events[side * 2 + 1], pr.events);
        properties[side][4] = pr.values.at(0);
    }

    void pressure_fractions() {
        prepare_properties(0);
        prepare_properties(1);
        if (input.df_mode > 1)
            throw std::invalid_argument("quick-design df_mode must be 0 (cfd_smooth) or 1 (experimental)");
        const double cell = input.values[quick_value_cell];
        const double wall = input.values[quick_value_wall];
        std::array<double, 2> scales{{1., 1.}};
        for (std::uint32_t side = 0; side < 2; ++side) {
            result.pressure.drag[side] = {1., df_data::cfd_campaign, df_data::cfd_scope, false};
        }
        const bool cross = input.arrangement == "cross";
        sections = p::quick_design_sections(result.geometry.epsilon_a, input.values[quick_value_span],
            input.values[quick_value_length], input.values[quick_value_height], cross);
        std::array<std::array<double, 2>, 2> side_flows{};
        for (std::uint32_t side = 0; side < 2; ++side) {
            const bool air = fluids[side] == 0;
            const auto& q = properties[side];
            side_flows[side] = p::quick_design_flow(input.values[quick_value_mass_a + side], sections[side * 2],
                                                    air ? 0. : q[0], air);
        }
        if (input.df_mode == 1) {
            std::array<p::QuickDragSelection, 2> sel{
                p::df_quick_side_selection(tp, fluids[0], cell, wall),
                p::df_quick_side_selection(tp, fluids[1], cell, wall),
            };
            if (sel[0].supported && sel[1].supported) {
                for (std::uint32_t side = 0; side < 2; ++side) {
                    const bool air = fluids[side] == 0;
                    const double u_in = air ? (side_flows[side][0] / properties[side][0]) : side_flows[side][1];
                    try {
                        const auto checked = p::df_experiment_side(tp, fluids[side], cell, wall, u_in, false);
                        scales[side] = checked.second.cF;
                    } catch (const p::DfExperimentError& problem) {
                        const std::string side_label = side == 0 ? "A" : "B";
                        const std::string full_msg =
                            "experimental calibration unavailable for active side " + side_label + ": " + problem.what();
                        if (problem.velocity_window) {
                            const auto& win = df_data::application_u[fluids[side]][tp];
                            throw QuickDesignDragVelocityError(
                                full_msg, side_label, input.fluids[side], u_in, win[0], win[1]);
                        }
                        throw std::invalid_argument(full_msg);
                    }
                    result.pressure.drag[side] = {
                        scales[side], sel[side].campaign, sel[side].scope, sel[side].geometry_transfer
                    };
                }
            } else {
                result.pressure.stayed_smooth = true;
                std::string reason;
                for (std::uint32_t side = 0; side < 2; ++side) {
                    if (!sel[side].supported) {
                        if (!reason.empty()) reason += "; ";
                        reason += std::string(side ? "cold" : "hot") + ": " + sel[side].reason;
                    }
                }
                result.pressure.drag_reason = std::move(reason);
            }
        }
        for (std::uint32_t side = 0; side < 2; ++side) {
            const bool air = fluids[side] == 0;
            const auto& q = properties[side];
            const auto& flow = side_flows[side];
            const double length = sections[side * 2 + 1];
            result.pressure.inlet_pressure[side] = property_call([&] {
                return air
                    ? p::df_compressible(tp, cell, wall, flow[0], input.values[quick_value_temperature_a + side],
                                         input.values[quick_value_pressure_a + side], q[1], length,
                                         input.strict, scales[side])
                    : p::df_incompressible(tp, cell, wall, flow[1], q[0], q[1], length, scales[side]);
            }, side);
        }
        for (std::uint32_t side = 0; side < 2; ++side) {
            result.pressure.fractions[side] = p::relative_pressure(
                result.pressure.inlet_pressure[side].dP_Pa, input.values[quick_value_pressure_a + side]);
        }
    }

    void run(bool full) {
        if (full) validate_full();
        validate_air_pressures();
        prepare_geometry(full);
        if (full) grid();
        pressure_fractions();
        if (!full) return;
        const auto count = cells();
        result.epsilon.assign(count, result.geometry.epsilon);
        result.epsilon_a.assign(count, result.geometry.epsilon_a);
        result.solid_conductivity.assign(count, material(true));
        result.cell_length_m = input.values[quick_value_cell] / 1000.;
        result.wall_thickness_m = input.values[quick_value_wall] / 1000.;
    }
};

}  // namespace

QuickDesignPrepared prepare_quick_design(const QuickDesignInput& input) {
    Engine engine(input);
    engine.run(true);
    return std::move(engine.result);
}

QuickDesignPressure quick_pressure_fractions(const QuickDesignInput& input) {
    Engine engine(input);
    engine.run(false);
    return std::move(engine.result.pressure);
}

}  // namespace tpmshx::preparation
