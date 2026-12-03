#include "preparation_common.hpp"
#include "../preprocess/scalar_cache.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace tpmshx::bindings {
namespace {
using namespace nb::literals;

std::size_t checked_product(std::size_t first, std::size_t second) {
    if (second && first > std::numeric_limits<std::size_t>::max() / second)
        throw std::invalid_argument("property output extent overflows size_t");
    return first * second;
}

template<class Work>
nb::tuple call_property(Work&& work) {
    using Value = std::invoke_result_t<Work&>;
    using Stored = std::conditional_t<std::is_void_v<Value>, bool, Value>;
    std::optional<Stored> value;
    int status = 0;
    std::string message;
    prep::PropertyFailure failure;
    std::size_t cause_offset = std::string::npos;
    {
        nb::gil_scoped_release release;
        try {
            if constexpr (std::is_void_v<Value>) {
                work();
                value.emplace(true);
            } else {
                value.emplace(work());
            }
        } catch (const prep::PropertyError& error) {
            status = error.status;
            message = error.what();
            failure = error.failure;
            cause_offset = error.cause_offset;
        } catch (const tpmshx::geometry::ScalarGeometryError& error) {
            status = 1;
            message = error.what();
            failure.reason = static_cast<std::uint32_t>(error.reason);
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
    if (status) return nb::make_tuple(status, message, pack_property_failure(failure, message, cause_offset), nb::none());
    if constexpr (std::is_void_v<Value>) return nb::make_tuple(0, message, nb::none(), nb::none());
    else return nb::make_tuple(0, message, nb::none(), nb::cast(std::move(*value)));
}

std::vector<std::uint32_t> publish_result(const prep::PropertyResult& value, const DoubleWriteView& target,
                                          std::size_t expected) {
    if (value.values.size() != expected || target.size != expected)
        throw std::runtime_error("native property result extent is incorrect");
    if (!value.values.empty()) std::copy(value.values.begin(), value.values.end(), target.data);
    return trim_events(value.events);
}

void publish_eos(const std::vector<double>& value, const DoubleWriteView& target, std::size_t expected) {
    if (value.size() != expected || target.size != expected)
        throw std::runtime_error("native EOS result extent is incorrect");
    if (!value.empty()) std::copy(value.begin(), value.end(), target.data);
}

std::vector<std::string> string_sequence(nb::handle keys_obj) {
    auto seq = nb::cast<nb::sequence>(keys_obj);
    std::vector<std::string> keys;
    keys.reserve(nb::len(seq));
    for (nb::handle item : seq)
        keys.push_back(nb::cast<std::string>(item, false));
    return keys;
}
}  // namespace

void bind_preparation_properties(nb::module_& module) {
    module.def("property_backend", []() {
        return call_property([] {
            const auto pair = prep::property_backend();
            return std::make_tuple(pair.first, pair.second);
        });
    });

    module.def("read_cache_info", [](nb::handle cache_id_obj) {
        const auto id = strict_number<std::uint32_t>(cache_id_obj);
        return call_property([&] {
            const auto info = prep::scalar_cache_info(id);
            return std::make_tuple(info.hits, info.misses, info.maxsize, info.currsize);
        });
    }, "cache_id"_a);

    module.def("clear_cache", [](nb::handle cache_id_obj) {
        const auto id = strict_number<std::uint32_t>(cache_id_obj);
        return call_property([&] { prep::clear_scalar_cache(id); });
    }, "cache_id"_a);

    module.def("empirical", [](nb::handle getter_obj, nb::handle temperature_obj,
                               nb::handle pressure_obj, nb::handle out_obj) {
        const auto getter = strict_number<std::uint32_t>(getter_obj);
        const auto temperature = DoubleReadView::from(temperature_obj, "temperature");
        const auto pressure = getter == 2 ? DoubleReadView::from(pressure_obj, "pressure") : DoubleReadView{};
        const auto out = DoubleWriteView::from(out_obj, "out");
        return call_property([&] {
            if (getter > 7) throw std::invalid_argument("unknown empirical getter");
            const auto count = getter == 7 ? std::size_t{1} : temperature.size;
            if (out.size != count) throw std::invalid_argument("property output element count is incorrect");
            reject_output_overlap(out, temperature, pressure);
            const auto value = prep::empirical(static_cast<prep::Empirical>(getter),
                                               temperature.prop_input(), pressure.prop_input());
            return publish_result(value, out, count);
        });
    }, "getter"_a, "temperature"_a, "pressure"_a.none(), "out"_a);

    module.def("water_pt", [](nb::handle temperature_obj, nb::handle pressure_obj) {
        const auto temperature = DoubleReadView::from(temperature_obj, "temperature");
        const auto pressure = DoubleReadView::from(pressure_obj, "pressure");
        return call_property([&] { prep::validate_water_pt(temperature.view(), pressure.view()); });
    }, "temperature"_a, "pressure"_a);

    module.def("co2_validate_pt", [](nb::handle temperature_obj, nb::handle pressure_obj) {
        const auto temperature = DoubleReadView::from(temperature_obj, "temperature");
        const auto pressure = DoubleReadView::from(pressure_obj, "pressure");
        return call_property([&] { prep::validate_co2_pt(temperature.view(), pressure.view()); });
    }, "temperature"_a, "pressure"_a);

    module.def("cached_geometry", [](nb::handle topology_obj, nb::handle cell_obj,
                                     nb::handle wall_obj, nb::handle resolution_obj, nb::handle out_obj) {
        const auto topology = strict_number<std::uint32_t>(topology_obj);
        const double cell_mm = strict_number<double>(cell_obj);
        const double wall_mm = strict_number<double>(wall_obj);
        const auto resolution = strict_number<std::size_t>(resolution_obj);
        const auto out = DoubleWriteView::from(out_obj, "out");
        return call_property([&] {
            if (out.size != 5) throw std::invalid_argument("cached geometry output requires 5 elements");
            if (topology > 1) throw std::invalid_argument("TPMS geometry supports Diamond and Gyroid only");
            const auto value = prep::cached_geometry(static_cast<tpmshx::Topology>(topology),
                                                     cell_mm, wall_mm, resolution);
            const double result[]{value.epsilon, value.epsilon_a, value.epsilon_b,
                                  value.area_density, value.hydraulic_diameter};
            std::copy_n(result, 5, out.data);
        });
    }, "topology"_a, "cell_mm"_a, "wall_mm"_a, "resolution"_a, "out"_a);

    module.def("cached_co2", [](nb::handle temperature_obj, nb::handle pressure_obj, nb::handle out_obj) {
        const double temperature = strict_number<double>(temperature_obj);
        const double pressure = strict_number<double>(pressure_obj);
        const auto out = DoubleWriteView::from(out_obj, "out");
        return call_property([&] {
            if (out.size != 5) throw std::invalid_argument("cached CO2 output requires 5 elements");
            const auto result = prep::cached_co2(temperature, pressure);
            std::copy(result.begin(), result.end(), out.data);
        });
    }, "temperature"_a, "pressure"_a, "out"_a);

    module.def("cached_sco2", [](nb::handle key_obj, nb::handle temperature_obj, nb::handle pressure_obj) {
        const auto key = nb::cast<std::string>(key_obj, false);
        const double temperature = strict_number<double>(temperature_obj);
        const double pressure = strict_number<double>(pressure_obj);
        return call_property([&] { return prep::cached_sco2(key, temperature, pressure); });
    }, "key"_a, "temperature"_a, "pressure"_a);

    module.def("co2_pt", [](nb::handle temperature_obj, nb::handle pressure_obj,
                            nb::handle keys_obj, nb::handle out_obj) {
        const auto temperature = DoubleReadView::from(temperature_obj, "temperature");
        const auto pressure = DoubleReadView::from(pressure_obj, "pressure");
        const auto keys = Uint32ReadView::from(keys_obj, "keys");
        const auto out = DoubleWriteView::from(out_obj, "out");
        return call_property([&] {
            const auto expected = checked_product(temperature.size, keys.size);
            if (out.size != expected) throw std::invalid_argument("CO2 output element count is incorrect");
            reject_output_overlap(out, temperature, pressure, keys);
            std::vector<std::uint32_t> requested;
            requested.reserve(keys.size);
            for (std::size_t i = 0; i < keys.size; ++i) {
                if (keys.data[i] > 4) throw std::invalid_argument("unknown CO2 property key");
                requested.push_back(keys.data[i]);
            }
            const auto value = prep::co2_pt(requested, temperature.view(), pressure.view(), false);
            publish_eos(value, out, expected);
        });
    }, "temperature"_a, "pressure"_a, "keys"_a, "out"_a);

    module.def("sco2_validate", [](nb::handle temperature_obj, nb::handle pressure_obj) {
        const auto temperature = DoubleReadView::from(temperature_obj, "temperature");
        const auto pressure = DoubleReadView::from(pressure_obj, "pressure");
        return call_property([&] { prep::validate_sco2(temperature.view(), pressure.view()); });
    }, "temperature"_a, "pressure"_a);

    module.def("sco2_pt", [](nb::handle form_obj, nb::handle keys_obj, nb::handle temperature_obj,
                             nb::handle pressure_obj, nb::handle out_obj) {
        const auto form = strict_number<std::uint32_t>(form_obj);
        const auto keys = string_sequence(keys_obj);
        const auto temperature = DoubleReadView::from(temperature_obj, "temperature");
        const auto pressure = DoubleReadView::from(pressure_obj, "pressure");
        const auto out = DoubleWriteView::from(out_obj, "out");
        return call_property([&] {
            const auto expected = checked_product(temperature.size, keys.size());
            if (out.size != expected) throw std::invalid_argument("sCO2 output element count is incorrect");
            reject_output_overlap(out, temperature, pressure);
            const auto value = prep::sco2_pt(form, keys, temperature.view(), pressure.view());
            publish_eos(value, out, expected);
        });
    }, "form"_a, "keys"_a, "temperature"_a, "pressure"_a, "out"_a);

    module.def("sco2_hp_scalar", [](nb::handle enthalpy_obj, nb::handle pressure_obj) {
        const double enthalpy = strict_number<double>(enthalpy_obj);
        const double pressure = strict_number<double>(pressure_obj);
        return call_property([&] {
            const auto value = prep::sco2_hp({&enthalpy, 1}, {&pressure, 1}, true);
            if (value.size() != 1) throw std::runtime_error("native EOS result extent is incorrect");
            return value[0];
        });
    }, "enthalpy"_a, "pressure"_a);

    module.def("sco2_hp", [](nb::handle enthalpy_obj, nb::handle pressure_obj, nb::handle out_obj) {
        const auto enthalpy = DoubleReadView::from(enthalpy_obj, "enthalpy");
        const auto pressure = DoubleReadView::from(pressure_obj, "pressure");
        const auto out = DoubleWriteView::from(out_obj, "out");
        return call_property([&] {
            if (out.size != enthalpy.size) throw std::invalid_argument("sCO2 HP output element count is incorrect");
            reject_output_overlap(out, enthalpy, pressure);
            const auto value = prep::sco2_hp(enthalpy.view(), pressure.view(), false);
            publish_eos(value, out, enthalpy.size);
        });
    }, "enthalpy"_a, "pressure"_a, "out"_a);

    module.def("reynolds", [](nb::handle rho_obj, nb::handle speed_obj, nb::handle diameter_obj,
                              nb::handle mu_obj, nb::handle out_obj) {
        const auto rho = DoubleReadView::from(rho_obj, "rho");
        const auto speed = DoubleReadView::from(speed_obj, "speed");
        const auto diameter = DoubleReadView::from(diameter_obj, "diameter");
        const auto mu = DoubleReadView::from(mu_obj, "mu");
        const auto out = DoubleWriteView::from(out_obj, "out");
        return call_property([&] {
            if (out.size != rho.size) throw std::invalid_argument("property output element count is incorrect");
            reject_output_overlap(out, rho, speed, diameter, mu);
            const auto value = prep::reynolds(rho.prop_input(), speed.prop_input(),
                                              diameter.prop_input(), mu.prop_input());
            return publish_result(value, out, rho.size);
        });
    }, "rho"_a, "speed"_a, "diameter"_a, "mu"_a, "out"_a);

    module.def("prandtl", [](nb::handle mu_obj, nb::handle cp_obj, nb::handle conductivity_obj, nb::handle out_obj) {
        const auto mu = DoubleReadView::from(mu_obj, "mu");
        const auto cp = DoubleReadView::from(cp_obj, "cp");
        const auto conductivity = DoubleReadView::from(conductivity_obj, "conductivity");
        const auto out = DoubleWriteView::from(out_obj, "out");
        return call_property([&] {
            if (out.size != mu.size) throw std::invalid_argument("property output element count is incorrect");
            reject_output_overlap(out, mu, cp, conductivity);
            const auto value = prep::prandtl(mu.prop_input(), cp.prop_input(), conductivity.prop_input());
            return publish_result(value, out, mu.size);
        });
    }, "mu"_a, "cp"_a, "conductivity"_a, "out"_a);

    module.def("surface_transfer", [](nb::handle nu_obj, nb::handle conductivity_obj,
                                      nb::handle diameter_obj, nb::handle out_obj) {
        const auto nu = DoubleReadView::from(nu_obj, "nu");
        const auto conductivity = DoubleReadView::from(conductivity_obj, "conductivity");
        const auto diameter = DoubleReadView::from(diameter_obj, "diameter");
        const auto out = DoubleWriteView::from(out_obj, "out");
        return call_property([&] {
            if (out.size != nu.size) throw std::invalid_argument("property output element count is incorrect");
            reject_output_overlap(out, nu, conductivity, diameter);
            const auto value = prep::surface_transfer(nu.prop_input(), conductivity.prop_input(),
                                                      diameter.prop_input());
            return publish_result(value, out, nu.size);
        });
    }, "nu"_a, "conductivity"_a, "diameter"_a, "out"_a);

    module.def("inlet_re_pr", [](nb::handle rho_obj, nb::handle mu_obj, nb::handle conductivity_obj,
                                 nb::handle cp_obj, nb::handle speed_obj, nb::handle diameter_obj,
                                 nb::handle out_re_obj, nb::handle out_pr_obj) {
        const auto rho = DoubleReadView::from(rho_obj, "rho");
        const auto mu = DoubleReadView::from(mu_obj, "mu");
        const auto conductivity = DoubleReadView::from(conductivity_obj, "conductivity");
        const auto cp = DoubleReadView::from(cp_obj, "cp");
        const auto speed = DoubleReadView::from(speed_obj, "speed");
        const auto diameter = DoubleReadView::from(diameter_obj, "diameter");
        const auto out_re = DoubleWriteView::from(out_re_obj, "out_re");
        const auto out_pr = DoubleWriteView::from(out_pr_obj, "out_pr");
        return call_property([&] {
            if (out_re.size != rho.size || out_pr.size != rho.size)
                throw std::invalid_argument("property output element count is incorrect");
            reject_output_overlap(out_re, out_pr, rho, mu, conductivity, cp, speed, diameter);
            reject_output_overlap(out_pr, rho, mu, conductivity, cp, speed, diameter);
            const auto value = prep::inlet_re_pr(rho.prop_input(), mu.prop_input(), conductivity.prop_input(),
                                                 cp.prop_input(), speed.prop_input(), diameter.prop_input());
            return std::make_tuple(
                publish_result(value[0], out_re, rho.size),
                publish_result(value[1], out_pr, rho.size));
        });
    }, "rho"_a, "mu"_a, "conductivity"_a, "cp"_a, "speed"_a, "diameter"_a, "out_re"_a, "out_pr"_a);

    module.def("inlet_transfer", [](nb::handle nu_obj, nb::handle conductivity_obj, nb::handle diameter_obj,
                                    nb::handle area_obj, nb::handle epsilon_obj,
                                    nb::handle out_surface_obj, nb::handle out_volume_obj, nb::handle out_pore_obj) {
        const auto nu = DoubleReadView::from(nu_obj, "nu");
        const auto conductivity = DoubleReadView::from(conductivity_obj, "conductivity");
        const auto diameter = DoubleReadView::from(diameter_obj, "diameter");
        const auto area = DoubleReadView::from(area_obj, "area");
        const auto epsilon = DoubleReadView::from(epsilon_obj, "epsilon");
        const auto out_surface = DoubleWriteView::from(out_surface_obj, "out_surface");
        const auto out_volume = DoubleWriteView::from(out_volume_obj, "out_volume");
        const auto out_pore = DoubleWriteView::from(out_pore_obj, "out_pore");
        return call_property([&] {
            if (out_surface.size != nu.size || out_volume.size != nu.size || out_pore.size != nu.size)
                throw std::invalid_argument("property output element count is incorrect");
            reject_output_overlap(out_surface, out_volume, out_pore, nu, conductivity, diameter, area, epsilon);
            reject_output_overlap(out_volume, out_pore, nu, conductivity, diameter, area, epsilon);
            reject_output_overlap(out_pore, nu, conductivity, diameter, area, epsilon);
            const auto value = prep::inlet_transfer(nu.prop_input(), conductivity.prop_input(),
                                                    diameter.prop_input(), area.prop_input(), epsilon.prop_input());
            return std::make_tuple(
                publish_result(value[0], out_surface, nu.size),
                publish_result(value[1], out_volume, nu.size),
                publish_result(value[2], out_pore, nu.size));
        });
    }, "nu"_a, "conductivity"_a, "diameter"_a, "area"_a, "epsilon"_a, "out_surface"_a, "out_volume"_a, "out_pore"_a);

    module.def("volumetric_transfer", [](nb::handle surface_obj, nb::handle area_obj, nb::handle out_obj) {
        const auto surface = DoubleReadView::from(surface_obj, "surface");
        const auto area = DoubleReadView::from(area_obj, "area");
        const auto out = DoubleWriteView::from(out_obj, "out");
        return call_property([&] {
            if (out.size != surface.size) throw std::invalid_argument("property output element count is incorrect");
            reject_output_overlap(out, surface, area);
            const auto value = prep::volumetric_transfer(surface.prop_input(), area.prop_input());
            return publish_result(value, out, surface.size);
        });
    }, "surface"_a, "area"_a, "out"_a);

    module.def("pore_conductivity", [](nb::handle epsilon_obj, nb::handle conductivity_obj, nb::handle out_obj) {
        const auto epsilon = DoubleReadView::from(epsilon_obj, "epsilon");
        const auto conductivity = DoubleReadView::from(conductivity_obj, "conductivity");
        const auto out = DoubleWriteView::from(out_obj, "out");
        return call_property([&] {
            if (out.size != epsilon.size) throw std::invalid_argument("property output element count is incorrect");
            reject_output_overlap(out, epsilon, conductivity);
            const auto value = prep::pore_conductivity(epsilon.prop_input(), conductivity.prop_input());
            return publish_result(value, out, epsilon.size);
        });
    }, "epsilon"_a, "conductivity"_a, "out"_a);

    module.def("nu_inputs", [](nb::handle route_obj, nb::handle re_obj, nb::handle pr_obj,
                               nb::handle cell_obj, nb::handle diameter_obj, nb::handle floor_obj,
                               nb::handle out_re_obj, nb::handle out_extrema_obj) {
        const auto route = strict_number<std::uint32_t>(route_obj);
        const auto re = DoubleReadView::from(re_obj, "re");
        const auto pr = route == 4 ? DoubleReadView::from(pr_obj, "pr") : DoubleReadView{};
        const auto cell = route == 4 ? DoubleReadView::from(cell_obj, "cell") : DoubleReadView{};
        const auto diameter = route == 4 ? DoubleReadView::from(diameter_obj, "diameter") : DoubleReadView{};
        const auto floor = route == 1 ? DoubleReadView::from(floor_obj, "floor") : DoubleReadView{};
        const auto out_re = DoubleWriteView::from(out_re_obj, "out_re");
        const auto out_extrema = DoubleWriteView::from(out_extrema_obj, "out_extrema");
        return call_property([&] {
            if (route > 4) throw std::invalid_argument("unsupported Nu route");
            if (out_re.size != re.size || out_extrema.size != 4)
                throw std::invalid_argument("property output element count is incorrect");
            reject_output_overlap(out_re, out_extrema, re, pr, cell, diameter, floor);
            reject_output_overlap(out_extrema, re, pr, cell, diameter, floor);
            std::array<double, 4> observed{};
            const auto value = prep::nu_inputs(static_cast<prep::NuRoute>(route), re.prop_input(),
                                               pr.prop_input(), cell.prop_input(), diameter.prop_input(),
                                               floor.prop_input(), observed);
            auto events = publish_result(value, out_re, re.size);
            std::copy(observed.begin(), observed.end(), out_extrema.data);
            return events;
        });
    }, "route"_a, "re"_a, "pr"_a.none(), "cell"_a.none(), "diameter"_a.none(), "floor"_a.none(),
       "out_re"_a, "out_extrema"_a);

    module.def("nu", [](nb::handle route_obj, nb::handle topology_obj, nb::handle re_obj, nb::handle pr_obj,
                        nb::handle cell_obj, nb::handle diameter_obj, nb::handle alpha_obj, nb::handle out_obj) {
        const auto route = strict_number<std::uint32_t>(route_obj);
        const auto topology = strict_number<std::uint32_t>(topology_obj);
        const auto re = DoubleReadView::from(re_obj, "re");
        const auto pr = DoubleReadView::from(pr_obj, "pr");
        const auto cell = route == 2 ? DoubleReadView{} : DoubleReadView::from(cell_obj, "cell");
        const auto diameter = route == 2 ? DoubleReadView{} : DoubleReadView::from(diameter_obj, "diameter");
        const double alpha = strict_number<double>(alpha_obj);
        const auto out = DoubleWriteView::from(out_obj, "out");
        return call_property([&] {
            if (route > 4 || topology > 1) throw std::invalid_argument("unsupported Nu route or topology");
            if (out.size != re.size) throw std::invalid_argument("property output element count is incorrect");
            reject_output_overlap(out, re, pr, cell, diameter);
            const auto value = prep::nusselt(static_cast<prep::NuRoute>(route),
                                             static_cast<tpmshx::Topology>(topology),
                                             re.prop_input(), pr.prop_input(),
                                             cell.prop_input(), diameter.prop_input(), alpha);
            return publish_result(value, out, re.size);
        });
    }, "route"_a, "topology"_a, "re"_a, "pr"_a, "cell"_a.none(), "diameter"_a.none(), "alpha"_a, "out"_a);

    module.def("roughness", [](nb::handle quantity_obj, nb::handle first_obj, nb::handle second_obj,
                               nb::handle out_obj) {
        const auto quantity = strict_number<std::uint32_t>(quantity_obj);
        const auto first = quantity == 5 ? DoubleReadView{} : DoubleReadView::from(first_obj, "first");
        const bool paired = quantity == 1 || quantity == 2 || quantity == 3;
        const auto second = paired ? DoubleReadView::from(second_obj, "second") : DoubleReadView{};
        const auto out = DoubleWriteView::from(out_obj, "out");
        return call_property([&] {
            if (quantity > 5) throw std::invalid_argument("unknown roughness quantity");
            const auto count = quantity == 5 ? std::size_t{1} : first.size;
            if (out.size != count) throw std::invalid_argument("property output element count is incorrect");
            reject_output_overlap(out, first, second);
            const auto value = prep::roughness(static_cast<prep::RoughnessQuantity>(quantity),
                                               first.prop_input(), second.prop_input());
            return publish_result(value, out, count);
        });
    }, "quantity"_a, "first"_a.none(), "second"_a.none(), "out"_a);
}

}  // namespace tpmshx::bindings
