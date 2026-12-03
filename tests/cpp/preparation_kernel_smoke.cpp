#include "tpmshx/preparation_case.hpp"
#include "tpmshx/preparation_df.hpp"
#include "tpmshx/preparation_flow.hpp"
#include "../../native/preprocess/preparation_properties.hpp"
#include "../../native/preprocess/scalar_cache.hpp"
#include "../../native/preprocess/sigmoid_preparation.hpp"

#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace p = tpmshx::preparation;

#define CHECK(cond) do { \
    if (!(cond)) { std::fprintf(stderr, "preparation_kernel_smoke failed at line %d: %s\n", __LINE__, #cond); return 1; } \
} while (0)

int check_flow_and_range() {
    const double epsilon[] = {.5}, opening[] = {1.}, widths[] = {4.};
    const double cap = p::inlet_capacity_2d({epsilon, 1}, {opening, 1}, {opening, 1}, {widths, 1}, 2., .5);
    CHECK(cap == 1.);
    CHECK(p::inlet_speed(2., 1.) == 2.);

    double values[] = {1., 0., 4., 1.};
    const std::uint64_t signaling_nan = UINT64_C(0x7ff0000000000001);
    std::memcpy(&values[1], &signaling_nan, sizeof(signaling_nan));
    CHECK(std::feclearexcept(FE_ALL_EXCEPT) == 0);
    const auto sample = p::collect_range({values, 4}, 2., 3.);
    CHECK(!std::fetestexcept(FE_INVALID) && sample.have_finite && sample.nonfinite == 1);
    CHECK(sample.minimum == 1. && sample.minimum_index == 0 && sample.maximum == 4. && sample.maximum_index == 2);
    CHECK(sample.low == 2 && sample.high == 1 && sample.size == 4);
    return 0;
}

int check_properties_and_df() {
    const auto [version, revision] = p::property_backend();
    CHECK(!version.empty() && !revision.empty());

    const double temperature = 300., pressure = 101325.;
    const double liquid_pressure = 200000., co2_temperature = 330., co2_pressure = 8000000.;
    const auto rho = p::empirical(p::Empirical::air_density, {{&temperature, 1}}, {{&pressure, 1}});
    CHECK(rho.values.size() == 1 && rho.values[0] == pressure * .028966 / (8.314 * temperature));

    p::validate_water_pt({&temperature, 1}, {&liquid_pressure, 1});
    const auto bundle = p::cached_co2(co2_temperature, co2_pressure);
    for (std::size_t i = 0; i < 5; ++i) CHECK(std::isfinite(bundle[i]));
    for (std::size_t i = 0; i < 4; ++i) CHECK(bundle[i] > 0.);
    const auto inverse = p::sco2_hp({&bundle[4], 1}, {&co2_pressure, 1}, true);
    CHECK(inverse.size() == 1 && std::fabs(inverse[0] - co2_temperature) <= 2e-8);

    const double saturation_pressure = 6713078.06290996;
    bool caught_co2 = false;
    try {
        (void)p::cached_co2(temperature, saturation_pressure);
    } catch (const p::PropertyError& error) {
        caught_co2 = (error.status == TPMSHX_PREPARATION_CO2_STATE && error.cause_offset != std::string::npos);
    }
    CHECK(caught_co2);

    bool caught_geom = false;
    try {
        (void)p::cached_geometry(tpmshx::Topology::diamond, -1., .5, 32);
    } catch (const tpmshx::geometry::ScalarGeometryError& error) {
        caught_geom = (static_cast<std::uint32_t>(error.reason) == 1);
    }
    CHECK(caught_geom);

    const auto df = p::fixed_df(1, 7., .5);
    CHECK(std::isfinite(df.K) && df.K > 0. && std::isfinite(df.cF) && df.cF > 0.);
    const auto factors = p::df_co2_factors();
    CHECK(factors.K > 0. && factors.cF > 0.);
    return 0;
}

int check_inlet_and_sigmoid() {
    p::InletPropertyQuery query;
    query.inlet.geometry = {tpmshx::Topology::gyroid, 7., .5};
    query.inlet.fluid = tpmshx::Fluid::air;
    query.inlet.velocity_m_s = 6.;
    query.inlet.temperature_K = 380.;
    query.inlet.pressure_Pa = 160000.;
    query.hydraulic_diameter_m = .002;
    query.epsilon_a = .4;
    const auto direct = p::query_inlet_properties(query);
    for (double v : direct) CHECK(std::isfinite(v));
    CHECK(direct[0] > 0. && direct[7] > 0.);

    p::clear_scalar_cache(TPMSHX_PREPARATION_CACHE_INLET);
    const auto cold = p::query_cached_inlet(query.inlet);
    {
        const auto warm = p::query_cached_inlet(query.inlet);
        CHECK(!cold.evidence.ranges.empty() && warm.evidence.events.empty());
        const auto& a = cold.properties;
        const auto& b = warm.properties;
        const double cold12[12]{a.rho, a.mu, a.k_f, a.cp, a.pr, a.re, a.nu,
            a.permeability_m2, a.forchheimer_per_m, a.pressure_gradient_Pa_m,
            a.surface_transfer_W_m2K, a.fluid_conductivity_W_mK};
        const double warm12[12]{b.rho, b.mu, b.k_f, b.cp, b.pr, b.re, b.nu,
            b.permeability_m2, b.forchheimer_per_m, b.pressure_gradient_Pa_m,
            b.surface_transfer_W_m2K, b.fluid_conductivity_W_mK};
        for (int i = 0; i < 12; ++i) CHECK(std::memcmp(&cold12[i], &warm12[i], sizeof(double)) == 0);
        CHECK(cold.properties.re != direct[5]);
        const auto info = p::scalar_cache_info(TPMSHX_PREPARATION_CACHE_INLET);
        CHECK(info.hits == 1 && info.misses == 1);
    }
    // Clear cache and release the warm copy; retained range text/labels in cold must stay intact.
    p::clear_scalar_cache(TPMSHX_PREPARATION_CACHE_INLET);
    CHECK(!cold.evidence.ranges.empty());
    CHECK(cold.evidence.ranges[0].side == "unbound" && cold.evidence.ranges[0].label == "air_viscosity");
    CHECK(!cold.evidence.ranges[0].unit.empty()
          && !cold.evidence.ranges[0].quantity.empty() && !cold.evidence.ranges[0].stage.empty());

    // Negative base with fractional exponent gives NaN in Nu/Hsf without throwing.
    query.inlet.velocity_m_s = -.2;
    const auto neg = p::query_inlet_properties(query);
    CHECK(std::isnan(neg[6]) && std::isnan(neg[10]));

    // Default sigmoid LUT creation + empty-axis / overflow rejection (moved from C ABI tests).
    const auto lut = p::default_sigmoid_table(tpmshx::Topology::gyroid, 2, 2, 16);
    CHECK(lut && lut->lut.porosity.size() == 4 && lut->lut.porosity_fast == 1);
    const auto empty_lut = p::default_sigmoid_table(tpmshx::Topology::gyroid, 0, 3, 16);
    CHECK(empty_lut && empty_lut->lut.cell_mm.empty() && empty_lut->lut.wall_mm.size() == 3 &&
          empty_lut->lut.porosity.empty() && empty_lut->lut.area_density.empty());

    const auto expect_invalid = [](auto&& fn) {
        try {
            fn();
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    CHECK(expect_invalid([] {
        (void)p::default_sigmoid_table(tpmshx::Topology::gyroid, 2, 2, 0);
    }));
    CHECK(expect_invalid([] {
        (void)p::default_sigmoid_table(
            tpmshx::Topology::gyroid, std::numeric_limits<std::size_t>::max(), 2, 16);
    }));
    CHECK(expect_invalid([] {
        (void)p::default_sigmoid_table(
            tpmshx::Topology::gyroid, 2, 2, std::numeric_limits<std::size_t>::max());
    }));
    const double dup_cells[] = {4., 4.}, walls[] = {.3, .6};
    CHECK(expect_invalid([&] {
        (void)p::sigmoid_table(p::LutOperation::get_or_build, tpmshx::Topology::gyroid, 16,
                               {dup_cells, 2}, {walls, 2}, {}, {}, 1, 1, nullptr);
    }));
    const double qx[] = {6.}, qy[] = {.45};
    CHECK(expect_invalid([&] {
        (void)p::sample_sigmoid_table(
            {empty_lut->lut.cell_mm.data(), empty_lut->lut.cell_mm.size()},
            {empty_lut->lut.wall_mm.data(), empty_lut->lut.wall_mm.size()},
            {empty_lut->lut.porosity.data(), empty_lut->lut.porosity.size()},
            {empty_lut->lut.area_density.data(), empty_lut->lut.area_density.size()},
            empty_lut->lut.porosity_fast, empty_lut->lut.area_fast, {qx, 1}, {qy, 1});
    }));

    const auto sampled = p::sample_sigmoid_table(
        {lut->lut.cell_mm.data(), lut->lut.cell_mm.size()},
        {lut->lut.wall_mm.data(), lut->lut.wall_mm.size()},
        {lut->lut.porosity.data(), lut->lut.porosity.size()},
        {lut->lut.area_density.data(), lut->lut.area_density.size()},
        lut->lut.porosity_fast, lut->lut.area_fast, {qx, 1}, {qy, 1});
    CHECK(sampled[0].size() == 1 && std::isfinite(sampled[0][0]) && sampled[0][0] > 0.);
    CHECK(sampled[1].size() == 1 && std::isfinite(sampled[1][0]) && sampled[1][0] > 0.);
    return 0;
}
}  // namespace

int main() {
    CHECK(!check_flow_and_range());
    CHECK(!check_properties_and_df());
    CHECK(!check_inlet_and_sigmoid());
    std::puts("Preparation kernel smoke: flow, range, properties, EOS, DF, inlet and sigmoid passed");
    return 0;
}
