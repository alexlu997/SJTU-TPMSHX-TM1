#include "../../native/preprocess/quick_design_prepare.hpp"
#include "../../native/preprocess/scalar_cache.hpp"
#include "tpmshx/preparation_case.hpp"

#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

using std::isfinite;
namespace p = tpmshx::preparation;

#define CHECK(test) do { if (!(test)) { std::fprintf(stderr, "Quick prepare check failed at line %d\n", __LINE__); return 1; } } while (0)

namespace {

p::QuickDesignInput make_input() {
    p::QuickDesignInput value{};
    value.values = {7., .5, .084, .025, .07, 16., 1e-5, .03, .02, 480., 320., 9e6, 9e6};
    value.topology = "Diamond";
    value.arrangement = "cross";
    value.property_mode = "const";
    value.fluids = {"air", "air"};
    value.have_height = true;
    return value;
}

}  // namespace

int main() {
    // 1. Signaling-NaN safe collect_range check (moved from quick_prepare_c_smoke).
    {
        double values[]{1., 0., 4., 1.};
        const std::uint64_t signaling_nan = UINT64_C(0x7ff0000000000001);
        std::memcpy(&values[1], &signaling_nan, sizeof(signaling_nan));
        CHECK(std::feclearexcept(FE_ALL_EXCEPT) == 0);
        const auto sample = p::collect_range({values, 4}, 2., 3.);
        CHECK(!std::fetestexcept(FE_INVALID) && sample.have_finite && sample.nonfinite == 1);
        CHECK(sample.minimum == 1. && sample.minimum_index == 0 && sample.maximum == 4. && sample.maximum_index == 2);
        CHECK(sample.low == 2 && sample.high == 1 && sample.size == 4);
    }

    // 2. Cross-flow air/air pressure fractions and full preparation.
    auto raw = make_input();
    const auto dp = p::quick_pressure_fractions(raw);
    CHECK(dp.fractions[0] > 0. && dp.fractions[1] > 0. && dp.ranges.size() == 6);
    CHECK(dp.ranges[0].label == "air_viscosity" && dp.ranges[0].side == 0);
    CHECK(dp.ranges[0].bounds[0] == 200. && dp.ranges[0].bounds[1] == 1100. && dp.ranges[0].temperature_K == 480.);
    CHECK(dp.ranges[3].side == 1 && dp.ranges[3].temperature_K == 320.);
    for (std::size_t n = 0; n < 4; ++n) CHECK(dp.floating_events[n] == 0);

    const auto full = p::prepare_quick_design(raw);
    CHECK(full.shape[0] == 60 && full.shape[1] == 40 && full.shape[2] == 1);
    CHECK(full.epsilon.size() == 2400 && full.solid_conductivity.size() == 2400);
    CHECK(full.controls.have_q_relative_tolerance && full.controls.have_chunk_iterations);
    CHECK(full.controls.q_relative_tolerance == 1e-4 && full.controls.chunk_iterations == 100);
    for (std::size_t n = 0; n < 2; ++n) CHECK(full.pressure.fractions[n] == dp.fractions[n]);
    CHECK(full.widths[0].size() == 60 && full.edges[0].size() == 61 && full.pressure.ranges.size() == 6);
    CHECK(full.cell_length_m == .007 && full.wall_thickness_m == .0005);

    // 3. Gyroid repeat determinism.
    {
        auto gyroid = make_input();
        gyroid.topology = "Gyroid";
        const auto first = p::prepare_quick_design(gyroid);
        const auto second = p::prepare_quick_design(gyroid);
        CHECK(first.solid_conductivity[0] == second.solid_conductivity[0]);
        CHECK(first.pressure.fractions[0] == second.pressure.fractions[0]);
    }

    // 4. Counter-flow shape and controls.
    {
        auto counter = make_input();
        counter.arrangement = "counter";
        const auto prepared = p::prepare_quick_design(counter);
        CHECK(prepared.shape[1] == 1 && prepared.shape[2] == 2);
        CHECK(!prepared.controls.have_q_relative_tolerance && !prepared.controls.have_chunk_iterations);
    }

    // 5. Invalid arrangement & NaN validation.
    {
        auto bad_arr = make_input();
        bad_arr.arrangement = "anything";
        const auto ok_dp = p::quick_pressure_fractions(bad_arr);
        CHECK(isfinite(ok_dp.fractions[0]));
        bool threw = false;
        try {
            (void)p::prepare_quick_design(bad_arr);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw);

        auto nan_span = make_input();
        nan_span.values[p::quick_value_span] = NAN;
        threw = false;
        try {
            (void)p::prepare_quick_design(nan_span);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw);
    }

    // 6. Water vapor-state rejection with formatted status & message.
    {
        auto water_bad = make_input();
        water_bad.fluids[0] = "water";
        water_bad.values[p::quick_value_temperature_a] = 350.;
        water_bad.values[p::quick_value_pressure_a] = 10000.;
        bool caught = false;
        try {
            (void)p::quick_pressure_fractions(water_bad);
        } catch (const p::QuickDesignStateError& err) {
            caught = (err.status() == TPMSHX_PREPARATION_WATER_STATE
                      && std::string(err.what()).find("quick-design properties: water index=(), T=350 K") != std::string::npos);
        }
        CHECK(caught);
    }

    // 7. Water, sCO2, CO2 full vs pressure-fraction agreement.
    for (int fluid = 0; fluid < 3; ++fluid) {
        const char* names[]{"water", "sco2", "co2"};
        auto cfg = make_input();
        cfg.fluids[0] = names[fluid];
        if (fluid == 0) {
            cfg.values[p::quick_value_temperature_a] = 350.;
            cfg.values[p::quick_value_pressure_a] = 200000.;
        }
        const auto p_only = p::quick_pressure_fractions(cfg);
        const auto p_full = p::prepare_quick_design(cfg);
        for (std::size_t n = 0; n < 2; ++n) {
            CHECK(isfinite(p_only.fractions[n]) && p_only.fractions[n] > 0.
                  && p_only.fractions[n] == p_full.pressure.fractions[n]);
        }
    }

    // 8. EOS cache hits & misses for sCO2 and CO2.
    for (int fluid = 0; fluid < 2; ++fluid) {
        const char* names[]{"sco2", "co2"};
        const std::uint32_t id = fluid ? TPMSHX_PREPARATION_CACHE_CO2 : TPMSHX_PREPARATION_CACHE_SCO2;
        p::clear_scalar_cache(id);
        auto cfg = make_input();
        cfg.fluids[0] = names[fluid];
        const auto p_only = p::quick_pressure_fractions(cfg);
        CHECK(p_only.ranges.size() == 3 && p_only.ranges[0].side == 1);
        auto info = p::scalar_cache_info(id);
        CHECK(info.misses == (fluid ? 1u : 4u) && info.hits == (fluid ? 3u : 0u));
        const auto p_full = p::prepare_quick_design(cfg);
        info = p::scalar_cache_info(id);
        CHECK(p_full.pressure.fractions[0] == p_only.fractions[0]);
        CHECK(info.misses == (fluid ? 1u : 4u) && info.hits == (fluid ? 7u : 4u));
    }

    std::puts("Quick preparation C++ smoke: fields, controls, ranges, EOS caches and failure checks passed");
    return 0;
}
