#pragma once

#include <cstddef>
#include <cstdint>

struct tpmshx_nu_observation_v1 {
    std::uint32_t available;
    std::size_t cells, floor_cells;
    double raw_min, raw_max, re_min, re_max, pr_min, pr_max, temperature_min, temperature_max, pressure;
};

struct tpmshx_range_observation_v1 {
    const char *view, *model, *topology, *stage, *layout;
    std::uint32_t side, ndim, have_finite;
    std::size_t shape[3], minimum_index, maximum_index, low, high, size, nonfinite;
    double lower, upper, minimum, maximum;
};
struct tpmshx_stage_range_record_v1 {
    const tpmshx_range_observation_v1* sample;
    const char *label, *quantity, *unit;
    std::size_t source_count, minimum_index[3], maximum_index[3];
};
/* Borrowed last-call snapshots with the original source bounds. */
struct tpmshx_range_observations_view_v1 {
    const tpmshx_range_observation_v1* data;
    std::size_t size;
};
