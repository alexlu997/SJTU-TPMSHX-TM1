#pragma once

#include <cstddef>
#include <cstdint>

struct tpmshx_property_sample_v1 {
    std::uint32_t side;
    std::int64_t outer_index;
    const char* stage;
    const char* quantity;
    const char* provider;
    const char* temperature;
    const char* pressure;
    const char* operation;
};

struct tpmshx_property_sampling_v1 {
    const tpmshx_property_sample_v1* records;
    std::size_t count;
};
