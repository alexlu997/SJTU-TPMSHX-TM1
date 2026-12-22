#pragma once

#include "thermal/enthalpy_driver_types.hpp"
#include "thermal/temperature_driver_types.hpp"
#include <cstdint>

namespace tpmshx::stages {
const char* temperature_algorithm(uint32_t scheme) noexcept;
const char* model_h_algorithm(uint32_t dimension) noexcept;
uint32_t energy_algorithm_version(uint32_t algorithm) noexcept;
int full_enthalpy_defaults(uint32_t dimension, uint32_t algorithm, uint32_t has_water,
                           tpmshx_energy_effective_settings_v1* out) noexcept;
}  // namespace tpmshx::stages
