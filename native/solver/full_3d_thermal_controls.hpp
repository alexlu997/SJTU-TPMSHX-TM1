#pragma once
#include "tpmshx/temperature_driver.hpp"

namespace tpmshx::detail {

inline TemperatureControl volume_thermal_controls(std::size_t thermal_iterations, std::size_t model_h_iterations,
                                                  double relaxation) {
    const auto budget = model_h_iterations ? model_h_iterations : thermal_iterations;
    return {budget, 250, 1e-4, relaxation, relaxation, relaxation, true, true};
}

}  // namespace tpmshx::detail
