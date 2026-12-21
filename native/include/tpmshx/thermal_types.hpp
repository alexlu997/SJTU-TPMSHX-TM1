#pragma once

#include "tpmshx/finite_volume.hpp"

namespace tpmshx {

enum class TemperatureStop { converged, budget_exhausted, cancelled };
struct PhysicalHeatLedger;

}  // namespace tpmshx
