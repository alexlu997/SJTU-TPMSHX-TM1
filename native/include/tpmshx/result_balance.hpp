#pragma once

#include "tpmshx/result_balance_types.hpp"
#include "tpmshx/result_core.hpp"
#include "tpmshx/result_arithmetic.hpp"

#include <cstddef>

namespace tpmshx::result::balance {

using NormValues = tpmshx_result_norm_values_v1;
using MassValues = tpmshx_result_mass_values_v1;
using PlaneValues = tpmshx_result_plane_values_v1;
using EnergyPhase = tpmshx_result_energy_phase_v1;
using EnergyValues = tpmshx_result_energy_values_v1;

bool ports_complete(const RawArray* mass, std::size_t dimension, std::uint32_t direction, const RawArray* openings);
NormValues norms(const RawArray& residual, Diagnostics&);
MassValues mass(const RawArray* faces, std::size_t dimension, Diagnostics&);
PlaneValues plane_sums(const RawArray* planes, std::size_t plane_count, Diagnostics&);
EnergyValues energy(const EnergyPhase* phases, std::size_t phase_count, double reservoir);
std::vector<tpmshx_result_zone_temperatures_v1> zone_temperatures_2d(
    const RawArray* widths, const RawLabels& labels, const RawArray* temperatures,
    std::size_t zone_count, Diagnostics& diagnostics);
Number zone_mean(const Array& values, const Array* weights, Diagnostics&);
Number zone_std(const Array& values, const Array* weights, Diagnostics&);
Number zone_minimum(const Array& values);
Number zone_maximum(const Array& values);
Number zone_spread(const Array& values, Diagnostics&);
arithmetic::Tensor zone_power_two(const Array& values, Diagnostics&);
arithmetic::Tensor zone_speed_from_squared(const Array& u, const Array& v, Diagnostics&);
double zone_cv(double deviation, double mean);

}  // namespace tpmshx::result::balance
