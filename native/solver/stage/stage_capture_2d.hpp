#pragma once

#include "stage/saved_plane.hpp"

namespace tpmshx::stages {
OwnedCapture2D capture_2d(const tpmshx_preparation_case_2d_v1&, std::unique_ptr<PlaneRaw>,
    const PlaneConfig&, const char* result_id, bool inlet_recorded, const uint32_t* range_captured);
PlaneResultView stage_view(const Capture2D&);
const PlaneExecution& plane_execution(const Capture2D&);
const PlaneSummary& plane_summary(const Capture2D&);
std::array<double, 2> plane_application_hv(const std::array<double, 2>&, const std::array<double, 2>&);
std::string plane_report(Capture2D&);
int plane_zone_temperatures(const tpmshx_result_array_v2*, const tpmshx_result_labels_v1*,
    const tpmshx_result_array_v2*, size_t, tpmshx_result_zone_temperatures_v1*, double, double,
    const double*, size_t, double*, const double*, size_t, double*, tpmshx_result_diagnostics_v1*, char*, size_t);
}  // namespace tpmshx::stages
