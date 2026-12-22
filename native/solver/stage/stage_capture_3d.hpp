#pragma once

#include "stage/saved_volume.hpp"

namespace tpmshx::stages {
OwnedCapture3D capture_3d(const SavedVolume&, std::unique_ptr<VolumeRaw>,
                          const VolumeControl&, const char* result_id);
VolumeResultView stage_view(const Capture3D&);
const VolumeExecution& volume_execution(const Capture3D&);
VolumeSummary volume_summary(Capture3D&, bool include_audit);
std::string volume_report(Capture3D&);
}  // namespace tpmshx::stages
