#pragma once
#include <cstdio>
#include <mutex>
#include "tpmshx/recorded_report.hpp"
#include "tpmshx/stage_run_3d_c_api.h"
#include "tpmshx/quick_design_stage_c_api.h"

namespace tpmshx::stages {
using result::stage::Report;
class ExecutionReport {
    std::once_flag once_;
    std::string json_;
public:
    template<class Build>
    const char* read(Build build, char* error, size_t capacity) {
        if (!error || !capacity) return nullptr;
        try {
            std::call_once(once_, [&] { json_ = result::stage::json(build()); });
            error[0] = 0;
            return json_.c_str();
        } catch (const std::exception& reason) {
            std::snprintf(error, capacity, "%s", reason.what());
            return nullptr;
        }
    }
};
Report::Object execution_report(const tpmshx_stage_execution_v1&, const tpmshx_result_evidence_v1&);
Report effective_settings(const tpmshx_preparation_case_2d_v1&, const tpmshx_stage_run_result_2d_v1&,
                          const tpmshx_stage_run_2d_execution_v1&, const tpmshx_full_2d_flow_method_v1 (&)[2]);
Report effective_settings(const tpmshx_stage_saved_case_3d_v4&, const tpmshx_stage_run_result_3d_v1&,
                          const tpmshx_stage_run_3d_execution_v1&);
Report quick_models(const tpmshx_quick_run_control_v2&, const tpmshx_qd_config_v1&);
Report effective_settings(const tpmshx_quick_prepared_v1&, const tpmshx_quick_run_result_v1&, const char* algorithm, Report models);
Report plane_balance(const tpmshx_model_h_result_v1&, size_t cells, double area);
Report volume_balance(const tpmshx_model_h_result_v1&, size_t cells);
}
