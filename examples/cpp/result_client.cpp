#include <tpmshx/result_stage_c_api.h>
#include <tpmshx/diagnostic_codes.hpp>
#include <tpmshx/result_balance_c_api.h>
#include <tpmshx/result_checks_c_api.h>
#include <cstring>

#include <iostream>

namespace result_cause = tpmshx::diagnostic::result_cause;
static_assert(TPMSHX_RESULT_ZERO_DIVISION == result_cause::numeric_zero_division);
static_assert(TPMSHX_RESULT_OVERFLOW == result_cause::numeric_overflow);
static_assert(TPMSHX_RESULT_VALUE_ERROR == result_cause::numeric_value_error);
static_assert(TPMSHX_RESULT_TYPE_ERROR == result_cause::input_type_error);
static_assert(TPMSHX_RESULT_INDEX_ERROR == result_cause::input_index_error);

int main() {
    if (tpmshx_result_abi_version_v1() != TPMSHX_RESULT_ABI_VERSION) return 1;
    const double values[] = {1., 2.};
    const std::size_t shape[] = {2};
    const tpmshx_result_array_v2 input{values, 1, shape};
    tpmshx_result_array_check_values_v1 checks{};
    tpmshx_result_diagnostics_v1 diagnostics{};
    char error[256]{};
    if (tpmshx_result_array_checks_v1(input, &checks, &diagnostics, error, sizeof(error))) {
        std::cerr << error << '\n';
        return 2;
    }
    if (!checks.all_finite || checks.all_zero) return 3;
    const double zeros[4]{}, opening[1]{1.};
    const std::size_t x_shape[]{2,1}, y_shape[]{1,2}, mask_shape[]{1};
    const tpmshx_result_array_v2 mass[]{{zeros,2,x_shape},{zeros,2,y_shape}};
    const tpmshx_result_array_v2 masks[]{{opening,1,mask_shape},{opening,1,mask_shape}};
    uint32_t complete{};
    if (tpmshx_result_ports_complete_v1(mass,2,0,masks,&complete,&diagnostics,error,sizeof(error)) || !complete) return 6;
    if (std::strcmp(tpmshx_result_saved_gate_name_v1(0),"simple_ok") || tpmshx_result_saved_gate_name_v1(6)) return 7;
    const tpmshx_result_recorded_ratio_v1 ratios[]{{1,.01},{1,0.},{1,0.},{1,0.}};
    tpmshx_result_phase2a_values_v1 certificate{};
    if (tpmshx_result_phase2a_v1(1,ratios,1.,-1.,{},1,&certificate,&diagnostics,error,sizeof(error))
        || certificate.gate_count!=6 || certificate.gates[0].passed || !certificate.gates[5].passed) return 8;
    tpmshx_result_condition_v1 condition{};
    condition.converged=1;
    condition.target_kind=TPMSHX_RESULT_DUTY_TARGET_W;
    condition.target=1.;
    tpmshx_result_condition_values_v2 final{};
    if (tpmshx_result_final_condition_v2(&condition,&final,&diagnostics,error,sizeof(error))
        || final.reason_count!=1 || std::strcmp(final.reasons[0],tpmshx::diagnostic::quick_duty_below_target)
        || final.pressure_exceeded[0] || final.pressure_exceeded[1]) return 9;
    tpmshx_result_evidence_v1 historical{};
    historical.abi_version = TPMSHX_RESULT_STAGE_ABI_VERSION;
    historical.struct_size = sizeof(historical);
    historical.result_id = "independent-historical-result";
    historical.dimension = 2;
    historical.converged = historical.model_active_b = historical.richardson_extrapolated = -1;
    historical.active_fluids[0] = historical.active_fluids[1] = 1;
    tpmshx_stage_output_v1 performance{};
    performance.struct_size = sizeof(performance);
    if (tpmshx_result_stage_evaluate_v1(&historical, nullptr, &performance, error, sizeof(error))) {
        std::cerr << error << '\n';
        return 4;
    }
    const bool valid = performance.metric_count == 17 && std::strstr(performance.json, "unverified");
    tpmshx_result_stage_release_v1(&performance);
    if (!valid) return 5;
    std::cout << "Independent result library: arrays and historical stage evaluation\n";
}
