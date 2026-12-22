#include "stage/stage_algorithms.hpp"
#include "thermal/enthalpy_c_views.hpp"

namespace tpmshx::stages {
const char* temperature_algorithm(uint32_t scheme) noexcept {
    switch (scheme) {
    case TPMSHX_TEMPERATURE_CC_2D:
        return "shared_fv_cc2d_tminmod_guarded_line_v1";
    case TPMSHX_TEMPERATURE_CC_3D:
        return "shared_fv_cc3d_tminmod_guarded_line_v1";
    case TPMSHX_TEMPERATURE_STAGGERED_3D:
        return "shared_fv_staggered_tminmod_picard_v1";
    default:
        return nullptr;
    }
}

const char* model_h_algorithm(uint32_t dimension) noexcept {
    switch (dimension) {
    case 2:
        return "shared_fv_model_h_2d_sou_newton_gmres_ilut_v1";
    case 3:
        return "shared_fv_model_h_3d_sou_newton_gmres_ilut_v1";
    default:
        return nullptr;
    }
}

uint32_t energy_algorithm_version(uint32_t algorithm) noexcept {
    switch (algorithm) {
    case TPMSHX_ENERGY_TEMPERATURE_SOU:
        return 2;
    default:
        return 0;
    }
}

int full_enthalpy_defaults(uint32_t dimension, uint32_t algorithm, uint32_t has_water,
                           tpmshx_energy_effective_settings_v1* out) noexcept {
    if ((dimension != 2 && dimension != 3) || algorithm != TPMSHX_ENERGY_TEMPERATURE_SOU
        || has_water > 1 || !out) {
        return 1;
    }
    *out = energy_settings_c_view(
        full_enthalpy_control(dimension, static_cast<EnthalpyAlgorithm>(algorithm), has_water != 0),
        false);
    return 0;
}
}  // namespace tpmshx::stages
