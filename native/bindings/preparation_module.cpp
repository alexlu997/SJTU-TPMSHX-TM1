#include "preparation_common.hpp"

namespace tpmshx::bindings {

void bind_preparation(nb::module_& module) {
    module.attr("INTERFACE_VERSION") = 2;
    module.attr("BUILD_ID") = TPMSHX_BINDING_BUILD_ID;
    bind_preparation_flow(module);
    bind_preparation_properties(module);
    bind_preparation_df(module);
    bind_preparation_inlet_lut(module);
    bind_preparation_cases(module);
    bind_preparation_quick(module);
}

}  // namespace tpmshx::bindings

NB_MODULE(_tm1_preparation, module) {
    nanobind::set_leak_warnings(false);
    tpmshx::bindings::bind_preparation(module);
}
