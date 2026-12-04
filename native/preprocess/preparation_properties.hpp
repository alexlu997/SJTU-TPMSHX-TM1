#pragma once

#include "../numerics/property_kernels.hpp"
#include "tpmshx/finite_volume.hpp"
#include "tpmshx/preparation_types.hpp"
#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tpmshx::preparation {

using tpmshx::Empirical;
using tpmshx::NuRoute;
using tpmshx::RoughnessQuantity;
using tpmshx::property_event_count;
static_assert(property_event_count == TPMSHX_PREPARATION_FP_EVENT_COUNT);

struct EmpiricalRange {
    const char* label;
    std::array<double,2> bounds;
};
// Inputs are broadcast float64 buffers. Results keep one event word for each operation.
struct PropertyInput {ArrayView<const double> values;};
struct PropertyResult {
    std::vector<double> values;
    std::array<std::uint32_t,property_event_count> events{};
};
struct PropertyFailure {
    std::uint32_t reason=0,input=0;
    std::size_t index=std::numeric_limits<std::size_t>::max();
    std::size_t first_t_index=std::numeric_limits<std::size_t>::max();
    std::size_t first_p_index=std::numeric_limits<std::size_t>::max();
    double temperature=std::numeric_limits<double>::quiet_NaN();
    double pressure=std::numeric_limits<double>::quiet_NaN();
    double detail=std::numeric_limits<double>::quiet_NaN();
    tpmshx_preparation_fp_failure_v1 fp{};
};
inline tpmshx_property_failure_v1 failure_record(const PropertyFailure& value) {
    return {value.reason,value.input,value.index,value.first_t_index,value.first_p_index,
        value.temperature,value.pressure,value.detail,value.fp};
}

class PropertyError : public std::runtime_error {
public:
    PropertyError(int status,const std::string& text,PropertyFailure failure={},std::size_t cause_offset=std::string::npos)
        :std::runtime_error(text),status(status),failure(failure),cause_offset(cause_offset) {
        if (status==3 && !this->failure.fp.python_cause) this->failure.fp.python_cause=3;
    }
    int status;
    PropertyFailure failure;
    std::size_t cause_offset;
};

PropertyNumber reynolds_point(PropertyNumber rho,PropertyNumber speed,PropertyNumber diameter,
    PropertyNumber mu,std::array<std::uint32_t,property_event_count>& events);
PropertyNumber prandtl_point(PropertyNumber mu,PropertyNumber cp,PropertyNumber conductivity,
    std::array<std::uint32_t,property_event_count>& events);
PropertyNumber surface_transfer_point(PropertyNumber nu,PropertyNumber conductivity,PropertyNumber diameter,
    std::array<std::uint32_t,property_event_count>& events);
PropertyNumber volumetric_transfer_point(PropertyNumber surface,PropertyNumber area,
    std::array<std::uint32_t,property_event_count>& events);
PropertyNumber pore_conductivity_point(PropertyNumber epsilon,PropertyNumber conductivity,
    std::array<std::uint32_t,property_event_count>& events);
std::vector<std::vector<double>> property_eos_query(const std::vector<std::string>& keys,
    const char* input,const std::vector<double>& first,const std::vector<double>& pressure,
    bool scalar);
std::pair<std::string,std::string> property_backend();
PropertyResult empirical(Empirical getter,PropertyInput temperature,PropertyInput pressure);
EmpiricalRange empirical_range(Empirical getter);
PropertyResult nu_inputs(NuRoute route,PropertyInput re,PropertyInput pr,PropertyInput cell,
    PropertyInput diameter,PropertyInput floor,std::array<double,4>& extrema);
PropertyResult nusselt(NuRoute route,Topology topology,PropertyInput re,PropertyInput pr,
    PropertyInput cell,PropertyInput diameter,double alpha);
PropertyResult roughness(RoughnessQuantity quantity,PropertyInput first,PropertyInput second);
PropertyResult reynolds(PropertyInput rho,PropertyInput speed,PropertyInput diameter,PropertyInput mu);
PropertyResult prandtl(PropertyInput mu,PropertyInput cp,PropertyInput conductivity);
PropertyResult surface_transfer(PropertyInput nu,PropertyInput conductivity,PropertyInput diameter);
std::array<PropertyResult,2> inlet_re_pr(PropertyInput rho,PropertyInput mu,PropertyInput k,
    PropertyInput cp,PropertyInput speed,PropertyInput diameter);
PropertyResult volumetric_transfer(PropertyInput surface,PropertyInput area);
PropertyResult pore_conductivity(PropertyInput epsilon,PropertyInput conductivity);
std::array<PropertyResult,3> inlet_transfer(PropertyInput nu,PropertyInput k,PropertyInput diameter,
    PropertyInput area,PropertyInput epsilon);
void validate_water_pt(ArrayView<const double> temperature,ArrayView<const double> pressure);
void validate_co2_pt(ArrayView<const double> temperature,ArrayView<const double> pressure);
void validate_sco2(ArrayView<const double> temperature,ArrayView<const double> pressure);
std::vector<double> co2_pt(const std::vector<std::uint32_t>& keys,
    ArrayView<const double> temperature,ArrayView<const double> pressure,bool scalar_bundle);
std::vector<double> sco2_pt(std::uint32_t form,const std::vector<std::string>& keys,
    ArrayView<const double> temperature,ArrayView<const double> pressure);
std::vector<double> sco2_hp(ArrayView<const double> enthalpy,ArrayView<const double> pressure,bool scalar);

}  // namespace tpmshx::preparation
