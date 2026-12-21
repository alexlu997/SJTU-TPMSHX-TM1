#pragma once
#include "tpmshx/preparation_case.hpp"
#include "tpmshx/preparation_flow.hpp"
#include "tpmshx/asym_geometry.hpp"
#include "tpmshx/grid.hpp"
#include "tpmshx/zones.hpp"
#include "tpmshx/model_coefficients.hpp"
#include "tpmshx/preparation_df.hpp"
#include "tpmshx/preparation_df_data.hpp"
#include "preparation_df_fields.hpp"
#include "preparation_properties.hpp"
#include "sigmoid_preparation.hpp"
#include "preparation_nu.hpp"
#include "../geometry/field_continuous.hpp"
#include "../geometry/field_lut.hpp"
#include "../geometry/field_sigmoid.hpp"
#include "../numerics/contiguous_sum.hpp"
#include "../numerics/scalar_range_samples.hpp"

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>


namespace tpmshx::preparation::case_detail {
namespace g = grid;
namespace data = model_coefficients;
inline constexpr const char* logger = "tpmshx.preprocess.two_d.preparation";

class FloatingEnvironment {
public:
    FloatingEnvironment() { std::fegetenv(&saved_); }
    ~FloatingEnvironment() { std::fesetenv(&saved_); }
private:
    std::fenv_t saved_;
};

struct FullFace { double center, width; };
struct LocalGeometry2D { std::vector<double> cell_mm, wall_mm, epsilon, solid, radius, area, diameter; };
struct InletGeometry2D {
    geometry::MaterialGeometry material;
    PhysicalGrid2D grid;
    std::array<PreparedSide2D, 2> sides;
    std::optional<LocalGeometry2D> local;
};

std::string fixed(double value, int precision);
bool is_diamond(Topology topology);
const char* topology_name(Topology topology);
const char* fluid_name(Fluid fluid);
bool near_domain_length(double value, double target);
bool campaign_domain_matches(const CaseInput2D& input);
bool campaign_domain_matches(const CaseInput3D& input);
bool port_window_calibrated(int direction, double cross, double in_c, double in_w,
                            double out_c, double out_w, bool campaign_domain);
bool port_is_calibrated(const CaseInput2D& input, const InletInput2D& inlet, bool campaign_domain);
bool port_is_calibrated(const CaseInput3D& input, const InletInput3D& inlet, bool campaign_domain);
std::size_t count(std::size_t nx, std::size_t ny);
void positive(double value, const std::string& field);
std::size_t first_cross_axis(int direction);
std::optional<FullFace> full_face(double inlet_width, double outlet_width, double cross, const std::string& prefix);
void check_sco2_geometry(bool discrete, double offset);
void check_co2_geometry(bool discrete, double offset);
g::Values unique(g::Values values);
g::Values bounds(double length, const g::Values& points);
std::string sample_index(const PreparationRange& range, std::size_t index);
std::string range_warning(const PreparationRange& range);
PropertyInput operand(const double& value);
const std::array<double, 2>& re_range(Fluid fluid);
void require_valid_chi(const PreparationOptions& options);
const geometry::Co2GeometryTable& co2_table(Topology topology);
double control_midpoint(double length, struct Records* records, const char* source = "control-axis-midpoint");
std::vector<double> control_axis(std::size_t count, double length, struct Records* records = nullptr);
void reject_per_cell_2d(const PreparationOptions& options);

struct Records {
    PreparationEvidence& output;
    const PreparationCallbacks& callbacks;
    std::vector<std::pair<bool,std::size_t>> warning_order;
    std::vector<std::string> plain_warnings;

    void observe(const PreparationRange& range,bool cached,std::optional<double> scalar={}) {
        if (callbacks.observe_range) callbacks.observe_range(callbacks.context,range,cached,scalar);
    }
    void merge(const PreparationEvidence& evidence,const std::string& side={},const std::string& layout="scalar") {
        for (const auto& range:evidence.ranges) {
            const auto bound_side=side.empty()?range.side:side;
            const auto bound_stage=side.empty()?range.stage:"inlet";
            const auto bound_layout=side.empty()?range.layout:layout;
            collect(range.source,bound_side,bound_stage,bound_layout,range.label,range.quantity.c_str(),
                range.unit.c_str(),range.bounds,range.shape,range.sample,range.bounds_list,{},false);
            for (auto& saved:output.ranges) if (saved.source==range.source && saved.shape==range.shape
                    && saved.side==bound_side && saved.stage==bound_stage && saved.layout==bound_layout) {
                saved.last=range.last;observe(saved,true);break;
            }
        }
        for (const auto& message:evidence.warnings) warning(message);
        output.events.insert(output.events.end(),evidence.events.begin(),evidence.events.end());
    }
    void emit(PreparationEvent event) {
        output.events.push_back(std::move(event));
        if (callbacks.event) callbacks.event(callbacks.context,output.events.back());
    }
    void floating(const std::array<std::uint32_t,property_event_count>& events,const char* source="") {
        for (auto encoded:events) if (encoded)
            emit({PreparationEventKind::floating_point,"",source,encoded});
    }
    void warning(std::string message) {
        if (std::find(plain_warnings.begin(),plain_warnings.end(),message)!=plain_warnings.end()) return;
        warning_order.emplace_back(false,plain_warnings.size());plain_warnings.push_back(std::move(message));
    }
    void range(std::vector<std::string> source,const std::string& side,const std::string& stage,
               const std::string& layout,std::string label,const char* quantity,const char* unit,
               const std::array<double,2>& limits,double value,std::vector<std::size_t> shape={},bool bounds_list=false,
               std::optional<double> notice_scalar={},double absolute_tolerance=0.) {
        PreparationRangeSample sample;
        sample.size=1;for (const auto extent:shape) sample.size=count(sample.size,extent);
        sample.have_finite=std::isfinite(value);
        if (sample.have_finite) {
            sample.minimum=sample.maximum=value;
            sample.low=value<limits[0]-absolute_tolerance?sample.size:0;
            sample.high=value>limits[1]+absolute_tolerance?sample.size:0;
        } else sample.nonfinite=sample.size;
        collect(std::move(source),side,stage,layout,std::move(label),quantity,unit,limits,
                std::move(shape),sample,bounds_list,notice_scalar.value_or(value));
    }
    void range(std::vector<std::string> source,const std::string& side,const std::string& stage,
               const std::string& layout,std::string label,const char* quantity,const char* unit,
               const std::array<double,2>& limits,const std::vector<double>& values,
               std::vector<std::size_t> shape) {
        const auto sample=detail::collect_range<PreparationRangeSample>(values.size(),
            [&](std::size_t index) {return values[index];},limits[0],limits[1]);
        collect(std::move(source),side,stage,layout,std::move(label),quantity,unit,limits,
                std::move(shape),sample,false);
    }
    void collect(std::vector<std::string> source,const std::string& side,const std::string& stage,
                 const std::string& layout,std::string label,const char* quantity,const char* unit,
                 const std::array<double,2>& limits,std::vector<std::size_t> shape,
                 PreparationRangeSample sample,bool bounds_list,std::optional<double> scalar={},bool notify=true) {
        for (auto& previous:output.ranges) if (previous.source==source && previous.side==side
                && previous.stage==stage && previous.layout==layout && previous.shape==shape) {
            auto aggregate=previous.sample;
            if (sample.low+sample.high>aggregate.low+aggregate.high) {
                aggregate.low=sample.low;aggregate.high=sample.high;aggregate.size=sample.size;
            }
            if (sample.have_finite) {
                if (!aggregate.have_finite || sample.minimum<aggregate.minimum) {
                    aggregate.minimum=sample.minimum;aggregate.minimum_index=sample.minimum_index;
                }
                if (!aggregate.have_finite || sample.maximum>aggregate.maximum) {
                    aggregate.maximum=sample.maximum;aggregate.maximum_index=sample.maximum_index;
                }
                aggregate.have_finite=true;
            }
            aggregate.nonfinite=std::max(aggregate.nonfinite,sample.nonfinite);
            previous.sample=aggregate;previous.last=sample;
            if (notify) observe(previous,false,scalar);
            return;
        }
        warning_order.emplace_back(true,output.ranges.size());
        output.ranges.push_back({std::move(source),side,stage,layout,std::move(label),quantity,unit,limits,
                                 std::move(shape),sample,sample,bounds_list});
        if (notify) observe(output.ranges.back(),false,scalar);
    }
};


PropertyResult inlet_re(double rho, double velocity, double diameter, double mu, Records& records);
InletQueryResult inlet_property_values(const InletPropertyQuery& query, Records& records,
    const std::string& side, const std::string& stage, const std::string& layout, bool raw_query,
    std::uint32_t notice_side = 0);
void finish_warnings(Records& records);

template<class Input> bool co2_geometry(const Input& input) {
    return input.sides[0].fluid==Fluid::co2 || input.sides[1].fluid==Fluid::co2;
}
template<class Input,class Inlet>
std::pair<DfSelection,DfPair> experiment_selection(const Input& input,const Inlet& inlet,
                                                 std::size_t side,bool continuous=false) {
    const auto topology=static_cast<std::uint32_t>(input.geometry.topology);
    const auto fluid=static_cast<std::uint32_t>(inlet.fluid);
    const auto cell=input.geometry.cell_length_mm,wall=input.geometry.wall_thickness_mm,speed=inlet.velocity_m_s;
    try {
        return df_experiment_side(topology,fluid,cell,wall,speed,continuous);
    } catch (const DfExperimentError& error) {
        std::vector<PreparationFailureCause> causes{{1,error.what()}};
        if (error.velocity_window) causes.push_back({1,"HX velocity outside application window"});
        throw PreparationError(1,"experimental calibration unavailable for active side "+
            std::string(side?"B":"A")+": "+error.what(),1,static_cast<std::uint32_t>(side),std::move(causes));
    }
}
template<class Input,class Inlet>
void validate_experiment_scope(const Input& input,const std::array<Inlet,2>& sides,
    std::uint32_t geometry_mode, ArrayView<const double> domain) {
    const auto& g=input.geometry;
    const auto scope=df_experiment_scope(static_cast<std::uint32_t>(g.topology),
        static_cast<std::uint32_t>(sides[0].fluid),static_cast<std::uint32_t>(sides[1].fluid),
        geometry_mode,g.delta_levelset==0.,g.cell_length_mm,g.wall_thickness_mm,domain);
    if (!(scope & TPMSHX_DF_EXPERIMENT_LAYOUT))
        throw std::invalid_argument(experimental_layout_error);
    for (std::size_t side=0;side<2;++side) if (sides[side].fluid!=Fluid::co2) {
        const auto selected=experiment_selection(input,sides[side],side,scope & TPMSHX_DF_HX_TRANSFER).first;
        if (!selected.scope) continue;
        if (sides[side].fluid==Fluid::sco2 || (scope & TPMSHX_DF_HX_TRANSFER)) {
            if (!(scope & TPMSHX_DF_HX_DOMAIN))
                throw PreparationError(1,experimental_domain_error(side),1,static_cast<std::uint32_t>(side));
        } else if (!(scope & TPMSHX_DF_SYMMETRIC)) {
            throw PreparationError(1,experimental_symmetry_error(side),1,static_cast<std::uint32_t>(side));
        }
    }
}
template<class Controls> void validate_controls(const Controls& controls,std::size_t nz=1) {
    if (controls.order<1 || controls.order>3)
        throw std::invalid_argument("Continuous field spline_order must be 1..3");
    if (!controls.nx || !controls.ny || !nz)
        throw std::invalid_argument("Continuous field needs >=1 controls per axis");
    for (double value:controls.decision_mm) if (!std::isfinite(value))
        throw std::invalid_argument("Continuous field x_decision must be a list of finite numbers");
    const std::array<std::array<double,2>,2> bounds{controls.cell_bounds_mm,controls.wall_bounds_mm};
    for (std::size_t i=0;i<2;++i) for (double value:bounds[i]) if (!std::isfinite(value))
        throw std::invalid_argument(std::string("Continuous field ")+(i?"t_bounds":"L_bounds")+
            " must be a list of finite numbers");
    for (std::size_t i=0;i<2;++i) {
        const auto& values=bounds[i];
        const double lower=i?df_data::df_t_nodes.front():df_data::df_L_nodes.front();
        const double upper=i?df_data::df_t_nodes.back():df_data::df_L_nodes.back();
        if (!(lower<=values[0] && values[0]<=values[1] && values[1]<=upper))
            throw std::invalid_argument(std::string("Continuous field ")+(i?"t_bounds":"L_bounds")+
                " must be ordered within ("+decimal(lower)+", "+decimal(upper)+") mm");
    }
    const auto columns=controls.symmetric_y?controls.ny/2+controls.ny%2:controls.ny;
    const auto half=count(count(controls.nx,columns),nz),expected=count(half,2);
    if (controls.decision_mm.size()!=expected)
        throw std::invalid_argument("Continuous field x_decision must contain "+std::to_string(expected)+" values");
    for (std::size_t i=0;i<expected;++i) {
        const auto& limits=bounds[i/half];const auto value=controls.decision_mm[i];
        if (!(limits[0]<=value && value<=limits[1]))
            throw std::invalid_argument("Continuous field control values must lie within their L/t bounds");
    }
}
template<class Input> void check_cfd_geometry(const Input& input) {
    const double cell=input.geometry.cell_length_mm,wall=input.geometry.wall_thickness_mm;
    if (cell<df_data::df_L_nodes.front() || df_data::df_L_nodes.back()<cell
        || wall<df_data::df_t_nodes.front() || df_data::df_t_nodes.back()<wall)
        throw std::invalid_argument(std::string("V2 geometry must lie inside the CFD grid: ")+df_data::case_geometry_limits);
}
template<class Inlet> void check_air_inlet(const Inlet& inlet,std::size_t side) {
    if (inlet.pressure_Pa>=data::air_max_pressure_pa)
        throw PreparationError(1,std::string("Air fluid ")+(side?"B":"A")+
            " inlet pressure must be < "+data::air_max_pressure_limit,1,static_cast<std::uint32_t>(side));
}
template<class Inlet> void check_sco2_inlet(const Inlet& inlet,std::size_t side) {
    const std::string prefix=std::string("sCO2 fluid ")+(side?"B":"A");
    if (!(data::sco2_temperature_range[0]<=inlet.temperature_K && inlet.temperature_K<=data::sco2_temperature_range[1]))
        throw PreparationError(1,prefix+" temperature must be "+data::sco2_temperature_limits,1,static_cast<std::uint32_t>(side));
    if (!(data::sco2_pressure_range[0]<=inlet.pressure_Pa && inlet.pressure_Pa<=data::sco2_pressure_range[1]))
        throw PreparationError(1,prefix+" pressure must be "+data::sco2_pressure_limits,1,static_cast<std::uint32_t>(side));
}
template<class Inlet>
double property(std::uint32_t quantity,const Inlet& inlet,
                const std::string& side,const std::string& stage,Records& records,
                const std::string& layout="scalar") {
    const auto temperature=inlet.temperature_K,pressure=inlet.pressure_Pa;
    if (inlet.fluid==Fluid::co2) return co2_pt({}, {&temperature,1},{&pressure,1},true).at(quantity);
    if (inlet.fluid==Fluid::sco2) {
        constexpr const char* keys[]{"D","V","L","C"};
        return sco2_pt(0,{keys[quantity]},{&temperature,1},{&pressure,1}).front();
    }
    const bool water=inlet.fluid==Fluid::water;
    constexpr std::array<Empirical,4> air{{Empirical::air_density,Empirical::air_viscosity,
                                         Empirical::air_conductivity,Empirical::air_cp}};
    const auto getter=water?static_cast<Empirical>(4+quantity):air[quantity];
    if (const auto range=empirical_range(getter);range.label)
        records.range({"property",range.label},side,stage,side=="unbound"?"source":layout,
            range.label,"T","K",range.bounds,temperature);
    const auto result=empirical(getter,operand(temperature),operand(pressure));
    records.floating(result.events);
    return result.values.front();
}
template<class Inlet> void check_co2_inlet(const Inlet& inlet,std::size_t side) {
    if (inlet.fluid!=Fluid::co2) return;
    try {co2_pt({}, {&inlet.temperature_K,1},{&inlet.pressure_Pa,1},true);}
    catch (const PropertyError& error) {
        const auto& value=error.failure;
        std::vector<PreparationFailureCause> causes{{1,error.what()}};
        if (error.cause_offset!=std::string::npos)
            causes.push_back({1,error.what()+error.cause_offset});
        PreparationError failure(error.status,"CO2 inlet "+std::string(side?"B":"A")+": "+error.what(),1,
                                 static_cast<std::uint32_t>(side),std::move(causes));
        failure.have_property=true;failure.property=failure_record(value);
        throw failure;
    }
}
template<class Input>
PreparationGeometryKey geometry_key(const Input& input) {
    return {input.geometry.topology,input.geometry.cell_length_mm,input.geometry.wall_thickness_mm};
}
template<class Input>
PreparationInletKey inlet_key(const Input& input,std::size_t side,bool nominal) {
    const auto& inlet=input.sides[side];
    PreparationInletKey key{geometry_key(input),inlet.fluid,inlet.velocity_m_s,inlet.temperature_K,
        inlet.pressure_Pa,{},co2_geometry(input)};
    if (nominal) key.sco2_nu=input.sco2_nu;
    return key;
}
template<class Input>
void check_co2_chi(const Input& input,const PreparationOptions& options) {
    if (co2_geometry(input)) require_valid_chi(options);
}

template<class Input>
geometry::MaterialGeometry material_geometry(const Input&,const PreparationOptions&);
template<class Input,class Inlet>
void preflight(const Input& input,const PreparationOptions& options,const std::array<Inlet,2>& sides,Records& records) {
    for (std::size_t i=0;i<2;++i) {
        const auto& inlet=sides[i];const std::string side=i?"B":"A";
        check_co2_inlet(inlet,i);
        const double rho=property(0,inlet,"unbound","unbound",records);
        const double mu=property(1,inlet,"unbound","unbound",records);
        const auto diameter=material_geometry(input,options).geometry.hydraulic_diameter;
        const double re=inlet_re(rho,inlet.velocity_m_s,diameter,mu,records).values.front();
        const auto& bounds=re_range(inlet.fluid);
        const auto fluid=std::string(fluid_name(inlet.fluid));
        records.range({"nu",fluid,topology_name(input.geometry.topology)},side,"inlet-preflight","scalar",
                      fluid+" inlet Nu","Re","-",bounds,re);
        std::vector<std::string> reasons;
        if (!(bounds[0]<=re && re<=bounds[1])) {
            reasons.push_back("Fluid "+side+": Re = "+fixed(re,0)+" outside "+fluid+" Nu window ["+
                fixed(bounds[0],0)+", "+fixed(bounds[1],0)+"] (u="+
                decimal(inlet.velocity_m_s)+" m/s, T="+decimal(inlet.temperature_K)+" K, P="+
                fixed(inlet.pressure_Pa,0)+" Pa, L="+decimal(input.geometry.cell_length_mm)+"mm, t="+
                decimal(input.geometry.wall_thickness_mm)+"mm).");
        }
        if (inlet.fluid==Fluid::co2) {
            const auto cp=property(3,inlet,"unbound","unbound",records);
            const auto conductivity=property(2,inlet,"unbound","unbound",records);
            const auto value=prandtl(operand(mu),operand(cp),operand(conductivity));
            records.floating(value.events);const double pr=value.values.front();
            records.range({"nu_pr","co2",topology_name(input.geometry.topology)},side,"inlet-preflight","scalar",
                          "CO2 inlet Nu","Pr","-",data::co2_nu_pr_range,pr);
            if (!(data::co2_nu_pr_range[0]<=pr && pr<=data::co2_nu_pr_range[1]))
                reasons.push_back("Fluid "+side+": Pr="+significant(pr,6)+" outside CO2 Nu window ["+
                                  significant(data::co2_nu_pr_range[0],6)+", "+significant(data::co2_nu_pr_range[1],6)+"].");
        }
        const auto nu_count=reasons.size();
        if (input.geometry.cell_length_mm<df_data::df_L_nodes.front()
            || input.geometry.cell_length_mm>df_data::df_L_nodes.back())
            reasons.push_back("V2 L_cell must be inside the "+significant(df_data::df_L_nodes.front(),6)+".."+significant(df_data::df_L_nodes.back(),6)+" mm CFD grid.");
        if (input.geometry.wall_thickness_mm<df_data::df_t_nodes.front()
            || input.geometry.wall_thickness_mm>df_data::df_t_nodes.back())
            reasons.push_back("V2 wall thickness must be inside the "+significant(df_data::df_t_nodes.front(),6)+".."+significant(df_data::df_t_nodes.back(),6)+" mm CFD grid.");
        if (!reasons.empty() && !options.allow_extrapolation) {
            std::string text;for (const auto& reason:reasons) {if(!text.empty())text+=" | ";text+=reason;}
            throw PreparationError(1,std::move(text),1,static_cast<std::uint32_t>(i));
        }
        for (const auto& reason:reasons)
            records.emit({PreparationEventKind::warning,"", "[surrogate extrap] "+reason});
        if (records.callbacks.observe_notice) for (std::size_t j=nu_count;j<reasons.size();++j)
            records.callbacks.observe_notice(records.callbacks.context,2,static_cast<std::uint32_t>(i),0.,reasons[j]);
        // The original per-side record keeps the first Nu reason.
        if (nu_count) {
            records.warning(reasons.front());
            if (records.callbacks.observe_notice)
                records.callbacks.observe_notice(records.callbacks.context,1,static_cast<std::uint32_t>(i),0.,reasons.front());
        }
    }
}

template<class Geometry>
PreparationInletCache cached_inlet(const PreparationInletKey& key, Geometry geometry, const PreparationCallbacks& callbacks,
                                  const std::string& side, const std::string& layout, std::uint32_t notice_side,
                                  bool standalone=false) {
    if (key.fluid==Fluid::air && key.pressure_Pa>=data::air_max_pressure_pa)
        throw PreparationError(1,std::string("Air inlet pressure must be < ")+data::air_max_pressure_limit,1,
                               standalone?2u:notice_side);
    if (auto saved=find_inlet(key)) return *saved;
    PreparationInletCache value;
    value.geometry=geometry();
    Records local{value.evidence,callbacks,{},{}};
    const InletPropertyQuery query{key,value.geometry.hydraulic_diameter,value.geometry.epsilon_a,key.fluid==Fluid::co2};
    const auto row=inlet_property_values(query,local,side,side=="unbound"?"unbound":"inlet",layout,standalone,notice_side);
    value.properties={row[0],row[1],row[2],row[3],row[4],row[5],row[6],row[7],row[8],row[9],row[10],row[11],0.};
    for (auto& range:value.evidence.ranges) {
        range.side=range.stage="unbound";
        range.layout="source";
    }
    value.evidence.warnings=std::move(local.plain_warnings);
    auto events=std::move(value.evidence.events);
    auto result=*publish_inlet(key,std::move(value));
    result.evidence.events=std::move(events);
    return result;
}

template<class Input,class Geometry>
PreparationInletCache stage_inlet(const Input& input,std::size_t index,const PreparationOptions& options,
        bool nominal,const std::string& side,const std::string& layout,Geometry geometry,Records& records) {
    auto result=cached_inlet(inlet_key(input,index,nominal),geometry,records.callbacks,
                             side,layout,static_cast<std::uint32_t>(index));
    const auto& model=input.geometry;
    result.properties.solid_conductivity_W_mK=geometry::solid_conductivity(
        geometry::calibration(model.topology).solid_tortuosity,result.geometry.epsilon,
        model.solid_conductivity_W_mK,options.chi_override);
    records.merge(result.evidence,side=="unbound"?"":side,layout);
    return result;
}

template<class Input,class Inlet>
DfPair drag_factors(const Input& input,const Inlet& inlet,std::size_t index,Records& records,
                   PreparationDragEvidence& evidence,bool continuous,const std::string& layout) {
    evidence.campaign=df_data::cfd_campaign;evidence.scope=df_data::cfd_scope;
    DfPair factors{1.,1.};
    const bool co2=inlet.fluid==Fluid::co2,experimental=!co2 && input.df_mode==1;
    if (co2) {
        factors=df_co2_factors();evidence.campaign=data::co2_application_version;
        evidence.scope="CO2-user-fixed";evidence.fluid="co2";
    } else if (experimental) {
        const auto selected=experiment_selection(input,inlet,index,continuous);
        evidence.selection=selected.first;factors=selected.second;
        auto& selection=*evidence.selection;
        const char* campaigns[]{"air-specimen-friction","water-air-hx-7-6",
                                df_data::hx_air_calibration[0][1],"sco2-hx-hot-ok-dp"};
        evidence.campaign=campaigns[selection.campaign];
        evidence.scope=selection.scope?"HX-effective":"core-calibrated";
        if (selection.scope) {
            const bool campaign_domain=campaign_domain_matches(input);
            const bool allow_transfer=inlet.fluid==Fluid::air || inlet.fluid==Fluid::water;
            const bool size_transfer=allow_transfer && !campaign_domain;
            const bool port_transfer=allow_transfer && !port_is_calibrated(input,inlet,campaign_domain);
            const bool geometry_transfer=(selection.flags & TPMSHX_DF_FLAG_GEOMETRY_TRANSFER)!=0;
            if (size_transfer) {
                selection.flags |= TPMSHX_DF_FLAG_SIZE_TRANSFER;
                evidence.size_transfer=true;
                evidence.transfer_flags.push_back("size transfer");
            }
            if (port_transfer) {
                selection.flags |= TPMSHX_DF_FLAG_PORT_TRANSFER;
                evidence.port_transfer=true;
                evidence.transfer_flags.push_back("unknown port transfer");
            }
            if (geometry_transfer) {
                const bool air=inlet.fluid==Fluid::air;
                evidence.geometry_extrapolation=true;
                evidence.geometry_application=air?"gyroid-air-geometry-transfer":"water-geometry-transfer";
                evidence.reference_geometry_mm=std::array<double,2>{df_data::hx_geometry_mm[0],df_data::hx_geometry_mm[1]};
                evidence.transfer_flags.push_back(air?df_data::gyroid_air_geometry_transfer:
                    "geometry transfer of drag calibration (water, single geometry source)");
            }
            if (continuous) {
                evidence.application_scope="Exploratory Gyroid air/water geometry transfer of frozen 7/0.6 HX factors; accuracy unvalidated";
                evidence.transfer_policy="frozen-hx-7-0.6-trend";
            } else if (size_transfer || port_transfer || geometry_transfer) {
                std::string scope_text;
                if (size_transfer || port_transfer)
                    scope_text="core drag only, no manifold loss, no physical validation at this size or port layout";
                if (geometry_transfer) {
                    if (!scope_text.empty()) scope_text+="; ";
                    scope_text+=evidence.transfer_flags.back();
                }
                evidence.application_scope=std::move(scope_text);
            } else {
                evidence.application_scope=df_data::hx_application_scope;
            }
            if (inlet.fluid==Fluid::air && input.geometry.topology==Topology::gyroid)
                for (const auto& item:df_data::hx_air_calibration) evidence.calibration.push_back({item[0],item[1]});
            const auto fluid=std::string(fluid_name(inlet.fluid));
            const auto topology=std::string(topology_name(input.geometry.topology));
            const auto label="[D-F extrap] "+fluid+"/"+topology+"; frozen sF; "+
                (continuous?"research transfer":(size_transfer||port_transfer||geometry_transfer?"calibrated drag transfer":"approved application"))+"; reference window ["+
                decimal(selection.application_u[0])+", "+decimal(selection.application_u[1])+"] m/s; "+evidence.application_scope;
            records.range({"df-experimental",fluid,topology},index?"B":"A","prepared-df",layout,label,
                "inlet u","m/s",{selection.runtime_u[0],selection.runtime_u[1]},inlet.velocity_m_s,
                {},false,{},df_data::hx_velocity_absolute_tolerance);
        }
    }
    return factors;
}

template<class Input> void model_evidence(const Input& input,PreparationEvidence& evidence,bool continuous=false) {
    for (std::size_t i=0;i<2;++i) {
        const auto co2=input.sides[i].fluid==Fluid::co2;
        evidence.models[i]={co2?"co2_fluid":"fluid",co2?data::co2_fluid_version:data::fluid_version,i?"B":"A"};
    }
    evidence.co2_geometry=co2_geometry(input);
    evidence.models[2]={evidence.co2_geometry?"co2_geometry":"geometry",
                       evidence.co2_geometry?data::co2_geometry_version:data::geometry_version,""};
    evidence.models[3]={"darcy_forchheimer",data::darcy_forchheimer_version,""};
    evidence.sco2_nu_model_version=input.sco2_nu.mode?"sco2-cfd-common-multiplier-v1":"sco2-cfd-smooth";
    evidence.sco2_nu_coefficients=data::nu_sco2;
    if (input.sco2_nu.mode && (input.sides[0].fluid==Fluid::sco2 || input.sides[1].fluid==Fluid::sco2)) {
        const auto& selected=input.sco2_nu;
        auto notice="sCO2 Nu experimental effective correction ["+selected.parameter_version+"]; source: "+selected.source+
            "; declared applicability: "+selected.applicability+
            ". This selection does not certify local Nu or whole-unit validation.";
        if (input.geometry.cell_length_mm!=df_data::hx_geometry_mm[0]
            || input.geometry.wall_thickness_mm!=df_data::hx_geometry_mm[1] || continuous)
            notice+=" Experimental geometry extrapolation beyond the uniform 7 mm / 0.6 mm specimen.";
        evidence.notices.push_back(std::move(notice));
    }
    if (evidence.co2_geometry) {
        evidence.co2_version=data::co2_model_version;evidence.co2_application_version=data::co2_application_version;
        evidence.co2_pressure_multiplier=df_data::co2_pressure_multiplier;evidence.co2_nu_multiplier=data::co2_nu_multiplier;
        evidence.co2_drag_factors=df_co2_factors();evidence.co2_re_range=data::co2_nu_re_range;evidence.co2_pr_range=data::co2_nu_pr_range;
        evidence.notices.push_back("CO2: single-phase HEOS; segment-2 constant-property CFD Nu. "
            "Fixed K=K0/2.5, cF=2.5*cF0, Nu=1.28*Nu_base, including its floor, "
            "on CO2 sides only. These user factors do not establish experimental "
            "accuracy for variable-property heat exchangers or geometry gradients.");
    }
}
template<class Input>
geometry::MaterialGeometry material_geometry(const Input& input,const PreparationOptions& options) {
    const auto& model=input.geometry;
    geometry::MaterialGeometry output{};
    const auto calibration=geometry::calibration(model.topology);
    const bool co2=co2_geometry(input);
    if (co2) {
        require_valid_chi(options);
        output=co2_table(model.topology).evaluate(
            model.cell_length_mm,model.wall_thickness_mm,model.solid_conductivity_W_mK,options.chi_override);
    } else {
        output.geometry=cached_geometry(model.topology,model.cell_length_mm,model.wall_thickness_mm,128);
        require_valid_chi(options);
        output.solid_conductivity=geometry::solid_conductivity(calibration.solid_tortuosity,
            output.geometry.epsilon,model.solid_conductivity_W_mK,options.chi_override);
    }
    return output;
}


template<bool RequireDepth2D, class Request, class Input>
std::array<std::optional<double>, 2> extract_flow_targets(const Request& request, Input& input) {
    input = request.input;
    if (request.explicit_targets) {
        if constexpr (RequireDepth2D) {
            if (!input.physical_depth_m || !std::isfinite(*input.physical_depth_m) || *input.physical_depth_m <= 0.)
                throw std::invalid_argument("2D total mass flow requires a positive physical Lz_m");
        }
        for (std::size_t i = 0; i < 2; ++i) {
            const auto target = (*request.explicit_targets)[i];
            if (!std::isfinite(target) || target <= 0.)
                throw std::invalid_argument("mass_flow_" + std::string(i ? "B" : "A") + "_kg_s must be finite and positive");
            input.sides[i].mass_flow_kg_s.reset();
        }
        return {(*request.explicit_targets)[0], (*request.explicit_targets)[1]};
    }
    return {input.sides[0].mass_flow_kg_s, input.sides[1].mass_flow_kg_s};
}

template<class Flow>
void assign_resolved_speeds(const std::array<std::optional<double>, 2>& targets, Flow& flow) {
    for (std::size_t i = 0; i < 2; ++i) {
        auto& inlet = flow.input.sides[i];
        if (targets[i]) {
            flow.speeds[i] = inlet_speed(*targets[i], flow.capacities[i]);
            inlet.velocity_m_s = flow.speeds[i];
        } else {
            flow.speeds[i] = inlet.velocity_m_s;
        }
    }
}

CaseScope flow_scope(const CaseInput2D& input);
std::array<InletInput2D, 2> validate(const CaseInput2D& input, CaseScope scope, bool static_only = false);
g::Port native_port(const PortInput2D& input);
PhysicalGrid2D physical_grid(const GridInput2D& input, const std::array<InletInput2D, 2>& sides, bool zoned = false);
void nominal_grid_steps(const CaseInput2D& input, Records& records);
void prepare_ports(const PhysicalGrid2D& grid, PreparedSide2D& side);
void record_grid(const CaseInput2D& input, const PhysicalGrid2D& grid, Records& records);
LocalGeometry2D local_geometry(const CaseInput2D& input, const PhysicalGrid2D& grid, const PreparationOptions& options, Records& records);
void prepare_thermal_sides(PreparedCase2D& output, const CaseInput2D& input);
PreparedCase2D prepare_case(const CaseInput2D& input, const PreparationOptions& options, const PreparationCallbacks& callbacks, CaseScope scope, const InletGeometry2D* inlet_geometry = nullptr);
void prepare_capacities(const CaseInput2D& input, const PhysicalGrid2D& grid, const std::array<PreparedSide2D, 2>& sides, double uniform_epsilon, const std::vector<double>* spatial_epsilon, Records& records, InletFlow2D& flow);
std::array<std::optional<double>, 2> flow_targets_2d(const InletFlowRequest2D& request, CaseInput2D& input);
void resolve_speeds_2d(const std::array<std::optional<double>, 2>& targets, InletFlow2D& flow, bool spatial = false);

}  // namespace tpmshx::preparation::case_detail
