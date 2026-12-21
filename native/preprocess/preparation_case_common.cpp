#include "preparation_case_internal.hpp"

namespace tpmshx::preparation {
PreparationError::PreparationError(int status,std::string message,std::uint32_t kind,
    std::uint32_t side,std::vector<PreparationFailureCause> causes)
    :std::runtime_error(std::move(message)),status(status),kind(kind),side(side),causes(std::move(causes)) {}

namespace case_detail {
std::string fixed(double value,int precision) {
    std::ostringstream stream;stream.imbue(std::locale::classic());
    stream<<std::fixed<<std::setprecision(precision)<<value;
    return stream.str();
}
bool is_diamond(Topology topology) {
    switch (topology) {
    case Topology::diamond: return true;
    case Topology::gyroid: return false;
    }
    throw std::invalid_argument("TPMS geometry supports Diamond and Gyroid only: "+
                                std::to_string(static_cast<int>(topology)));
}
const char* topology_name(Topology topology) {
    return is_diamond(topology) ? "Diamond" : "Gyroid";
}
const char* fluid_name(Fluid fluid) {
    switch (fluid) {
    case Fluid::air:return "air";
    case Fluid::water:return "water";
    case Fluid::sco2:return "sco2";
    case Fluid::co2:return "co2";
    }
    throw std::invalid_argument("native 2D preparation fluid must be air, water, sco2 or co2");
}
bool near_domain_length(double value,double target) {
    return std::isfinite(value)
        && std::abs(value-target)<=1e-9*std::max(std::abs(value),std::abs(target));
}
bool campaign_domain_matches(const CaseInput2D& input) {
    return input.geometry.delta_levelset==0.
        && near_domain_length(input.grid.length_m,df_data::hx_domain_m[0])
        && near_domain_length(input.grid.height_m,df_data::hx_domain_m[1]);
}
bool campaign_domain_matches(const CaseInput3D& input) {
    return input.geometry.delta_levelset==0.
        && near_domain_length(input.grid.lengths[0],df_data::hx_domain_m[0])
        && near_domain_length(input.grid.lengths[1],df_data::hx_domain_m[1])
        && near_domain_length(input.grid.lengths[2],df_data::hx_domain_m[2]);
}
bool port_window_calibrated(int direction, double cross, double in_c, double in_w,
                            double out_c, double out_w, bool campaign_domain) {
    const bool full = near_domain_length(in_w, cross) && near_domain_length(out_w, cross)
        && near_domain_length(in_c, 0.5 * cross) && near_domain_length(out_c, 0.5 * cross);
    if (full) return true;
    if (campaign_domain && (direction == 2 || direction == 3)) {
        const bool widths = near_domain_length(in_w, 0.042) && near_domain_length(out_w, 0.042);
        const bool stagger = (near_domain_length(in_c, 0.154) && near_domain_length(out_c, 0.028))
            || (near_domain_length(in_c, 0.028) && near_domain_length(out_c, 0.154));
        if (widths && stagger) return true;
    }
    return false;
}
bool port_is_calibrated(const CaseInput2D& input, const InletInput2D& inlet, bool campaign_domain) {
    const auto& p = inlet.port;
    const double cross = (p.direction == 0 || p.direction == 1) ? input.grid.height_m : input.grid.length_m;
    return port_window_calibrated(p.direction, cross, p.inlet_center_m, p.inlet_width_m,
                                  p.outlet_center_m, p.outlet_width_m, campaign_domain);
}
bool port_is_calibrated(const CaseInput3D& input, const InletInput3D& inlet, bool campaign_domain) {
    const auto& p = inlet.port;
    const double cross1 = (p.direction == 0 || p.direction == 1) ? input.grid.lengths[1] : input.grid.lengths[0];
    const double cross2 = p.direction < 4 ? input.grid.lengths[2] : input.grid.lengths[1];
    const auto full_axis2 = [&](const grid::End& end) {
        if (!end.center2 && !end.width2) return true;
        return end.center2 && end.width2
            && near_domain_length(*end.width2, cross2) && near_domain_length(*end.center2, 0.5 * cross2);
    };
    if (!full_axis2(p.ends[0]) || !full_axis2(p.ends[1])) return false;
    return port_window_calibrated(p.direction, cross1,
                                  p.ends[0].center.value_or(0.), p.ends[0].width.value_or(0.),
                                  p.ends[1].center.value_or(0.), p.ends[1].width.value_or(0.),
                                  campaign_domain);
}
std::size_t count(std::size_t nx,std::size_t ny) {
    if (ny && nx>std::numeric_limits<std::size_t>::max()/ny)
        throw std::invalid_argument("prepared 2D cell count overflows size_t");
    return nx*ny;
}
void positive(double value,const std::string& field) {
    if (!std::isfinite(value) || value<=0.)
        throw std::invalid_argument("ComputeConfig."+field+"="+decimal(value)+" — must be finite and > 0");
}

std::size_t first_cross_axis(int direction) {
    return direction == 0 || direction == 1 ? 1u : 0u;
}

std::optional<FullFace> full_face(double inlet_width, double outlet_width, double cross,
                                  const std::string& prefix) {
    if ((inlet_width <= 0.) != (outlet_width <= 0.))
        throw std::invalid_argument(prefix+".in_w and out_w must both be positive, or both be <= 0 for a full-face port");
    if (!std::isfinite(inlet_width) || !std::isfinite(outlet_width))
        throw std::invalid_argument("port width must be finite before full-face normalization");
    if (inlet_width > 0.) return std::nullopt;
    return FullFace{cross / 2., cross};
}

void check_sco2_geometry(bool discrete,double offset) {
    if (discrete && data::sco2_reject_discrete_zones) throw std::invalid_argument("sCO2 V2 does not support discrete zones");
    if (offset!=0. && data::sco2_reject_levelset_offset) throw std::invalid_argument("sCO2 V2 requires delta_levelset=0");
}
void check_co2_geometry(bool discrete,double offset) {
    if (discrete && data::co2_reject_discrete_zones) throw std::invalid_argument("CO2 does not support discrete zones");
    if (offset!=0. && data::co2_reject_levelset_offset) throw std::invalid_argument("CO2 requires symmetric delta_levelset=0 geometry");
}
g::Values unique(g::Values values) {
    std::stable_sort(values.begin(),values.end());
    values.erase(std::unique(values.begin(),values.end()),values.end());
    return values;
}
g::Values bounds(double length,const g::Values& points) {
    const auto keep=g::aligned_filter(length,points);
    g::Values output{0.,length};
    for (std::size_t i=0;i<points.size();++i) if (keep[i]) output.push_back(points[i]);
    return unique(std::move(output));
}
std::string sample_index(const PreparationRange& range,std::size_t index) {
    if (range.shape.empty()) return "()";
    std::vector<std::size_t> coordinates(range.shape.size());
    for (std::size_t axis=range.shape.size();axis-->0;) {
        coordinates[axis]=index%range.shape[axis];index/=range.shape[axis];
    }
    std::string text="(";
    for (std::size_t axis=0;axis<coordinates.size();++axis) {
        if (axis) text+=", ";text+=std::to_string(coordinates[axis]);
    }
    return text+(coordinates.size()==1?",)":")");
}
std::string range_warning(const PreparationRange& range) {
    const auto& sample=range.sample;
    if (!sample.low && !sample.high && !sample.nonfinite) return {};
    const auto extremum=[&](double value,std::size_t index) {
        return sample.have_finite?"("+decimal(value)+", "+sample_index(range,index)+")":"None";
    };
    std::string shape="scalar";
    if (!range.shape.empty()) {
        shape="array(";
        for (std::size_t i=0;i<range.shape.size();++i) {if(i)shape+=", ";shape+=std::to_string(range.shape[i]);}
        shape+=range.shape.size()==1?",)":")";
    }
    return range.label+": "+range.quantity+" source range "+(range.bounds_list?"[":"(")+decimal(range.bounds[0])+", "+decimal(range.bounds[1])+(range.bounds_list?"] ":") ")+
        range.unit+"; view="+range.source.front()+", side="+range.side+", stage="+range.stage+", layout="+range.layout+
        ", sample="+shape+"; finite extrema across observations: min="+extremum(sample.minimum,sample.minimum_index)+
        ", max="+extremum(sample.maximum,sample.maximum_index)+" (value, index); worst single snapshot: low="+
        std::to_string(sample.low)+", high="+std::to_string(sample.high)+", outside="+std::to_string(sample.low+sample.high)+
        "/"+std::to_string(sample.size)+" ("+fixed(100.*static_cast<double>(sample.low+sample.high)/
        static_cast<double>(sample.size),2)+"% of sampled values); peak nonfinite in one snapshot="+
        std::to_string(sample.nonfinite)+"/"+std::to_string(sample.size)+" (not classified inside range).";
}

PropertyInput operand(const double& value) {return {{&value,1}};}
const std::array<double,2>& re_range(Fluid fluid) {
    switch (fluid) {
    case Fluid::air:return data::air_nu_re_range;
    case Fluid::water:return data::water_nu_re_range;
    case Fluid::sco2:return data::sco2_nu_re_range;
    case Fluid::co2:return data::co2_nu_re_range;
    }
    throw std::invalid_argument("unknown preparation fluid");
}
PropertyResult inlet_re(double rho,double velocity,double diameter,double mu,Records& records) {
    auto result=reynolds(operand(rho),operand(velocity),operand(diameter),operand(mu));
    records.floating(result.events);return result;
}
void require_valid_chi(const PreparationOptions& options) {
    if (options.invalid_chi) throw PreparationError(1,"invalid chi selection",5);
}

InletQueryResult inlet_property_values(const InletPropertyQuery& query,Records& records,
    const std::string& side,const std::string& stage,const std::string& layout,bool raw_query,
    std::uint32_t notice_side) {
    const auto& input=query.inlet;
    if (input.fluid==Fluid::air && input.pressure_Pa>=data::air_max_pressure_pa)
        throw PreparationError(1,std::string("Air inlet pressure must be < ")+data::air_max_pressure_limit,1,
                               raw_query?2u:notice_side);
    const InletInput2D inlet{input.fluid,input.velocity_m_s,input.temperature_K,input.pressure_Pa,{}, {}};
    const auto validate_host=[&](std::uint32_t step) {
        if (raw_query && records.callbacks.validate_host_input)
            records.callbacks.validate_host_input(records.callbacks.context,4,step);
    };
    double diameter_mm=0.;
    if (raw_query) {
        validate_host(0);
        std::array<std::uint32_t,property_event_count> events{};PropertyArithmetic arithmetic(events);
        diameter_mm=arithmetic.multiply(query.hydraulic_diameter_m,1000.);
        records.floating(events);
        validate_host(1);
        if (input.fluid==Fluid::sco2 && input.sco2_nu) validate_nu(*input.sco2_nu);
    }
    InletQueryResult output{};
    constexpr std::array<std::uint32_t,4> quantities{1,2,0,3};
    for (std::size_t i=0;i<quantities.size();++i) {
        validate_host(static_cast<std::uint32_t>(2+i));
        const auto quantity=quantities[i];
        output[quantity]=property(quantity,inlet,side,stage,records,layout);
    }
    validate_host(6);
    auto result=reynolds(operand(output[0]),operand(input.velocity_m_s),
        operand(query.hydraulic_diameter_m),operand(output[1]));
    records.floating(result.events);output[5]=result.values.front();
    if (records.callbacks.observe_notice) {
        const auto& bounds=re_range(input.fluid);
        const auto message=bounds[0]<=output[5] && output[5]<=bounds[1]?std::string{}:
            std::string(topology_name(input.geometry.topology))+": Re = "+fixed(output[5],1)+
            " is outside the validated range ["+fixed(bounds[0],0)+", "+fixed(bounds[1],0)+
            "]. Correlation accuracy may be reduced.";
        records.callbacks.observe_notice(records.callbacks.context,0,notice_side,output[5],message);
    }
    result=prandtl(operand(output[1]),operand(output[3]),operand(output[2]));
    records.floating(result.events);output[4]=result.values.front();
    if (!raw_query) diameter_mm=query.hydraulic_diameter_m*1000.;
    validate_host(7);
    std::array<double,4> extrema{};
    const auto route=input.fluid==Fluid::air?NuRoute::air_direct:input.fluid==Fluid::water?NuRoute::water:
                     input.fluid==Fluid::sco2?NuRoute::sco2:NuRoute::co2;
    const auto co2=input.fluid==Fluid::co2;
    const auto cell=input.geometry.cell_length_mm;
    result=nu_inputs(route,operand(output[5]),operand(output[4]),operand(cell),operand(diameter_mm),{},extrema);
    records.floating(result.events);
    const double prepared_re=result.values.front(),pr=input.fluid==Fluid::air?data::pr_air:output[4];
    const auto label=input.fluid==Fluid::air?"[Nu extrap] ":input.fluid==Fluid::water?"[water Nu extrap] ":
                     input.fluid==Fluid::sco2?"[sCO2 Nu extrap] ":"[CO2 Nu extrap] ";
    records.range({"nu",fluid_name(input.fluid),topology_name(input.geometry.topology)},side,stage,layout,
        std::string(label)+topology_name(input.geometry.topology),"Re","-",re_range(input.fluid),output[5],{},false,extrema[0]);
    if (co2) records.range({"nu_pr","co2",topology_name(input.geometry.topology)},side,stage,layout,
        std::string(label)+topology_name(input.geometry.topology),"Pr","-",data::co2_nu_pr_range,output[4],{},true);
    const double alpha=input.fluid==Fluid::sco2 && input.sco2_nu && input.sco2_nu->mode?
        *input.sco2_nu->alpha[static_cast<std::size_t>(input.geometry.topology)]:1.;
    result=nusselt(route,input.geometry.topology,operand(prepared_re),operand(pr),
        operand(cell),operand(diameter_mm),alpha);
    records.floating(result.events);output[6]=result.values.front();
    result=surface_transfer(operand(output[6]),operand(output[2]),operand(query.hydraulic_diameter_m));
    records.floating(result.events);output[10]=result.values.front();
    validate_host(8);
    const auto drag=fixed_df(static_cast<std::uint32_t>(input.geometry.topology),cell,input.geometry.wall_thickness_mm);
    output[7]=drag.K;output[8]=drag.cF;
    if (query.exact_co2_drag) {
        const auto factors=df_co2_factors();
        output[7]=df_apply_scale({&drag.K,1},{&factors.K,1},false).front();
        output[8]=df_apply_scale({&drag.cF,1},{&factors.cF,1},false).front();
    }
    result=df_pressure_gradient(operand(output[0]),operand(output[1]),operand(input.velocity_m_s),
        operand(output[7]),operand(output[8]));
    records.floating(result.events);output[9]=result.values.front();
    validate_host(9);
    result=pore_conductivity(operand(query.epsilon_a),operand(output[2]));
    records.floating(result.events);output[11]=result.values.front();
    return output;
}

const geometry::Co2GeometryTable& co2_table(Topology topology) {
    static const std::array<geometry::Co2GeometryTable,2> tables{
        geometry::Co2GeometryTable::from_generated(Topology::diamond),
        geometry::Co2GeometryTable::from_generated(Topology::gyroid)};
    return tables.at(static_cast<std::size_t>(topology));
}
void finish_warnings(Records& records) {
    for (const auto item:records.warning_order) {
        const auto warning=item.first?range_warning(records.output.ranges[item.second]):records.plain_warnings[item.second];
        if (!warning.empty() && std::find(records.output.warnings.begin(),records.output.warnings.end(),warning)==records.output.warnings.end())
            records.output.warnings.push_back(warning);
    }
}

double control_midpoint(double length,Records* records,const char* source) {
    std::array<std::uint32_t,property_event_count> events{};PropertyArithmetic arithmetic(events,records!=nullptr);
    const auto value=arithmetic.divide(length,2.);
    if (records) records->floating(events,source);
    return value;
}
// This follows np.linspace(0, length, count) for float64 values.
std::vector<double> control_axis(std::size_t count,double length,Records* records) {
    if (count==1) return {control_midpoint(length,records)};
    const double divisor=static_cast<double>(count-1);
    std::array<std::uint32_t,property_event_count> events{};PropertyArithmetic arithmetic(events,records!=nullptr);
    const auto step=arithmetic.divide(length,divisor);
    if (records) records->floating(events,"control-axis-step");
    events.fill(0);
    std::vector<double> values(count);
    for (std::size_t i=0;i<count;++i) {
        const double index=static_cast<double>(i);
        PropertyArithmetic element(events,records!=nullptr);
        values[i]=step==0.?element.multiply(element.divide(index,divisor),length):element.multiply(index,step);
    }
    if (records) for (const auto event:events) if (event) {
        const auto operation=(event>>8)&255u;
        const auto source=step!=0.?"control-axis-multiply":
            operation==3?"control-axis-scale":"control-axis-divide";
        records->emit({PreparationEventKind::floating_point,"",source,event});
    }
    values.back()=length;
    return values;
}
void reject_per_cell_2d(const PreparationOptions& options) {
    if (options.per_cell_hx_transfer)
        throw std::invalid_argument("per_cell_hx_transfer is supported only for 3D continuous Gyroid air/water experimental cases");
    if (options.allow_nonuniform_cell_length || options.allow_coupled_lt_sensitivity)
        throw std::invalid_argument("allow_nonuniform_cell_length and allow_coupled_lt_sensitivity require per_cell_hx_transfer in 3D continuous Gyroid air/water experimental mode");
}

}  // namespace case_detail

using namespace case_detail;

InletQueryResult query_inlet_properties(const InletPropertyQuery& input,const PreparationCallbacks& callbacks) {
    FloatingEnvironment floating_environment;
    topology_name(input.inlet.geometry.topology);fluid_name(input.inlet.fluid);
    PreparationEvidence evidence;Records records{evidence,callbacks,{},{}};
    return inlet_property_values(input,records,"unbound","unbound","source",true);
}

PreparationInletCache query_cached_inlet(const PreparationInletKey& key,const PreparationCallbacks& callbacks) {
    FloatingEnvironment floating_environment;
    topology_name(key.geometry.topology);fluid_name(key.fluid);
    return cached_inlet(key,[&] {
        const auto& g=key.geometry;
        if (key.co2_geometry || key.fluid==Fluid::co2) {
            if (callbacks.validate_host_input) callbacks.validate_host_input(callbacks.context,4,10);
            return co2_table(g.topology).evaluate(g.cell_length_mm,g.wall_thickness_mm).geometry;
        }
        return cached_geometry(g.topology,g.cell_length_mm,g.wall_thickness_mm,128);
    },callbacks,"unbound","source",0,true);
}


PreparationRangeSample collect_range(ArrayView<const double> values,double lower,double upper) {
    FloatingEnvironment floating_environment;
    return detail::collect_range<PreparationRangeSample>(values.size,
        [&](std::size_t index) {return values[index];},lower,upper);
}

}  // namespace tpmshx::preparation
