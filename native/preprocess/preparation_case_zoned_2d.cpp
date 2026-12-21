#include "preparation_case_internal.hpp"

namespace tpmshx::preparation {
using namespace case_detail;

namespace {
void validate_zone_bounds(const ZonedInput2D& request) {
    if (request.kind>1 || request.axis>1)
        throw std::invalid_argument("native zoned preparation requires stripe/rectangle kind and x/y axis");
    if (request.kind==0) return;
    if (request.regions.empty()) throw std::invalid_argument("Enabled grid zones require non-empty grid cells");
    for (std::size_t i=0;i<request.regions.size();++i) for (std::size_t axis=0;axis<2;++axis) {
        const auto& values=request.regions[i].bounds;
        const auto start=values[2*axis],end=values[2*axis+1];
        if (!(std::isfinite(start) && std::isfinite(end) && !(start<0.) && start<end && !(1.<end)))
            throw std::invalid_argument("Zone grid cell "+std::to_string(i+1)+": "+(axis?"y":"x")+
                " coordinates must be finite and satisfy 0 <= start < end <= 1");
    }
}
bool exceeds_zone_tolerance(double value) {return 1e-9<std::abs(value);}
void sort_stripes(std::vector<ZoneRegion2D>& regions) {
    if (regions.empty()) throw std::invalid_argument("At least one zone is required");
    for (const auto& row:regions)
        if (!std::isfinite(row.bounds[0]) || !std::isfinite(row.bounds[1]))
            throw std::invalid_argument("Zone '"+row.name+"': endpoints must be finite");
    std::stable_sort(regions.begin(),regions.end(),[](const auto& a,const auto& b) {
        return a.bounds[0]<b.bounds[0];
    });
    if (exceeds_zone_tolerance(regions.front().bounds[0]))
        throw std::invalid_argument("First zone must start at 0, got "+decimal(regions.front().bounds[0]));
    if (exceeds_zone_tolerance(regions.back().bounds[1]-1.))
        throw std::invalid_argument("Last zone must end at 1.0, got "+decimal(regions.back().bounds[1]));
    for (std::size_t i=0;i+1<regions.size();++i)
        if (exceeds_zone_tolerance(regions[i].bounds[1]-regions[i+1].bounds[0]))
            throw std::invalid_argument("Gap/overlap between zone '"+regions[i].name+"' (end="+
                decimal(regions[i].bounds[1])+") and '"+regions[i+1].name+"' (start="+
                decimal(regions[i+1].bounds[0])+")");
    for (const auto& row:regions) {
        if (!(row.bounds[0]<row.bounds[1]))
            throw std::invalid_argument("Zone '"+row.name+"': end <= start");
        const double cell=row.cell_length_mm,wall=row.wall_thickness_mm;
        if (std::isnan(cell) || cell<1. || 20.<cell)
            throw std::invalid_argument("Zone '"+row.name+"': L_mm="+decimal(row.cell_length_mm)+" outside [1, 20]");
        if (std::isnan(wall) || wall<.1 || 2.<wall)
            throw std::invalid_argument("Zone '"+row.name+"': t_mm="+decimal(row.wall_thickness_mm)+" outside [0.1, 2.0]");
    }
}

SigmoidLUT2D sigmoid_lut_axes(std::size_t cell_nodes,std::size_t wall_nodes) {
    const auto axis=[](std::size_t count,double lower,double upper) {
        if (!count) return std::vector<double>{};
        if (count==1) return std::vector<double>{lower};
        auto values=control_axis(count,upper-lower);
        for (auto& value:values) value+=lower;
        values.back()=upper;return values;
    };
    SigmoidLUT2D output;
    output.cell_mm=axis(cell_nodes,df_data::df_L_nodes.front(),df_data::df_L_nodes.back());
    output.wall_mm=axis(wall_nodes,df_data::df_t_nodes.front(),df_data::df_t_nodes.back());
    return output;
}

struct ZonedCache {
    TableValue loaded_lut;

    geometry::MaterialGeometry material(const CaseInput2D& input,const PreparationOptions& options) {
        const auto& model=input.geometry;
        const std::array<double,3> key{model.cell_length_mm,model.wall_thickness_mm,static_cast<double>(model.topology)};
        try {
            return material_geometry(input,options);
        } catch (const geometry::ScalarGeometryError& error) {
            using Reason=geometry::ScalarGeometryReason;
            switch (error.reason) {
            case Reason::cell: throw std::invalid_argument(std::string(error.what())+", got "+decimal(key[0]));
            case Reason::wall: throw std::invalid_argument(std::string(error.what())+", got "+decimal(key[1]));
            case Reason::no_pore: throw std::invalid_argument(std::string(error.what())+" (t="+decimal(key[1])+"mm, L="+decimal(key[0])+"mm)");
            case Reason::degenerate: throw std::invalid_argument("Degenerate TPMS geometry: "+std::string(topology_name(model.topology))+
                " L="+decimal(key[0])+"mm t="+decimal(key[1])+"mm has no usable pore space. Reduce t or increase L.");
            }
            throw;
        }
    }
    PreparationInletCache properties(const CaseInput2D& input,std::size_t side,bool nominal,
                                    const PreparationOptions& options,Records& records) {
        return stage_inlet(input,side,options,nominal,nominal?(side?"B":"A"):"unbound",nominal?"scalar":"source",
            [&] {return material(input,options).geometry;},records);
    }
    const SigmoidLUT2D& lut(const ZonedInput2D& input) {
        if (!input.spatial_model || !input.spatial_model->load_default_lut) return input.sigmoid->lut;
        if (!loaded_lut) {
            const auto topology=input.input.geometry.topology;
            loaded_lut=default_sigmoid_table(topology,41,31,256);
        }
        return loaded_lut->lut;
    }
    void retain_lut(ZonedInput2D& input) const {
        if (loaded_lut && input.sigmoid) input.sigmoid->lut=loaded_lut->lut;
    }
};
CaseInput2D region_input(const CaseInput2D& input,const ZoneRegion2D& region,const ZonedInput2D& request) {
    auto result=input;result.geometry.cell_length_mm=region.cell_length_mm;
    result.geometry.wall_thickness_mm=region.wall_thickness_mm;
    if (request.spatial_model)
        result.geometry.solid_conductivity_W_mK=request.spatial_model->solid_conductivity_W_mK;
    return result;
}
PropertyResult sigmoid_air_property(Empirical getter,const InletInput2D& inlet,Records& records) {
    if (const auto range=empirical_range(getter);range.label)
        records.range({"property",range.label},"unbound","unbound","source",range.label,"T","K",
            range.bounds,inlet.temperature_K);
    auto result=empirical(getter,operand(inlet.temperature_K),operand(inlet.pressure_Pa));
    records.floating(result.events);return result;
}
std::array<double,6> sigmoid_boundaries(const SigmoidControls2D& controls,Records& records) {
    std::array<std::uint32_t,property_event_count> events{};PropertyArithmetic arithmetic(events);
    const double inlet=controls.inlet_transition,outlet=controls.outlet_transition;
    const auto dy_in=arithmetic.divide(inlet,3.),dy_out=arithmetic.divide(outlet,3.);
    std::array<double,6> result{{dy_in,arithmetic.multiply(2.,dy_in),inlet,arithmetic.subtract(1.,outlet),0.,0.}};
    const auto fourth=arithmetic.subtract(1.,outlet);
    result[4]=arithmetic.add(fourth,dy_out);
    const auto fifth=arithmetic.subtract(1.,outlet),twice_out=arithmetic.multiply(2.,dy_out);
    result[5]=arithmetic.add(fifth,twice_out);
    records.floating(events);return result;
}
void spatial_log(const PreparedZonedCase2D& output,const PhysicalGrid2D& grid,Records& records) {
    std::string message;
    if (output.kind==2) message="[ZONE] Continuous Sigmoid field ("+
        std::to_string(grid.nx)+"x"+std::to_string(grid.ny)+")";
    else if (output.kind) message="[ZONE] Grid "+std::to_string(output.regions.size())+" cells (discrete)";
    else message="[ZONE] "+std::to_string(output.regions.size())+" zones along "+(output.axis?"y":"x");
    records.emit({PreparationEventKind::log,logger,std::move(message)});
}
void sigmoid_geometry(PreparedZonedCase2D& output,const ZonedInput2D& request,const PhysicalGrid2D& grid,
                      bool physical,Records& records,const SigmoidLUT2D& lut) {
    auto& prepared=output.prepared;const auto& input=prepared.input;
    const auto& sigmoid=*request.sigmoid;const auto& controls=sigmoid.controls;
    if (controls.decision_mm.size()<36)
        throw std::invalid_argument("sigmoid controls require at least 36 interleaved L/t values");
    const auto x=g::sigmoid_centres(grid.nx,input.grid.length_m,physical?&grid.dx:nullptr);
    const auto y=g::sigmoid_centres(grid.ny,input.grid.height_m,physical?&grid.dy:nullptr);
    const auto cells=count(grid.nx,grid.ny);
    std::vector<double> xf(cells),yf(cells);
    for (std::size_t i=0;i<grid.nx;++i) for (std::size_t j=0;j<grid.ny;++j) {
        xf[i*grid.ny+j]=x[i];yf[i*grid.ny+j]=y[j];
    }
    for (std::size_t field=0;field<2;++field) {
        std::array<double,9> inlet_values,outlet_values;
        for (std::size_t i=0;i<9;++i) {
            inlet_values[i]=controls.decision_mm[2*i+field];
            outlet_values[i]=controls.decision_mm[18+2*i+field];
        }
        const double uniform=field?input.geometry.wall_thickness_mm:input.geometry.cell_length_mm;
        const auto boundaries=sigmoid_boundaries(controls,records);
        auto sampled=fields::sigmoid_field(xf.data(),yf.data(),cells,
            inlet_values,outlet_values,uniform,boundaries,.05,.02);
        auto& values=field?prepared.wall_thickness:prepared.cell_length;
        values=std::move(sampled.values);
    }
    const std::array<double,2> cell_limits{{df_data::df_L_nodes.front(),df_data::df_L_nodes.back()}};
    const std::array<double,2> wall_limits{{df_data::df_t_nodes.front(),df_data::df_t_nodes.back()}};
    const bool allow=request.spatial_model?request.spatial_model->allow_geometry_extrapolation:prepared.options.allow_extrapolation;
    if (!allow) {
        prepared.cell_length=fields::clip_values(prepared.cell_length.data(),cells,
            cell_limits[0],cell_limits[1]).values;
        prepared.wall_thickness=fields::clip_values(prepared.wall_thickness.data(),cells,
            wall_limits[0],wall_limits[1]).values;
    } else {
        const auto extrema=[](const std::vector<double>& values) {
            if (std::any_of(values.begin(),values.end(),[](double value){return std::isnan(value);}))
                return std::array<double,2>{{NAN,NAN}};
            const auto pair=std::minmax_element(values.begin(),values.end());
            return std::array<double,2>{{*pair.first,*pair.second}};
        };
        const auto lengths=extrema(prepared.cell_length),walls=extrema(prepared.wall_thickness);
        if (lengths[0]<cell_limits[0] || lengths[1]>cell_limits[1] || walls[0]<wall_limits[0] || walls[1]>wall_limits[1])
            records.emit({PreparationEventKind::warning,"","[geometry extrap] L=["+fixed(lengths[0],2)+","+
                fixed(lengths[1],2)+"]mm t=["+fixed(walls[0],3)+","+fixed(walls[1],3)+"]mm outside fit L("+
                decimal(cell_limits[0])+", "+decimal(cell_limits[1])+") / t("+decimal(wall_limits[0])+", "+
                decimal(wall_limits[1])+"); geometry LUT extrapolated."});
    }
    if (lut.area_density.size()!=lut.porosity.size()) throw std::invalid_argument("incorrect LUT extent or path");
    const auto sampled=fields::sample_lut({lut.cell_mm.data(),lut.wall_mm.data(),lut.porosity.data(),lut.area_density.data(),
        lut.cell_mm.size(),lut.wall_mm.size(),lut.porosity.size(),lut.porosity_fast,lut.area_fast},
        prepared.cell_length.data(),prepared.wall_thickness.data(),cells);
    output.zone_id.assign(cells,0);prepared.total_porosity.resize(cells);prepared.solid_conductivity.resize(cells);
    prepared.hydraulic_radius.resize(cells);prepared.area_density.resize(cells);prepared.hydraulic_diameter.resize(cells);
    output.design_area_density.resize(cells);
    for (std::size_t i=0;i<cells;++i) {
        const auto value=geometry::lut_geometry(geometry::calibration(input.geometry.topology).solid_tortuosity,
            sampled[0][i],sampled[1][i],input.geometry.solid_conductivity_W_mK,prepared.options.chi_override);
        prepared.total_porosity[i]=value.material.geometry.epsilon;
        prepared.solid_conductivity[i]=value.material.solid_conductivity;
        prepared.hydraulic_radius[i]=value.hydraulic_radius;
        prepared.area_density[i]=output.design_area_density[i]=value.material.geometry.area_density;
        prepared.hydraulic_diameter[i]=value.hydraulic_radius*2.;
    }
}
void sigmoid_properties(PreparedZonedCase2D& output,const PhysicalGrid2D& grid,Records& records) {
    auto& prepared=output.prepared;const auto& input=prepared.input;const auto cells=count(grid.nx,grid.ny);
    std::vector<double> pore_porosity(cells),diameter_mm(cells);
    for (std::size_t i=0;i<cells;++i) {
        pore_porosity[i]=prepared.total_porosity[i]*.5;
        diameter_mm[i]=prepared.hydraulic_diameter[i]*1000.;
    }
    const auto field=[](const std::vector<double>& values) {return PropertyInput{{values.data(),values.size()}};};
    std::array<PropertyResult,2> conductivity,viscosity,density,re,nu;
    for (std::size_t i=0;i<2;++i) {
        const auto& inlet=input.sides[i];
        conductivity[i]=sigmoid_air_property(Empirical::air_conductivity,inlet,records);
        viscosity[i]=sigmoid_air_property(Empirical::air_viscosity,inlet,records);
        density[i]=sigmoid_air_property(Empirical::air_density,inlet,records);
    }
    const auto broadcast=[&](PropertyResult& value) {
        value.values.resize(cells,value.values.front());
        return PropertyInput{{value.values.data(),cells}};
    };
    for (std::size_t i=0;i<2;++i) {
        const std::vector<double> speeds(cells,input.sides[i].velocity_m_s);
        const auto rho=broadcast(density[i]),mu=broadcast(viscosity[i]);
        re[i]=reynolds(rho,field(speeds),field(prepared.hydraulic_diameter),mu);
        records.floating(re[i].events);
        re[i].values=fields::clip_values(re[i].values.data(),cells,10.,INFINITY).values;
    }
    const std::vector<double> floors(cells,10.),prandtl_values(cells,data::pr_air);
    for (std::size_t i=0;i<2;++i) {
        std::array<double,4> extrema{};
        auto values=nu_inputs(NuRoute::air_vector,field(re[i].values),{}, {}, {},field(floors),extrema);
        records.floating(values.events);
        records.range({"nu","air",topology_name(input.geometry.topology)},"unbound","unbound","source",
            "[Nu extrap] "+std::string(topology_name(input.geometry.topology)),"Re","-",data::air_nu_re_range,
            re[i].values,{grid.nx,grid.ny});
        nu[i]=nusselt(NuRoute::air_vector,input.geometry.topology,field(values.values),field(prandtl_values),
            field(prepared.cell_length),field(diameter_mm),1.);
        records.floating(nu[i].events);
    }
    for (std::size_t i=0;i<2;++i) {
        const auto conductivity_field=broadcast(conductivity[i]);
        auto transfer=inlet_transfer(field(nu[i].values),conductivity_field,
            field(prepared.hydraulic_diameter),field(prepared.area_density),field(pore_porosity));
        for (const auto& value:transfer) records.floating(value.events);
        output.volumetric_transfer[i]=std::move(transfer[1].values);
        prepared.fluid_conductivity[i]=std::move(transfer[2].values);
    }
    spatial_log(output,grid,records);
}
void take_spatial_geometry(PreparedZonedCase2D& output,PreparedZonedCase2D& geometry) {
    auto& target=output.prepared;auto& source=geometry.prepared;
    for (auto member:{&PreparedCase2D::cell_length,&PreparedCase2D::wall_thickness,
                     &PreparedCase2D::total_porosity,&PreparedCase2D::solid_conductivity,
                     &PreparedCase2D::hydraulic_radius,&PreparedCase2D::area_density,&PreparedCase2D::hydraulic_diameter})
        (target.*member).swap(source.*member);
    output.zone_id.swap(geometry.zone_id);output.design_area_density.swap(geometry.design_area_density);
}
void sigmoid_fields(PreparedZonedCase2D& output,const ZonedInput2D& request,const PhysicalGrid2D& grid,
                    bool physical,Records& records,ZonedCache& cache,PreparedZonedCase2D* retained=nullptr) {
    if (retained) {
        take_spatial_geometry(output,*retained);
        for (const auto& event:retained->prepared.evidence.events) records.emit(event);
    } else sigmoid_geometry(output,request,grid,physical,records,cache.lut(request));
    sigmoid_properties(output,grid,records);
}
void zoned_geometry(PreparedZonedCase2D& output,const ZonedInput2D& request,const PhysicalGrid2D& grid,
                    bool physical,ZonedCache& cache,bool assign_first=false) {
    auto& prepared=output.prepared;const auto& input=prepared.input;
    std::vector<zones::Bounds> bounds;bounds.reserve(output.regions.size());
    for (const auto& zone:output.regions) bounds.push_back(zone.region.bounds);
    if (!assign_first) for (auto& zone:output.regions)
        zone.geometry=cache.material(region_input(input,zone.region,request),prepared.options);
    output.zone_id=zones::assign(request.kind,grid.nx,grid.ny,static_cast<int>(request.axis),
        request.axis?input.grid.height_m:input.grid.length_m,bounds,
        physical?&grid.dx:nullptr,physical?&grid.dy:nullptr);
    if (assign_first) for (auto& zone:output.regions)
        zone.geometry=cache.material(region_input(input,zone.region,request),prepared.options);
    const auto cells=count(grid.nx,grid.ny);
    prepared.cell_length.resize(cells);prepared.wall_thickness.resize(cells);prepared.total_porosity.resize(cells);
    prepared.solid_conductivity.resize(cells);prepared.hydraulic_radius.resize(cells);prepared.area_density.resize(cells);
    prepared.hydraulic_diameter.resize(cells);output.design_area_density.resize(cells);
    for (std::size_t i=0;i<cells;++i) {
        const auto index=static_cast<std::size_t>(output.zone_id[i]);const auto& zone=output.regions[index];
        const auto& geometry=zone.geometry.geometry;
        prepared.cell_length[i]=zone.region.cell_length_mm;prepared.wall_thickness[i]=zone.region.wall_thickness_mm;
        prepared.total_porosity[i]=geometry.epsilon;prepared.solid_conductivity[i]=zone.geometry.solid_conductivity;
        prepared.hydraulic_radius[i]=geometry::hydraulic_radius(geometry.hydraulic_diameter);
        prepared.area_density[i]=geometry.area_density;output.design_area_density[i]=geometry.area_density;
        prepared.hydraulic_diameter[i]=geometry.hydraulic_diameter;
    }
}
void zoned_fields(PreparedZonedCase2D& output,const ZonedInput2D& request,const PhysicalGrid2D& grid,
                  bool physical,ZonedCache& cache,Records& records,PreparedZonedCase2D* retained=nullptr) {
    auto& prepared=output.prepared;const auto& input=prepared.input;
    // Each zone computes A then B before the geometry-only scatter.
    for (auto current=output.regions.begin();current!=output.regions.end();++current) {
        auto& zone=*current;
        const auto previous=request.kind?std::find_if(output.regions.begin(),current,[&](const auto& item) {
            return item.region.cell_length_mm==zone.region.cell_length_mm
                && item.region.wall_thickness_mm==zone.region.wall_thickness_mm;
        }):current;
        if (previous!=current) {
            zone.properties=previous->properties;zone.property_geometry=previous->property_geometry;continue;
        }
        const auto probe=region_input(input,zone.region,request);
        for (std::size_t side=0;side<2;++side) {
            const auto cached=cache.properties(probe,side,false,prepared.options,records);
            zone.properties[side]=cached.properties;zone.property_geometry[side]=cached.geometry;
        }
    }
    if (retained) {
        for (auto& zone:output.regions) zone.geometry=cache.material(region_input(input,zone.region,request),prepared.options);
        take_spatial_geometry(output,*retained);
    } else zoned_geometry(output,request,grid,physical,cache);
    std::array<std::vector<double>,2> transfer;
    for (std::size_t side=0;side<2;++side) for (const auto& zone:output.regions) {
        const auto result=volumetric_transfer(operand(zone.properties[side].surface_transfer_W_m2K),
            operand(zone.property_geometry[side].area_density));
        records.floating(result.events);transfer[side].push_back(result.values.front());
    }
    const auto cells=count(grid.nx,grid.ny);
    for (std::size_t side=0;side<2;++side) {
        prepared.fluid_conductivity[side].resize(cells);output.volumetric_transfer[side].resize(cells);
        for (std::size_t i=0;i<cells;++i) {
            const auto index=static_cast<std::size_t>(output.zone_id[i]);
            prepared.fluid_conductivity[side][i]=output.regions[index].properties[side].fluid_conductivity_W_mK;
            output.volumetric_transfer[side][i]=transfer[side][index];
        }
    }
    spatial_log(output,grid,records);
    for (auto* field:{&prepared.fluid_conductivity[0],&prepared.fluid_conductivity[1],&prepared.solid_conductivity,
                     &output.volumetric_transfer[0],&output.volumetric_transfer[1],&prepared.total_porosity}) {
        if (retained && (field==&prepared.solid_conductivity || field==&prepared.total_porosity)) continue;
        *field=zones::gaussian_sigma2(*field,grid.nx,grid.ny);
    }
}

void validate_zoned_request(const ZonedInput2D& request) {
    validate_zone_bounds(request);
    if (request.spatial_model) positive(request.spatial_model->solid_conductivity_W_mK,"spatial.solid_conductivity_W_mK");
    if (request.sigmoid && request.kind!=1)
        throw std::invalid_argument("sigmoid preparation requires grid zones");
    if (request.input.geometry_mode!=2 || request.input.continuous)
        throw std::invalid_argument("native zoned preparation requires geometry_mode=2 and raw regions");

}
void require_spatial_air(const CaseInput2D& input) {
    if (input.sides[0].fluid==Fluid::air && input.sides[1].fluid==Fluid::air) return;
    throw PreparationError(1,std::string("Zoned 2D compute supports air only (fluid_A='")+fluid_name(input.sides[0].fluid)+
        "', fluid_B='"+fluid_name(input.sides[1].fluid)+"'); the zone property builders would silently use "
        "air properties for a non-air side. Disable zones or run a uniform (non-zoned) case for water.",4);
}
PreparedZonedCase2D spatial_output(const ZonedInput2D& request,const CaseInput2D& input,
                                  const PreparationOptions& options) {
    PreparedZonedCase2D output;output.prepared.input=input;output.prepared.input.geometry_mode=2;
    output.prepared.options=options;output.kind=request.sigmoid?2:request.kind;output.axis=request.axis;
    if (request.sigmoid) output.sigmoid=request.sigmoid->controls;
    return output;
}
void spatial_regions(PreparedZonedCase2D& output,const ZonedInput2D& request) {
    auto regions=request.regions;if (!request.kind) sort_stripes(regions);
    if (!request.sigmoid) for (const auto& region:regions) output.regions.push_back({region,{},{},{}});
}
SpatialPrefix zoned_prefix(const ZonedInput2D& request,const PreparationOptions& options,
                                     const PreparationCallbacks& callbacks,ZonedCache& cache,bool resolved_mass) {
    FloatingEnvironment floating_environment;
    validate_zoned_request(request);
    auto input=request.input;input.geometry_mode=0;validate_nu(input.sco2_nu);
    const auto inlets=validate(input,input.offset_scope?CaseScope::offset_v10:resolved_mass?CaseScope::uniform_mass_v3:CaseScope::air_cfd_v1);input.sides=inlets;
    if (input.offset_scope && input.df_mode)
        throw std::invalid_argument(experimental_layout_error);
    SpatialPrefix prefix;
    prefix.output=spatial_output(request,input,options);
    auto& prepared=prefix.output.prepared;
    Records records{prepared.evidence,callbacks,{},{}};
    nominal_grid_steps(input,records);
    check_co2_chi(input,options);
    prepared.uniform_geometry=cache.material(input,options);
    preflight(input,options,inlets,records);
    if (input.offset_scope) require_spatial_air(input);
    if (callbacks.validate_host_input) callbacks.validate_host_input(callbacks.context,4,2);
    spatial_regions(prefix.output,request);
    prefix.warning_order=std::move(records.warning_order);
    prefix.plain_warnings=std::move(records.plain_warnings);
    return prefix;
}
PreparedZonedCase2D finish_zoned_case(const ZonedInput2D& request,SpatialPrefix prefix,
        const PreparationCallbacks& callbacks,ZonedCache& cache,PreparedZonedCase2D* retained=nullptr) {
    FloatingEnvironment floating_environment;
    auto output=std::move(prefix.output);
    auto& prepared=output.prepared;
    auto input=prepared.input;input.geometry_mode=0;
    const auto& options=prepared.options;
    const auto& inlets=input.sides;
    Records records{prepared.evidence,callbacks,std::move(prefix.warning_order),std::move(prefix.plain_warnings)};
    PhysicalGrid2D requested;requested.nx=input.grid.requested_nx;requested.ny=input.grid.requested_ny;
    if (request.sigmoid) sigmoid_fields(output,request,requested,false,records,cache);
    else zoned_fields(output,request,requested,false,cache,records);
    if (retained) prepared.grid=std::move(retained->prepared.grid);
    else {
        if (callbacks.validate_grid) callbacks.validate_grid(callbacks.context);
        prepared.grid=physical_grid(input.grid,inlets,true);record_grid(input,prepared.grid,records);
    }
    if (request.sigmoid) sigmoid_fields(output,request,prepared.grid,true,records,cache,retained);
    else zoned_fields(output,request,prepared.grid,true,cache,records,retained);
    output.design_pore_porosity=prepared.total_porosity;
    for (auto& value:output.design_pore_porosity) value*=.5;
    const auto topology=static_cast<std::uint32_t>(input.geometry.topology);
    const auto base=fixed_df(topology,input.geometry.cell_length_mm,input.geometry.wall_thickness_mm);
    const auto& grid=prepared.grid;
    for (std::size_t i=0;i<2;++i) {
        auto& side=prepared.sides[i];side.inlet=inlets[i];prepare_ports(grid,side);
        const auto rows=df_project_rows(grid.nx,grid.ny,{prepared.cell_length.data(),prepared.cell_length.size()},
            {prepared.wall_thickness.data(),prepared.wall_thickness.size()},false,false,
            static_cast<std::uint32_t>(side.inlet.port.direction),side.stream_widths.size(),
            {grid.dx.data(),grid.dx.size()},{grid.dy.data(),grid.dy.size()},
            {side.stream_widths.data(),side.stream_widths.size()});
        for (std::size_t j=0;j<rows.lengths.size();++j) {
            auto probe=input;probe.geometry.cell_length_mm=rows.lengths[j];probe.geometry.wall_thickness_mm=rows.walls[j];
            cache.material(probe,options);
        }
        const auto drag=fixed_df_batch(topology,{rows.lengths.data(),rows.lengths.size()},{rows.walls.data(),rows.walls.size()});
        side.seed_permeability_m2=base.K;side.seed_forchheimer_per_m=base.cF;
        for (const auto value:drag) {side.row_permeability.push_back(value.K);side.row_forchheimer.push_back(value.cF);}
        auto& evidence=side.drag_evidence;evidence.campaign=df_data::cfd_campaign;evidence.scope=df_data::cfd_scope;
        evidence.base_permeability=evidence.applied_permeability=df_summary(
            {side.row_permeability.data(),side.row_permeability.size()},side.row_permeability.size()==1);
        evidence.base_forchheimer=evidence.applied_forchheimer=df_summary(
            {side.row_forchheimer.data(),side.row_forchheimer.size()},side.row_forchheimer.size()==1);
    }
    // Thermal geometry recomputes float64 fields; design smoothing stays separate.
    cache.material(input,options);
    const auto thermal=geometry::standard_material_geometry_batch(*geometry_index(input.geometry.topology,128),
        geometry::calibration(input.geometry.topology),{prepared.cell_length.data(),prepared.cell_length.size()},
        {prepared.wall_thickness.data(),prepared.wall_thickness.size()},input.geometry.solid_conductivity_W_mK,options.chi_override);
    for (std::size_t i=0;i<thermal.size();++i) {
        output.thermal_porosity.push_back(thermal[i].geometry.epsilon);
        prepared.area_density[i]=thermal[i].geometry.area_density;
        prepared.hydraulic_diameter[i]=thermal[i].geometry.hydraulic_diameter;
    }
    prepare_thermal_sides(prepared,input);
    for (std::size_t i=0;i<2;++i) {
        const auto cached=cache.properties(input,i,true,options,records);
        prepared.sides[i].property_geometry=cached.geometry;
        prepared.sides[i].properties=cached.properties;
    }
    prepared.uniform_geometry=cache.material(input,options);
    prepared.hydraulic_radius_m=geometry::hydraulic_radius(prepared.uniform_geometry.geometry.hydraulic_diameter);
    prepared.cell_length_m=input.geometry.cell_length_mm*1e-3;
    prepared.wall_thickness_m=input.geometry.wall_thickness_mm*1e-3;
    for (auto& value:prepared.cell_length) value*=1e-3;
    for (auto& value:prepared.wall_thickness) value*=1e-3;
    model_evidence(input,prepared.evidence);
    const std::vector<std::size_t> shape{grid.nx,grid.ny};
    for (std::size_t field=0;field<2;++field) {
        auto values=field?prepared.wall_thickness:prepared.cell_length;for(auto& value:values)value*=1e3;
        records.range({"geometry",field?"t_field_m":"L_field_m"},"shared","prepared-geometry","physical-cell",
            "fixed geometry domain",field?"wall thickness":"cell length","mm",
            field?std::array<double,2>{df_data::df_t_nodes.front(),df_data::df_t_nodes.back()}:
                  std::array<double,2>{df_data::df_L_nodes.front(),df_data::df_L_nodes.back()},values,shape);
    }
    finish_warnings(records);return output;
}


InletFlowRequest2D spatial_flow_request(const ZonedFlowRequest2D& source) {
    InletFlowRequest2D output{source.input.input,source.explicit_targets};
    output.input.geometry_mode=0;return output;
}
SpatialPrefix spatial_inlet_prefix(const ZonedInput2D& request,
    const PreparationOptions& options,const PreparationCallbacks& callbacks,ZonedCache& cache,InletFlow2D& flow) {
    validate_zoned_request(request);
    auto input=request.input;input.geometry_mode=0;
    const auto inlets=validate(input,CaseScope::uniform_mass_v3,true);input.sides=inlets;
    if (input.df_mode && !request.spatial_model)
        throw std::invalid_argument("native 2D preparation currently requires df_mode='cfd_smooth'");
    if (!input.offset_scope) for (const auto& side:inlets) if (side.fluid!=Fluid::air)
        throw std::invalid_argument("native 2D preparation currently supports air/air only");
    Records records{flow.evidence,callbacks,{},{}};nominal_grid_steps(input,records);
    SpatialPrefix prefix;
    prefix.output=spatial_output(request,input,options);
    auto& prepared=prefix.output.prepared;
    check_co2_chi(input,options);
    prepared.uniform_geometry=cache.material(input,options);
    if (callbacks.validate_grid) callbacks.validate_grid(callbacks.context);
    prepared.grid=physical_grid(input.grid,inlets,true);record_grid(input,prepared.grid,records);
    if (input.offset_scope) require_spatial_air(input);
    if (callbacks.validate_host_input) callbacks.validate_host_input(callbacks.context,4,2);
    spatial_regions(prefix.output,request);
    prefix.warning_order=std::move(records.warning_order);
    prefix.plain_warnings=std::move(records.plain_warnings);
    return prefix;
}
PreparedZonedCase2D finish_spatial_inlet(const ZonedInput2D& request,SpatialPrefix prefix,
    const PreparationCallbacks& callbacks,ZonedCache& cache,InletFlow2D& flow) {
    auto output=std::move(prefix.output);
    auto& prepared=output.prepared;
    auto input=prepared.input;input.geometry_mode=0;
    const auto& inlets=input.sides;
    Records records{flow.evidence,callbacks,std::move(prefix.warning_order),std::move(prefix.plain_warnings)};
    Records geometry_records{prepared.evidence,callbacks,{},{}};
    if (request.sigmoid) sigmoid_geometry(output,request,prepared.grid,true,geometry_records,cache.lut(request));
    else zoned_geometry(output,request,prepared.grid,true,cache,true);
    records.merge(prepared.evidence);
    spatial_log(output,prepared.grid,records);
    if (!request.sigmoid) for (auto* field:{&prepared.solid_conductivity,&prepared.total_porosity})
        *field=zones::gaussian_sigma2(*field,prepared.grid.nx,prepared.grid.ny);
    for (std::size_t i=0;i<2;++i) {prepared.sides[i].inlet=inlets[i];prepare_ports(prepared.grid,prepared.sides[i]);}
    prepare_capacities(input,prepared.grid,prepared.sides,prepared.uniform_geometry.geometry.epsilon,
        &prepared.total_porosity,records,flow);
    finish_warnings(records);return output;
}
void resolved_spatial_input(ZonedInletFlow2D& output) {
    output.flow.input.geometry_mode=2;output.input.input=output.flow.input;
}

}  // namespace

TableValue default_sigmoid_table(Topology topology,std::size_t cell_nodes,std::size_t wall_nodes,std::size_t resolution) {
    FloatingEnvironment floating_environment;
    count(cell_nodes,wall_nodes);
    auto axes=sigmoid_lut_axes(cell_nodes,wall_nodes);
    if (auto hit=find_table(topology,resolution,axes)) return hit;
    return publish_table(topology,resolution,build_sigmoid_table(topology,std::move(axes),resolution));
}

SigmoidLUT2D build_sigmoid_table(Topology topology,SigmoidLUT2D output,std::size_t resolution) {
    FloatingEnvironment floating_environment;
    const auto cells=count(output.cell_mm.size(),output.wall_mm.size());
    output.porosity.reserve(cells);output.area_density.reserve(cells);
    const auto index=geometry::PhiIndex::from_topology(topology,resolution);
    const auto model=geometry::calibration(topology);
    for (const auto cell:output.cell_mm) for (const auto wall:output.wall_mm) {
        const auto value=geometry::raw_geometry(index,model,cell,wall);
        output.porosity.push_back(value.epsilon);output.area_density.push_back(value.area_density);
    }
    return output;
}


PreparedZonedCase2D prepare_zoned_case_2d(const ZonedInput2D& input,const PreparationOptions& options,
    const PreparationCallbacks& callbacks) {
    reject_per_cell_2d(options);
    ZonedCache cache;
    auto prefix=zoned_prefix(input,options,callbacks,cache,false);
    return finish_zoned_case(input,std::move(prefix),callbacks,cache);
}

ZonedPreparation start_zoned(const ZonedFlowRequest2D& request,ZonedOperation operation,
    const PreparationOptions& options,const PreparationCallbacks& callbacks,bool defer_missing_table) {
    reject_per_cell_2d(options);
    FloatingEnvironment floating_environment;
    ZonedPreparation state{};
    state.operation=operation;state.options=options;state.flow.input=request.input;
    if (operation==ZonedOperation::capacities) {
        state.flow.flow.input=request.input.input;
        state.physical_grid=true;
    } else {
        state.targets=flow_targets_2d(spatial_flow_request(request),state.flow.flow.input);
        state.physical_grid=state.targets[0] || state.targets[1];
        if (!state.physical_grid && operation==ZonedOperation::resolve) {
            state.flow.flow.input=request.input.input;
            state.needs_fields=false;
            return state;
        }
        state.flow.input.input=state.flow.flow.input;
        state.flow.input.input.geometry_mode=2;
        if (!state.physical_grid) resolved_spatial_input(state.flow);
    }
    ZonedCache cache;
    if (state.physical_grid)
        state.prefix=spatial_inlet_prefix(state.flow.input,options,callbacks,cache,state.flow.flow);
    else {
        if (callbacks.validate_host_input) callbacks.validate_host_input(callbacks.context,0,2);
        state.prefix=zoned_prefix(state.flow.input,options,callbacks,cache,false);
    }
    const auto& input=state.flow.input;
    if (input.sigmoid && input.spatial_model && input.spatial_model->load_default_lut) {
        auto axes=sigmoid_lut_axes(41,31);
        const auto topology=input.input.geometry.topology;
        state.table=find_table(topology,256,axes);
        if (!state.table) {
            if (defer_missing_table) state.requested_axes=std::move(axes);
            else state.table=publish_table(topology,256,build_sigmoid_table(topology,std::move(axes),256));
        }
    }
    return state;
}

PreparedZonedFlowCase2D finish_zoned(ZonedPreparation state,const PreparationCallbacks& callbacks) {
    FloatingEnvironment floating_environment;
    PreparedZonedFlowCase2D result;
    auto& flow=result.flow;
    flow=std::move(state.flow);
    if (!state.needs_fields) return result;
    ZonedCache cache{std::move(state.table)};
    if (state.physical_grid) {
        auto geometry=finish_spatial_inlet(flow.input,std::move(state.prefix),callbacks,cache,flow.flow);
        if (state.operation!=ZonedOperation::capacities) {
            resolve_speeds_2d(state.targets,flow.flow,flow.input.spatial_model.has_value());
            resolved_spatial_input(flow);
        }
        if (state.operation==ZonedOperation::prepare) {
            if (callbacks.validate_host_input) callbacks.validate_host_input(callbacks.context,0,2);
            auto prefix=zoned_prefix(flow.input,state.options,callbacks,cache,true);
            result.prepared=finish_zoned_case(flow.input,std::move(prefix),callbacks,cache,&geometry);
        }
    } else result.prepared=finish_zoned_case(flow.input,std::move(state.prefix),callbacks,cache);
    cache.retain_lut(flow.input);
    return result;
}

ZonedInletFlow2D prepare_zoned_inlet_mass_capacities_2d(const ZonedInput2D& input,
    const PreparationOptions& options,const PreparationCallbacks& callbacks) {
    return finish_zoned(start_zoned({input,{}},ZonedOperation::capacities,options,callbacks,false),callbacks).flow;
}
ZonedInletFlow2D resolve_zoned_inlet_flow_2d(const ZonedFlowRequest2D& request,
    const PreparationOptions& options,const PreparationCallbacks& callbacks) {
    return finish_zoned(start_zoned(request,ZonedOperation::resolve,options,callbacks,false),callbacks).flow;
}
PreparedZonedFlowCase2D prepare_zoned_flow_case_2d(const ZonedFlowRequest2D& request,
    const PreparationOptions& options,const PreparationCallbacks& callbacks) {
    return finish_zoned(start_zoned(request,ZonedOperation::prepare,options,callbacks,false),callbacks);
}
PreparedStripeFlowCase2D prepare_stripe_flow_case_2d(const ZonedFlowRequest2D& request,
    const PreparationOptions& options,const PreparationCallbacks& callbacks) {
    if (request.input.kind!=0) throw std::invalid_argument("preparation requires stripe regions");
    PreparedStripeFlowCase2D result{prepare_zoned_flow_case_2d(request,options,callbacks),{}};
    const auto& regions=result.zoned.prepared.regions;
    result.region_hydraulic_radii_m.reserve(regions.size());
    for (const auto& zone:regions)
        result.region_hydraulic_radii_m.push_back(
            geometry::hydraulic_radius(zone.property_geometry[0].hydraulic_diameter));
    return result;
}
TableValue resolve_sigmoid_resume_table(const ZonedPreparation& state,Topology topology,
    std::size_t resolution,const TableValue& table) {
    if (state.requested_axes.cell_mm.empty() || !table)
        throw std::invalid_argument("invalid sigmoid resume request");
    const auto& axes=state.requested_axes;
    const auto nx=axes.cell_mm.size(),ny=axes.wall_mm.size();
    if (nx && ny>std::numeric_limits<std::size_t>::max()/nx)
        throw std::invalid_argument("array extent overflows size_t");
    const auto size=nx*ny;
    const auto& lut=table->lut;
    if (topology!=state.flow.input.input.geometry.topology || resolution!=256
        || lut.cell_mm.size()!=nx || lut.wall_mm.size()!=ny
        || lut.porosity.size()!=size || lut.area_density.size()!=size
        || !std::equal(axes.cell_mm.begin(),axes.cell_mm.end(),lut.cell_mm.begin())
        || !std::equal(axes.wall_mm.begin(),axes.wall_mm.end(),lut.wall_mm.begin()))
        throw std::invalid_argument("sigmoid resume table does not match the request");
    for (double v:lut.porosity) if (!std::isfinite(v)) throw std::invalid_argument("nonfinite sigmoid table value");
    for (double v:lut.area_density) if (!std::isfinite(v)) throw std::invalid_argument("nonfinite sigmoid table value");
    return table;
}
TableValue resolve_sigmoid_resume_raw(const ZonedPreparation& state,Topology topology,
    std::size_t resolution,ArrayView<const double> cell_mm,ArrayView<const double> wall_mm,
    ArrayView<const double> porosity,ArrayView<const double> area_density,
    std::uint32_t porosity_fast,std::uint32_t area_fast) {
    if (state.requested_axes.cell_mm.empty())
        throw std::invalid_argument("invalid sigmoid resume request");
    if (porosity_fast>1 || area_fast>1)
        throw std::invalid_argument("preparation case flags require 0 or 1");
    if (!cell_mm.size || !wall_mm.size || !porosity.size || !area_density.size
        || !cell_mm.data || !wall_mm.data || !porosity.data || !area_density.data)
        throw std::invalid_argument("invalid sigmoid resume request");
    const auto& axes=state.requested_axes;
    const auto nx=axes.cell_mm.size(),ny=axes.wall_mm.size();
    if (nx && ny>std::numeric_limits<std::size_t>::max()/nx)
        throw std::invalid_argument("array extent overflows size_t");
    const auto size=nx*ny;
    if (topology!=state.flow.input.input.geometry.topology || resolution!=256
        || cell_mm.size!=nx || wall_mm.size!=ny
        || porosity.size!=size || area_density.size!=size
        || !std::equal(axes.cell_mm.begin(),axes.cell_mm.end(),cell_mm.data)
        || !std::equal(axes.wall_mm.begin(),axes.wall_mm.end(),wall_mm.data))
        throw std::invalid_argument("sigmoid resume table does not match the request");
    TableValue resolved_table=peek_table(state.flow.input.input.geometry.topology,256,axes);
    const bool same_cached=resolved_table
        && resolved_table->lut.porosity_fast==porosity_fast
        && resolved_table->lut.area_fast==area_fast
        && resolved_table->lut.porosity.size()==size
        && resolved_table->lut.area_density.size()==size
        && std::equal(resolved_table->lut.porosity.begin(),resolved_table->lut.porosity.end(),porosity.data)
        && std::equal(resolved_table->lut.area_density.begin(),resolved_table->lut.area_density.end(),area_density.data);
    if (!same_cached) {
        SigmoidLUT2D lut{axes.cell_mm,axes.wall_mm,
            std::vector<double>(porosity.data,porosity.data+size),
            std::vector<double>(area_density.data,area_density.data+size),
            porosity_fast,area_fast};
        for (double v:lut.porosity) if (!std::isfinite(v)) throw std::invalid_argument("nonfinite sigmoid table value");
        for (double v:lut.area_density) if (!std::isfinite(v)) throw std::invalid_argument("nonfinite sigmoid table value");
        resolved_table=std::make_shared<const CachedTable>(CachedTable{std::move(lut),{}});
    }
    return resolved_table;
}


TableValue sigmoid_table(LutOperation operation,Topology topology,std::size_t resolution,
                         ArrayView<const double> cell_mm,ArrayView<const double> wall_mm,
                         ArrayView<const double> porosity,ArrayView<const double> area_density,
                         std::uint32_t porosity_fast,std::uint32_t area_fast,
                         const TableFileFields* file_fields) {
    const auto op_code=static_cast<std::uint32_t>(operation);
    const auto topo_code=static_cast<std::uint32_t>(topology);
    if (topo_code>1 || !resolution || op_code>static_cast<std::uint32_t>(LutOperation::import_private))
        throw std::invalid_argument("invalid sigmoid table request");
    const auto copy=[](ArrayView<const double> a) {
        return a.size?std::vector<double>(a.data,a.data+a.size):std::vector<double>{};
    };
    SigmoidLUT2D table{copy(cell_mm),copy(wall_mm),{},{}};
    const auto normalize=[](std::vector<double>& axis) {
        const bool descending=axis.size()>1 && axis.front()>axis.back();
        if (descending) std::reverse(axis.begin(),axis.end());
        return descending;
    };
    const std::array<bool,2> descending{normalize(table.cell_mm),normalize(table.wall_mm)};
    const auto nx=table.cell_mm.size(),ny=table.wall_mm.size();
    fields::validate_lut_axes(table.cell_mm.data(),nx,table.wall_mm.data(),ny);
    if (operation==LutOperation::import_shared || operation==LutOperation::import_private) {
        const auto size=count(nx,ny);
        if (porosity.size!=size || area_density.size!=size)
            throw std::invalid_argument("sigmoid table shape does not match its axes");
        if (porosity_fast>1 || area_fast>1)
            throw std::invalid_argument("preparation case flags require 0 or 1");
        const auto normalized=[&](ArrayView<const double> input) {
            std::vector<double> values(size);
            for (std::size_t i=0;i<nx;++i) for (std::size_t j=0;j<ny;++j) {
                const auto original=(descending[0]?nx-1-i:i)*ny+(descending[1]?ny-1-j:j);
                const auto v=input[original];
                if (!std::isfinite(v)) throw std::invalid_argument("nonfinite sigmoid table value");
                values[i*ny+j]=v;
            }
            return values;
        };
        table.porosity=normalized(porosity);
        table.area_density=normalized(area_density);
        table.porosity_fast=porosity_fast;
        table.area_fast=area_fast;
        TableFileFields sources;
        if (file_fields) for (std::size_t i=0;i<2;++i) {
            const auto& field=(*file_fields)[i];
            if ((field.dtype.empty() && !field.bytes.empty()) || (!size && !field.bytes.empty()) ||
                (size && !field.dtype.empty() && (field.bytes.empty() || field.bytes.size()%size)))
                throw std::invalid_argument("sigmoid file field size does not match the table");
            sources[i]=field;
        }
        return operation==LutOperation::import_shared?
            publish_table(topology,resolution,std::move(table),descending,std::move(sources)):
            std::make_shared<const CachedTable>(CachedTable{std::move(table),std::move(sources)});
    }
    auto value=find_table(topology,resolution,table,descending);
    if (!value && operation==LutOperation::get_or_build)
        value=publish_table(topology,resolution,build_sigmoid_table(topology,std::move(table),resolution),descending);
    return value;
}

std::array<std::vector<double>,2> sample_sigmoid_table(
    ArrayView<const double> cell_mm,ArrayView<const double> wall_mm,
    ArrayView<const double> porosity,ArrayView<const double> area_density,
    std::uint32_t porosity_fast,std::uint32_t area_fast,
    ArrayView<const double> x,ArrayView<const double> y) {
    if (x.size!=y.size || porosity.size!=area_density.size)
        throw std::invalid_argument("incorrect sigmoid query extent");
    const fields::LUTView view{cell_mm.data,wall_mm.data,porosity.data,area_density.data,
        cell_mm.size,wall_mm.size,porosity.size,porosity_fast,area_fast};
    return fields::sample_lut(view,x.data,y.data,x.size);
}

}  // namespace tpmshx::preparation
