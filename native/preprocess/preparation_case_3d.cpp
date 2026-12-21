#include "preparation_case_internal.hpp"

namespace tpmshx::preparation {
using namespace case_detail;

namespace {

g::Port checked_port_3d(g::Port port,const GridInput3D& input,const std::string& side) {
    const auto prefix="ComputeConfig.bc_"+side;
    if (!port.active) throw std::invalid_argument("native typed 3D preparation requires both fluid ports");
    const auto cross=input.lengths[first_cross_axis(port.direction)];
    const auto face=full_face(port.ends[0].width.value_or(0.),port.ends[1].width.value_or(0.),cross,prefix);
    if (face) for (auto& end:port.ends) {
        end.center=face->center;
        end.width=face->width;
    }
    if (port.direction<0 || port.direction>5)
        throw std::invalid_argument(prefix+" is invalid: [error] pipe_bad_dir: pipe direction "+
                                    std::to_string(port.direction)+" not in 0..5");
    std::vector<std::string> errors;
    for (std::size_t end=0;end<2;++end) {
        auto& window=port.ends[end];
        window.center=window.center.value_or(0.);window.width=window.width.value_or(0.);
        const double center=*window.center,width=*window.width;
        const std::string name=end?"out":"in";
        if (!std::isfinite(center) || !std::isfinite(width))
            errors.push_back("[error] pipe_"+name+"_invalid: "+name+" centre and width must be finite numbers");
        else if (center-width/2.<0. || center+width/2.>cross)
            errors.push_back("[error] pipe_"+name+"_out_of_domain: "+name+"_ctr ± "+name+"_w/2 = ["+
                significant(center-width/2.,3)+", "+significant(center+width/2.,3)+
                "] m leaves the cross-axis range [0, "+significant(cross,3)+"].");
    }
    const auto cross2=port.direction<4?input.lengths[2]:input.lengths[1];
    for (std::size_t end=0;end<2;++end) {
        const auto& window=port.ends[end];const std::string name=end?"out":"in";
        if (!window.center2 && !window.width2) continue;
        if (!window.center2 || !window.width2) {
            errors.push_back("[error] pipe_"+name+"_z_incomplete: "+name+" second-cross-axis centre and width must be set together");
            continue;
        }
        const double center=*window.center2,width=*window.width2;
        if (!std::isfinite(center) || !std::isfinite(width))
            errors.push_back("[error] pipe_"+name+"_z_invalid: "+name+" second-cross-axis centre and width must be finite numbers");
        else if (width<=0.)
            errors.push_back("[error] pipe_"+name+"_z_w_nonpos: "+name+"_z_w = "+decimal(width)+" must be > 0");
        else if (center-width/2.<0. || center+width/2.>cross2)
            errors.push_back("[error] pipe_"+name+"_z_out_of_domain: "+name+"_z_ctr ± "+name+"_z_w/2 = ["+
                significant(center-width/2.,3)+", "+significant(center+width/2.,3)+"] m leaves "+
                (port.direction<4?"Z":"Y")+"-range [0, "+significant(cross2,3)+"].");
    }
    if (!errors.empty()) {
        std::string text=prefix+" is invalid: ";
        for (std::size_t i=0;i<errors.size();++i) {if (i) text+="; ";text+=errors[i];}
        throw std::invalid_argument(text);
    }
    return port;
}

void validate_per_cell_options_3d(const PreparationOptions& options) {
    if ((options.allow_nonuniform_cell_length || options.allow_coupled_lt_sensitivity) && !options.per_cell_hx_transfer)
        throw std::invalid_argument("allow_nonuniform_cell_length and allow_coupled_lt_sensitivity require per_cell_hx_transfer=true");
    if (options.allow_coupled_lt_sensitivity && !options.allow_nonuniform_cell_length)
        throw std::invalid_argument("allow_coupled_lt_sensitivity requires allow_nonuniform_cell_length=true");
}

CaseInput3D validate_3d(CaseInput3D input,CaseScope3D scope,bool allow_mass=false,bool velocities=true,
                        const PreparationOptions& options={}) {
    validate_per_cell_options_3d(options);
    const bool per_cell_hx_transfer=options.per_cell_hx_transfer;
    if (per_cell_hx_transfer) {
        if (scope!=CaseScope3D::symmetric_v3 || !input.continuous || input.geometry_mode!=1)
            throw std::invalid_argument("per_cell_hx_transfer requires 3D continuous geometry mode");
        if (input.df_mode!=1)
            throw std::invalid_argument("per_cell_hx_transfer requires df_mode='experimental'");
        if (input.geometry.topology!=Topology::gyroid
            || input.sides[0].fluid!=Fluid::air || input.sides[1].fluid!=Fluid::water)
            throw std::invalid_argument("per_cell_hx_transfer requires Gyroid with air (A) and water (B)");
        if (input.geometry.delta_levelset!=0.)
            throw std::invalid_argument("per_cell_hx_transfer requires delta_levelset=0");
    }
    if (input.continuous) {
        if (input.geometry_mode!=1)
            throw std::invalid_argument("native continuous 3D preparation requires geometry_mode=1");
        validate_controls(*input.continuous,input.continuous->nz.value_or(1));
        if (per_cell_hx_transfer) {
            const auto& ctrl=*input.continuous;
            const double tol=df_data::hx_geometry_absolute_tolerance;
            const auto half_y=ctrl.symmetric_y?ctrl.ny/2+ctrl.ny%2:ctrl.ny;
            const auto half=count(count(ctrl.nx,half_y),ctrl.nz.value_or(1));
            const auto control_mean=[&](std::size_t offset) {
                double sum=0.,comp=0.;
                for (std::size_t idx=0;idx<half;++idx) {
                    const double val=ctrl.decision_mm[offset+idx];
                    const double next=sum+val;
                    comp+=std::abs(sum)>=std::abs(val)?(sum-next)+val:(val-next)+sum;
                    sum=next;
                }
                return (sum+comp)/static_cast<double>(half);
            };
            if (!options.allow_nonuniform_cell_length) {
                if (std::abs(ctrl.cell_bounds_mm[0]-input.geometry.cell_length_mm)>tol
                    || std::abs(ctrl.cell_bounds_mm[1]-input.geometry.cell_length_mm)>tol)
                    throw std::invalid_argument("per_cell_hx_transfer requires uniform L_bounds matching geometry.L_cell_mm");
                for (std::size_t idx=0;idx<half;++idx) {
                    if (std::abs(ctrl.decision_mm[idx]-input.geometry.cell_length_mm)>tol)
                        throw std::invalid_argument("per_cell_hx_transfer requires uniform L controls matching geometry.L_cell_mm");
                }
            } else if (!options.allow_coupled_lt_sensitivity) {
                if (!std::isfinite(input.geometry.wall_thickness_mm)
                    || std::abs(ctrl.wall_bounds_mm[0]-input.geometry.wall_thickness_mm)>tol
                    || std::abs(ctrl.wall_bounds_mm[1]-input.geometry.wall_thickness_mm)>tol)
                    throw std::invalid_argument("allow_nonuniform_cell_length requires uniform t_bounds matching geometry.t_wall_mm");
                for (std::size_t idx=0;idx<half;++idx) {
                    if (std::abs(ctrl.decision_mm[half+idx]-input.geometry.wall_thickness_mm)>tol)
                        throw std::invalid_argument("allow_nonuniform_cell_length requires uniform t controls matching geometry.t_wall_mm");
                }
                const double mean_l=control_mean(0);
                if (!std::isfinite(input.geometry.cell_length_mm)
                    || std::abs(input.geometry.cell_length_mm-mean_l)>tol)
                    throw std::invalid_argument("allow_nonuniform_cell_length requires geometry.L_cell_mm equal to mean(L_ctrl)");
            } else {
                const double mean_l=control_mean(0);
                const double mean_t=control_mean(half);
                if (!std::isfinite(input.geometry.cell_length_mm)
                    || std::abs(input.geometry.cell_length_mm-mean_l)>tol)
                    throw std::invalid_argument("allow_coupled_lt_sensitivity requires geometry.L_cell_mm equal to mean(L_ctrl)");
                if (!std::isfinite(input.geometry.wall_thickness_mm)
                    || std::abs(input.geometry.wall_thickness_mm-mean_t)>tol)
                    throw std::invalid_argument("allow_coupled_lt_sensitivity requires geometry.t_wall_mm equal to mean(t_ctrl)");
            }
        }
    } else if (scope==CaseScope3D::spatial_v4) {
        if (input.geometry_mode==2) {
            if (input.grid_cells.empty()) throw std::invalid_argument("Enabled grid zones require non-empty grid cells");
            for (std::size_t i=0;i<input.grid_cells.size();++i) for (std::size_t axis=0;axis<2;++axis) {
                const auto& bounds=input.grid_cells[i].bounds;
                const double lower=bounds[2*axis],upper=bounds[2*axis+1];
                if (!std::isfinite(lower) || !std::isfinite(upper) || !(0.<=lower && lower<upper && upper<=1.))
                    throw std::invalid_argument("Zone grid cell "+std::to_string(i+1)+": "+(axis?"y":"x")+
                        " coordinates must be finite and satisfy 0 <= start < end <= 1");
            }
        } else if (input.geometry_mode || !input.grid_cells.empty())
            throw std::invalid_argument("native spatial 3D preparation requires uniform mode 0 or grid mode 2");
    } else if (input.geometry_mode || input.geometry.delta_levelset!=0.)
        throw std::invalid_argument("native 3D preparation currently requires symmetric uniform geometry");
    validate_nu(input.sco2_nu);
    if (input.continuous && input.geometry.delta_levelset!=0.)
        throw std::invalid_argument("Continuous spatial fields require delta_levelset=0");
    if (input.df_mode>1) throw std::invalid_argument("native 3D preparation DF mode must be CFD or experimental");
    if (allow_mass) for (std::size_t i=0;i<2;++i) if (input.sides[i].mass_flow_kg_s)
        positive(*input.sides[i].mass_flow_kg_s,std::string("fluid_")+(i?"B":"A")+".mass_flow_kg_s");
    const char* dimensions[]{"geometry.L_dom_m","geometry.H_dom_m","geometry.Lz_m"};
    for (std::size_t axis=0;axis<2;++axis) positive(input.grid.lengths[axis],dimensions[axis]);
    const auto& model=input.geometry;
    positive(model.cell_length_mm,"geometry.L_cell_mm");
    positive(model.wall_thickness_mm,"geometry.t_wall_mm");
    positive(model.solid_conductivity_W_mK,"geometry.k_s_W_mK");
    positive(input.grid.lengths[2],dimensions[2]);
    for (std::size_t i=0;i<2;++i) {
        const auto& inlet=input.sides[i];const std::string side=i?"B":"A";
        if (inlet.mass_flow_kg_s && !allow_mass)
            throw std::invalid_argument("native 3D preparation currently requires prescribed inlet velocity");
        positive(inlet.temperature_K,"fluid_"+side+".T_in_K");positive(inlet.pressure_Pa,"fluid_"+side+".P_in_Pa");
    }
    for (std::size_t axis=0;axis<3;++axis) if (!input.grid.counts[axis])
        throw std::invalid_argument(std::string("ComputeConfig.solver.N")+static_cast<char>('x'+axis)+"=0 — must be >= 1");
    if (input.grid.counts[2]<2) throw std::invalid_argument("3D preparation requires solver.Nz >= 2");
    for (std::size_t i=0;i<2;++i) input.sides[i].port=checked_port_3d(input.sides[i].port,input.grid,i?"B":"A");
    check_cfd_geometry(input);
    for (std::size_t i=0;i<2;++i) {
        const auto& inlet=input.sides[i];fluid_name(inlet.fluid);
        if (inlet.fluid==Fluid::air) check_air_inlet(inlet,i);
        if (inlet.fluid==Fluid::sco2) check_sco2_inlet(inlet,i);
    }
    if (scope==CaseScope3D::spatial_v4) {
        const bool sco2=std::any_of(input.sides.begin(),input.sides.end(),[](const auto& side) {return side.fluid==Fluid::sco2;});
        if (sco2) check_sco2_geometry(input.geometry_mode==2,model.delta_levelset);
        if (co2_geometry(input)) check_co2_geometry(input.geometry_mode==2,model.delta_levelset);
    }
    if (velocities) for (std::size_t i=0;i<2;++i) positive(input.sides[i].velocity_m_s,std::string("fluid_")+(i?"B":"A")+".u_mps");
    if (velocities && input.df_mode) {
        if (per_cell_hx_transfer) {
            for (std::size_t side=0;side<2;++side) {
                try {
                    (void)df_select_per_cell_hx(
                        static_cast<std::uint32_t>(input.geometry.topology),
                        static_cast<std::uint32_t>(input.sides[side].fluid),
                        {&input.geometry.cell_length_mm,1},
                        {&input.geometry.wall_thickness_mm,1},
                        input.sides[side].velocity_m_s);
                } catch (const DfExperimentError& error) {
                    std::vector<PreparationFailureCause> causes{{1,error.what()}};
                    if (error.velocity_window) causes.push_back({1,"HX velocity outside application window"});
                    throw PreparationError(1,"experimental calibration unavailable for active side "+
                        std::string(side?"B":"A")+": "+error.what(),1,static_cast<std::uint32_t>(side),std::move(causes));
                }
            }
        } else {
            const double domain[]{input.grid.lengths[0],input.grid.lengths[1],input.grid.lengths[2]};
            validate_experiment_scope(input,input.sides,input.geometry_mode,{domain,3});
        }
    }
    for (std::size_t axis=0;axis<3;++axis) if (input.grid.lengths[axis]>10.) {
        const char* names[]{"L","H","Lz"};
        throw std::invalid_argument(std::string("Domain dimension '")+names[axis]+"'="+
            decimal(input.grid.lengths[axis])+" m exceeds 10.0 m. Likely unit slip — GUI expects meters here, while L_cell and t use millimeters. Re-check input.");
    }
    topology_name(model.topology);
    return input;
}

void water_inlet_3d(const InletInput3D& inlet,std::size_t side,const std::string& where) {
    if (inlet.fluid!=Fluid::water) return;
    try {validate_water_pt({&inlet.temperature_K,1},{&inlet.pressure_Pa,1});}
    catch (const PropertyError& error) {
        const auto& value=error.failure;
        PreparationError failure(error.status,where+" "+(side?"B":"A")+
            ": water index=(), T="+significant(inlet.temperature_K,6)+" K, P_abs="+
            significant(inlet.pressure_Pa,6)+" Pa: "+error.what(),2,static_cast<std::uint32_t>(side),
            value.reason==1?std::vector<PreparationFailureCause>{}:
                std::vector<PreparationFailureCause>{{value.reason==6?2u:1u,error.what()}});
        failure.have_property=true;failure.property=failure_record(value);
        throw failure;
    }
}

void host_3d(Records& records,std::uint32_t stage) {
    if (records.callbacks.validate_host_input)
        records.callbacks.validate_host_input(records.callbacks.context,stage,2);
}

void physical_grid_3d(PreparedCase3D& output,Records& records) {

    const auto& input=output.input.grid;
    const g::Values lengths(input.lengths.begin(),input.lengths.end());
    const std::vector<g::Port> ports{output.input.sides[0].port,output.input.sides[1].port};
    if (input.fixed_port_x_cells) {
        if (input.port_wall_refine)
            throw std::invalid_argument("fixed_port_x_cells excludes port_wall_refine");
        for (std::uint32_t stage=17;stage<=19;++stage) host_3d(records,stage);
        host_3d(records,14);
        output.widths=g::fixed_port_grid(lengths,input.counts,ports,*input.fixed_port_x_cells,input.max_cells);
        return;
    }
    for (std::size_t axis=0;axis<3;++axis) {
        if (!input.port_wall_refine) {
            host_3d(records,17+static_cast<std::uint32_t>(axis));
            output.widths[axis]=g::uniform(input.counts[axis],lengths[axis]);
        } else {
            const auto knots=unique(g::port_edges(lengths,ports,axis));
            g::Values outer{0.};outer.insert(outer.end(),knots.begin(),knots.end());outer.push_back(lengths[axis]);
            const auto keep=g::aligned_filter(lengths[axis],knots);
            g::Values bulk{0.,lengths[axis]};
            for (std::size_t i=0;i<knots.size();++i) if (keep[i]) bulk.push_back(knots[i]);
            std::size_t minimum=0;
            host_3d(records,17+static_cast<std::uint32_t>(axis));
            output.widths[axis]=g::port_wall_axis(3,input.counts[axis],outer,unique(std::move(bulk)),minimum,axis);
        }
    }
    const auto cells=count(count(output.widths[0].size(),output.widths[1].size()),output.widths[2].size());
    host_3d(records,14);
    if (cells>input.max_cells)
        throw std::invalid_argument("3D grid "+std::to_string(output.widths[0].size())+"x"+
            std::to_string(output.widths[1].size())+"x"+std::to_string(output.widths[2].size())+
            " exceeds the "+std::to_string(input.max_cells)+"-cell cap");
}

void prepare_thermal_sides_3d(PreparedCase3D& output) {
    material_geometry(output.input,output.options);

    const auto& model=output.input.geometry;
    if (model.delta_levelset!=0.)
        output.thermal_sides=geometry::asym::prepare_from_index(*geometry_index(model.topology,128),
            geometry::calibration(model.topology),model.cell_length_mm,model.wall_thickness_mm,model.delta_levelset);
}

void store_spatial_fields_3d(PreparedCase3D& output,std::vector<double> cell_mm,std::vector<double> wall_mm) {
    const auto& model=output.input.geometry;
    prepare_thermal_sides_3d(output);
    const auto cells=cell_mm.size();
    output.side_porosity=geometry::asym::split_porosity({output.total_porosity.data(),cells},.5).a;
    const auto drag=fixed_df_batch(static_cast<std::uint32_t>(model.topology),
        {cell_mm.data(),cells},{wall_mm.data(),cells});
    output.permeability.resize(cells);output.forchheimer.resize(cells);
    for (std::size_t i=0;i<cells;++i) {output.permeability[i]=drag[i].K;output.forchheimer[i]=drag[i].cF;}
    output.cell_length.resize(cells);output.wall_thickness.resize(cells);
    for (std::size_t i=0;i<cells;++i) {
        output.cell_length[i]=cell_mm[i]*1e-3;output.wall_thickness[i]=wall_mm[i]*1e-3;
    }
}

void continuous_geometry_3d(PreparedCase3D& output,Records& records) {
    const auto& input=output.input;const auto& controls=*input.continuous;
    const auto nx=output.widths[0].size(),ny=output.widths[1].size(),nz=output.widths[2].size();
    const auto dimension=controls.nz?3u:2u;
    const std::size_t counts[]{controls.nx,controls.ny,controls.nz.value_or(1)};
    const std::size_t sizes[]{nx,ny,nz};
    std::array<std::vector<double>,3> axes,centres;
    for (std::size_t axis=0;axis<dimension;++axis) {
        const auto length=input.grid.lengths[axis];
        auto& nodes=axes[axis];nodes=control_axis(counts[axis],length,&records);
        bool valid=nodes.size()==1?nodes[0]==control_midpoint(length,&records,"control-axis-check-midpoint"):
            nodes.front()==0. && nodes.back()==length;
        for (std::size_t i=0;i<nodes.size();++i)
            valid=valid && std::isfinite(nodes[i]) && (!i || nodes[i]>nodes[i-1]);
        if (!valid)
            throw std::invalid_argument("control axes must increase across the domain, or use its midpoint for one control");
    }
    for (std::size_t axis=0;axis<dimension;++axis) {
        const auto length=input.grid.lengths[axis];const auto& widths=output.widths[axis];
        const double total=0.+tpmshx::detail::contiguous_sum({widths.data(),widths.size()});
        if (!(std::abs(total-length)<=1e-12*length))
            throw std::invalid_argument("cell widths must be finite, positive and cover the field domain");
        centres[axis]=g::continuous_centres(sizes[axis],length,&widths);
    }
    const auto half_y=controls.symmetric_y?controls.ny/2+controls.ny%2:controls.ny;
    const auto half=count(count(controls.nx,half_y),counts[2]);
    std::array<std::vector<double>,2> sampled;
    for (std::size_t field=0;field<2;++field) {
        std::vector<double> values(count(count(controls.nx,controls.ny),counts[2]));
        for (std::size_t i=0;i<controls.nx;++i) for (std::size_t j=0;j<controls.ny;++j)
            for (std::size_t k=0;k<counts[2];++k) {
                const auto source=controls.symmetric_y && j>=half_y?controls.ny-1-j:j;
                values[(i*controls.ny+j)*counts[2]+k]=controls.decision_mm[field*half+(i*half_y+source)*counts[2]+k];
            }
        const auto& limits=field?controls.wall_bounds_mm:controls.cell_bounds_mm;
        if (!controls.nz && controls.nx>1 && controls.ny>1) {
            fields::XYFit fit(axes[0].data(),counts[0],axes[1].data(),counts[1],values.data(),values.size(),
                static_cast<int>(std::min<std::size_t>(controls.order,counts[0]-1)),
                static_cast<int>(std::min<std::size_t>(controls.order,counts[1]-1)));
            sampled[field]=fit.sample(values.data(),values.size(),centres[0].data(),nx,centres[1].data(),ny,limits[0],limits[1]);
        } else {
            const double* nodes[]{axes[0].data(),axes[1].data(),axes[2].data()};
            const double* points[]{centres[0].data(),centres[1].data(),centres[2].data()};
            sampled[field]=fields::sample_tensor(dimension,counts,nodes,values.data(),values.size(),
                static_cast<int>(controls.order),sizes,points,limits[0],limits[1]);
        }
    }
    const auto local_count=sampled[0].size();const auto& model=input.geometry;
    std::array<std::vector<double>,2> thermal;
    for (std::size_t field=0;field<2;++field) {
        thermal[field].resize(local_count);
        for (std::size_t i=0;i<local_count;++i)
            thermal[field][i]=output.options.per_cell_hx_transfer?sampled[field][i]:(sampled[field][i]*1e-3)*1e3;
    }
    std::vector<double> epsilon(local_count),area(local_count),diameter(local_count),thermal_epsilon(local_count);
    if (co2_geometry(input)) {
        const auto table=geometry::Co2GeometryTable::from_generated(model.topology);
        for (std::size_t i=0;i<local_count;++i) {
            auto material=table.evaluate(sampled[0][i],sampled[1][i],model.solid_conductivity_W_mK,output.options.chi_override);
            epsilon[i]=material.geometry.epsilon;
            if (thermal[0][i]!=sampled[0][i] || thermal[1][i]!=sampled[1][i])
                material=table.evaluate(thermal[0][i],thermal[1][i],model.solid_conductivity_W_mK,output.options.chi_override);
            area[i]=material.geometry.area_density;diameter[i]=material.geometry.hydraulic_diameter;
            thermal_epsilon[i]=material.geometry.epsilon;
        }
    } else {
        const auto index=geometry_index(model.topology,128);const auto calibration=geometry::calibration(model.topology);
        auto materials=geometry::standard_material_geometry_batch(*index,calibration,
            {sampled[0].data(),local_count},{sampled[1].data(),local_count},model.solid_conductivity_W_mK,output.options.chi_override);
        for (std::size_t i=0;i<local_count;++i) epsilon[i]=materials[i].geometry.epsilon;
        materials=geometry::standard_material_geometry_batch(*index,calibration,
            {thermal[0].data(),local_count},{thermal[1].data(),local_count},model.solid_conductivity_W_mK,output.options.chi_override);
        for (std::size_t i=0;i<local_count;++i) {
            area[i]=materials[i].geometry.area_density;diameter[i]=materials[i].geometry.hydraulic_diameter;
            thermal_epsilon[i]=materials[i].geometry.epsilon;
        }
    }
    const auto extrude=[&](std::vector<double> values) {
        if (controls.nz) return values;
        std::vector<double> volume(count(values.size(),nz));
        for (std::size_t i=0;i<values.size();++i)
            std::fill_n(volume.begin()+static_cast<std::ptrdiff_t>(i*nz),nz,values[i]);
        return volume;
    };
    auto cell_mm=extrude(std::move(sampled[0])),wall_mm=extrude(std::move(sampled[1]));
    output.total_porosity=extrude(std::move(epsilon));output.area_density=extrude(std::move(area));
    output.hydraulic_diameter=extrude(std::move(diameter));output.thermal_porosity=extrude(std::move(thermal_epsilon));
    if (output.options.per_cell_hx_transfer) {
        const double tol=df_data::hx_geometry_absolute_tolerance;
        if (!output.options.allow_nonuniform_cell_length) {
            for (const double cell_val : cell_mm) {
                if (std::abs(cell_val-input.geometry.cell_length_mm)>tol)
                    throw std::invalid_argument("per_cell_hx_transfer requires uniform sampled L field matching geometry.L_cell_mm");
            }
        } else if (!output.options.allow_coupled_lt_sensitivity) {
            for (const double wall_val : wall_mm) {
                if (std::abs(wall_val-input.geometry.wall_thickness_mm)>tol)
                    throw std::invalid_argument("allow_nonuniform_cell_length requires uniform sampled t field matching geometry.t_wall_mm");
            }
        }
        output.sampled_cell_mm=cell_mm;
        output.sampled_wall_mm=wall_mm;
    }
    store_spatial_fields_3d(output,std::move(cell_mm),std::move(wall_mm));
}

void grid_geometry_3d(PreparedCase3D& output,Records& records) {
    const auto& input=output.input;const auto& model=input.geometry;
    const auto nx=output.widths[0].size(),ny=output.widths[1].size(),nz=output.widths[2].size();
    std::vector<zones::Bounds> bounds;bounds.reserve(input.grid_cells.size());
    for (const auto& cell:input.grid_cells) bounds.push_back(cell.bounds);
    const auto ids=zones::assign(2,nx,ny,1,1.,bounds,&output.widths[0],&output.widths[1]);
    host_3d(records,16);
    std::array<std::vector<double>,2> local;
    for (std::size_t field=0;field<2;++field) {
        auto& values=local[field];values.resize(ids.size());
        for (std::size_t i=0;i<ids.size();++i) {
            if (ids[i]<0) values[i]=field?model.wall_thickness_mm:model.cell_length_mm;
            else {
                const auto& cell=input.grid_cells[static_cast<std::size_t>(ids[i])];
                values[i]=field?cell.wall_thickness_mm:cell.cell_length_mm;
            }
        }
        values=zones::gaussian_sigma2(values,nx,ny);
    }
    const auto index=geometry_index(model.topology,128);const auto calibration=geometry::calibration(model.topology);
    auto materials=geometry::standard_material_geometry_batch(*index,calibration,
        {local[0].data(),ids.size()},{local[1].data(),ids.size()},model.solid_conductivity_W_mK,output.options.chi_override);
    const auto cells=count(ids.size(),nz);
    std::vector<double> cell_mm(cells),wall_mm(cells),thermal_cell(cells),thermal_wall(cells);
    output.total_porosity.resize(cells);
    for (std::size_t i=0;i<ids.size();++i) for (std::size_t k=0;k<nz;++k) {
        const auto j=i*nz+k;cell_mm[j]=local[0][i];wall_mm[j]=local[1][i];
        output.total_porosity[j]=materials[i].geometry.epsilon;
        thermal_cell[j]=(cell_mm[j]*1e-3)*1e3;thermal_wall[j]=(wall_mm[j]*1e-3)*1e3;
    }
    materials=geometry::standard_material_geometry_batch(*index,calibration,
        {thermal_cell.data(),cells},{thermal_wall.data(),cells},model.solid_conductivity_W_mK,output.options.chi_override);
    output.area_density.resize(cells);output.hydraulic_diameter.resize(cells);output.thermal_porosity.resize(cells);
    for (std::size_t i=0;i<cells;++i) {
        const auto& geometry=materials[i].geometry;
        output.area_density[i]=geometry.area_density;output.hydraulic_diameter[i]=geometry.hydraulic_diameter;
        output.thermal_porosity[i]=geometry.epsilon;
    }
    store_spatial_fields_3d(output,std::move(cell_mm),std::move(wall_mm));
}

void air_spatial_ranges_3d(const PreparedCase3D& output,std::size_t side,Records& records) {
    const auto& input=output.input;const auto& inlet=input.sides[side];
    const auto name=std::string(side?"B":"A");
    const auto mu=property(1,inlet,name,"inlet",records,"scalar-zoned-call");
    property(2,inlet,name,"inlet",records,"scalar-zoned-call");
    const auto rho=property(0,inlet,name,"inlet",records,"scalar-zoned-call");
    property(3,inlet,name,"inlet",records,"scalar-zoned-call");
    PropertyResult re;re.values.reserve(output.hydraulic_diameter.size());
    for (const auto diameter:output.hydraulic_diameter)
        re.values.push_back(reynolds_point(rho,inlet.velocity_m_s,diameter,mu,re.events));
    records.floating(re.events);
    const auto topology=std::string(topology_name(input.geometry.topology));
    const auto limits=re_range(Fluid::air);
    const auto selected=detail::scalar_range_samples(re.values.size(),
        [&](std::size_t index) {return re.values[index];},limits[0],limits[1]);
    for (const auto index:selected)
        records.range({"nu","air",topology},name,"inlet","scalar-zoned-call","[Nu extrap] "+topology,
            "Re","-",limits,re.values[index]);
    records.range({"nu_raw","air",topology},name,"inlet","real-cell(x,y,z)-bulk-Re","[air Nu raw] "+topology,
        "Re","-",re_range(Fluid::air),re.values,{output.widths[0].size(),output.widths[1].size(),output.widths[2].size()});
}

void prepare_geometry_3d(PreparedCase3D& output,Records& records,bool check_speed) {
    const auto& input=output.input;const auto& model=input.geometry;const auto& options=output.options;
    check_co2_chi(input,options);
    host_3d(records,10);
    output.uniform_geometry=material_geometry(input,options);
    for (std::size_t i=0;i<2;++i) water_inlet_3d(input.sides[i],i,"pipeline inlet");
    host_3d(records,12);
    if (check_speed) preflight(input,options,input.sides,records);
    host_3d(records,13);
    physical_grid_3d(output,records);
    output.uniform_geometry=material_geometry(input,options);
    const auto cells=count(count(output.widths[0].size(),output.widths[1].size()),output.widths[2].size());
    const auto& uniform=output.uniform_geometry.geometry;
    if (input.geometry_mode==2 && input.df_mode)
        throw std::invalid_argument("experimental calibration currently requires uniform L/t");
    if (input.continuous) continuous_geometry_3d(output,records);
    else if (input.geometry_mode==2) grid_geometry_3d(output,records);
    else {
        prepare_thermal_sides_3d(output);
        output.total_porosity.assign(cells,uniform.epsilon);
        output.side_porosity.assign(cells,uniform.epsilon_a);
        const auto drag=fixed_df_batch(static_cast<std::uint32_t>(model.topology),
            {&model.cell_length_mm,1},{&model.wall_thickness_mm,1}).front();
        output.permeability.assign(cells,drag.K);output.forchheimer.assign(cells,drag.cF);
    }
    if (model.delta_levelset!=0.) {
        auto split=geometry::asym::split_porosity({output.total_porosity.data(),cells},output.thermal_sides.split_a);
        output.side_porosity=std::move(split.a);output.side_b_porosity=std::move(split.b);
    }
    for (std::size_t i=0;i<2;++i) {
        const auto& inlet=input.sides[i];auto& side=output.sides[i];
        side.axes=g::axis_map(inlet.port.direction);
        const auto& cross1=output.widths[static_cast<std::size_t>(side.axes[0])];
        const auto& cross2=output.widths[static_cast<std::size_t>(side.axes[2])];
        side.openings=g::partial_masks(inlet.port,cross1,&cross2,cross2.size());
        water_inlet_3d(inlet,i,"3D prepared inlet");
        constexpr std::array<std::uint32_t,4> order{{0,1,3,2}};
        for (std::size_t j=0;j<order.size();++j)
            side.properties[j]=property(order[j],inlet,"unbound","unbound",records);
    }
    const auto calibration=geometry::calibration(model.topology);
    if (input.continuous || input.geometry_mode==2) {
        output.solid_conductivity=geometry::solid_conductivity(calibration.solid_tortuosity,
            {output.total_porosity.data(),cells},model.solid_conductivity_W_mK,options.chi_override);
    } else {
        output.cell_length.assign(cells,model.cell_length_mm*1e-3);
        output.wall_thickness.assign(cells,model.wall_thickness_mm*1e-3);
        const auto solid=geometry::solid_conductivity(calibration.solid_tortuosity,uniform.epsilon,
            model.solid_conductivity_W_mK,options.chi_override);
        output.solid_conductivity.assign(cells,solid);
    }
}

void air_uniform_ranges_3d(const PreparedCase3D& output,std::size_t side,Records& records) {
    const auto& input=output.input;
    stage_inlet(input,side,output.options,false,side?"B":"A","scalar-hv-bulk",
        [&] {return material_geometry(input,output.options).geometry;},records);
}

void preflight_per_cell_3d(const PreparedCase3D& output,Records& records) {
    const auto& input=output.input;
    const auto& options=output.options;
    const std::array<std::size_t,3> dims{
        output.widths[0].size(),output.widths[1].size(),output.widths[2].size()};
    for (std::size_t i=0;i<2;++i) {
        const auto& inlet=input.sides[i];
        const auto& side_data=output.sides[i];
        const std::string side=i?"B":"A";
        check_co2_inlet(inlet,i);
        const double rho=side_data.properties[0];
        const double mu=side_data.properties[1];
        const int direction=inlet.port.direction;
        const std::size_t stream_axis=static_cast<std::size_t>(direction/2);
        const bool reverse=(direction%2)!=0;
        const std::size_t entry_index=reverse?(dims[stream_axis]-1):0;
        const std::size_t cross1_axis=static_cast<std::size_t>(side_data.axes[0]);
        const std::size_t cross2_axis=static_cast<std::size_t>(side_data.axes[2]);
        const std::size_t n_c1=dims[cross1_axis];
        const std::size_t n_c2=dims[cross2_axis];
        const auto& opening=side_data.openings[0];
        std::vector<double> re_values;
        re_values.reserve(n_c1*n_c2);
        std::array<std::uint32_t,property_event_count> events{};
        for (std::size_t ic1=0;ic1<n_c1;++ic1) {
            for (std::size_t ic2=0;ic2<n_c2;++ic2) {
                if (!(opening[ic1*n_c2+ic2]>0.)) continue;
                std::array<std::size_t,3> idx{};
                idx[cross1_axis]=ic1;
                idx[stream_axis]=entry_index;
                idx[cross2_axis]=ic2;
                const std::size_t flat=(idx[0]*dims[1]+idx[1])*dims[2]+idx[2];
                re_values.push_back(reynolds_point(
                    rho,inlet.velocity_m_s,output.hydraulic_diameter[flat],mu,events));
            }
        }
        records.floating(events);
        if (re_values.empty()) {
            throw PreparationError(1,"Fluid "+side+": inlet face has no open cells",
                1,static_cast<std::uint32_t>(i));
        }
        const auto& bounds=re_range(inlet.fluid);
        const auto fluid=std::string(fluid_name(inlet.fluid));
        records.range({"nu",fluid,topology_name(input.geometry.topology)},side,"inlet-preflight","inlet-open-cells",
            fluid+" inlet Nu","Re","-",bounds,re_values,{re_values.size()});
        const auto [min_it,max_it]=std::minmax_element(re_values.begin(),re_values.end());
        const double re_min=*min_it,re_max=*max_it;
        const auto [l_min_it,l_max_it]=std::minmax_element(
            output.sampled_cell_mm.begin(),output.sampled_cell_mm.end());
        const auto [t_min_it,t_max_it]=std::minmax_element(
            output.sampled_wall_mm.begin(),output.sampled_wall_mm.end());
        const std::string l_label=(*l_max_it-*l_min_it>df_data::hx_geometry_absolute_tolerance)
            ? ("["+decimal(*l_min_it)+", "+decimal(*l_max_it)+"]mm")
            : (decimal(input.geometry.cell_length_mm)+"mm");
        std::vector<std::string> reasons;
        if (!(bounds[0]<=re_min && re_max<=bounds[1])) {
            reasons.push_back("Fluid "+side+": inlet Re range ["+fixed(re_min,0)+", "+fixed(re_max,0)+
                "] outside "+fluid+" Nu window ["+fixed(bounds[0],0)+", "+fixed(bounds[1],0)+"] (u="+
                decimal(inlet.velocity_m_s)+" m/s, T="+decimal(inlet.temperature_K)+" K, P="+
                fixed(inlet.pressure_Pa,0)+" Pa, L="+l_label+").");
        }
        const auto nu_count=reasons.size();
        if (*l_min_it<df_data::df_L_nodes.front() || *l_max_it>df_data::df_L_nodes.back())
            reasons.push_back("V2 L_cell must be inside the "+significant(df_data::df_L_nodes.front(),6)+".."+
                significant(df_data::df_L_nodes.back(),6)+" mm CFD grid.");
        if (*t_min_it<df_data::df_t_nodes.front() || *t_max_it>df_data::df_t_nodes.back())
            reasons.push_back("V2 wall thickness must be inside the "+significant(df_data::df_t_nodes.front(),6)+".."+
                significant(df_data::df_t_nodes.back(),6)+" mm CFD grid.");
        if (!reasons.empty() && !options.allow_extrapolation) {
            std::string text;
            for (const auto& reason:reasons) {if(!text.empty())text+=" | ";text+=reason;}
            throw PreparationError(1,std::move(text),1,static_cast<std::uint32_t>(i));
        }
        for (const auto& reason:reasons)
            records.emit({PreparationEventKind::warning,"","[surrogate extrap] "+reason});
        if (records.callbacks.observe_notice) for (std::size_t j=nu_count;j<reasons.size();++j)
            records.callbacks.observe_notice(records.callbacks.context,2,static_cast<std::uint32_t>(i),0.,reasons[j]);
        if (nu_count) {
            records.warning(reasons.front());
            if (records.callbacks.observe_notice)
                records.callbacks.observe_notice(records.callbacks.context,1,static_cast<std::uint32_t>(i),0.,reasons.front());
        }
    }
}

void finish_case_3d(PreparedCase3D& output,Records& records) {
    const auto& input=output.input;
    const auto cells=output.total_porosity.size();
    for (std::size_t i=0;i<2;++i) if (input.sides[i].fluid==Fluid::air) {
        if (input.continuous || input.geometry_mode==2) air_spatial_ranges_3d(output,i,records);
        else air_uniform_ranges_3d(output,i,records);
    }
    for (std::size_t i=0;i<2;++i) {
        const auto& inlet=input.sides[i];auto& side=output.sides[i];
        if (inlet.fluid!=Fluid::co2 && !input.df_mode) continue;
        side.have_drag_application=true;
        auto& evidence=side.drag_evidence;
        if (output.options.per_cell_hx_transfer) {
            DfSelection selection{};
            try {
                selection=df_select_per_cell_hx(
                    static_cast<std::uint32_t>(input.geometry.topology),
                    static_cast<std::uint32_t>(inlet.fluid),
                    {output.sampled_cell_mm.data(),cells},
                    {output.sampled_wall_mm.data(),cells},
                    inlet.velocity_m_s);
            } catch (const DfExperimentError& error) {
                std::vector<PreparationFailureCause> causes{{1,error.what()}};
                if (error.velocity_window) causes.push_back({1,"HX velocity outside application window"});
                throw PreparationError(1,"experimental calibration unavailable for active side "+
                    std::string(i?"B":"A")+": "+error.what(),1,static_cast<std::uint32_t>(i),std::move(causes));
            }
            const char* campaigns[]{"air-specimen-friction","water-air-hx-7-6",
                                    df_data::hx_air_calibration[0][1],"sco2-hx-hot-ok-dp"};
            evidence.campaign=campaigns[selection.campaign];
            evidence.scope="HX-effective";
            const bool campaign_domain=campaign_domain_matches(input);
            const bool size_transfer=!campaign_domain;
            const bool port_transfer=!port_is_calibrated(input,inlet,campaign_domain);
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
                evidence.geometry_application=!air ? "water-geometry-transfer"
                    : output.options.allow_coupled_lt_sensitivity ? "graded-lt-sensitivity"
                    : output.options.allow_nonuniform_cell_length ? "graded-l-per-cell-rule-c"
                    : "graded-t-per-cell-rule-c";
                evidence.reference_geometry_mm=std::array<double,2>{df_data::hx_geometry_mm[0],df_data::hx_geometry_mm[1]};
                evidence.transfer_flags.push_back(air?df_data::gyroid_air_geometry_transfer:
                    "geometry transfer of drag calibration (water, single geometry source)");
            }
            if (size_transfer || port_transfer || geometry_transfer) {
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
            if (inlet.fluid==Fluid::air) {
                for (const auto& item:df_data::hx_air_calibration) evidence.calibration.push_back({item[0],item[1]});
                side.forchheimer_scale_field=gyroid_air_hx_sf_batch(
                    {output.sampled_cell_mm.data(),cells},{output.sampled_wall_mm.data(),cells});
                const auto applied_f=df_apply_scale(
                    {output.forchheimer.data(),cells},
                    {side.forchheimer_scale_field.data(),cells},true);
                evidence.base_permeability=df_summary({output.permeability.data(),cells},false);
                evidence.base_forchheimer=df_summary({output.forchheimer.data(),cells},false);
                evidence.applied_permeability=evidence.base_permeability;
                evidence.applied_forchheimer=df_summary({applied_f.data(),cells},false);
                evidence.scale_permeability=1.;
                evidence.scale_forchheimer=1.;
                evidence.scale_forchheimer_mode="field";
                evidence.scale_forchheimer_summary=df_summary(
                    {side.forchheimer_scale_field.data(),cells},false);
            } else {
                side.forchheimer_scale_field.clear();
                const std::vector<double> scale_f(cells,selection.scale_F);
                const auto applied_f=df_apply_scale(
                    {output.forchheimer.data(),cells},{scale_f.data(),cells},true);
                evidence.base_permeability=df_summary({output.permeability.data(),cells},false);
                evidence.base_forchheimer=df_summary({output.forchheimer.data(),cells},false);
                evidence.applied_permeability=evidence.base_permeability;
                evidence.applied_forchheimer=df_summary({applied_f.data(),cells},false);
                evidence.scale_permeability=1.;
                evidence.scale_forchheimer=selection.scale_F;
                evidence.scale_forchheimer_mode.clear();
                evidence.scale_forchheimer_summary.reset();
            }
            evidence.selection=selection;
            const auto fluid=std::string(fluid_name(inlet.fluid));
            const auto label="[D-F extrap] "+fluid+"/Gyroid; "+
                (inlet.fluid==Fluid::air?"per-cell Rule C sF":"frozen sF")+"; "+
                ((size_transfer||port_transfer||geometry_transfer)?"calibrated drag transfer":"approved application")+
                "; reference window ["+decimal(selection.application_u[0])+", "+decimal(selection.application_u[1])+
                "] m/s; "+evidence.application_scope;
            records.range({"df-experimental",fluid,"Gyroid"},i?"B":"A","prepared-df",
                inlet.fluid==Fluid::air?"field":"scalar",label,
                "inlet u","m/s",{selection.runtime_u[0],selection.runtime_u[1]},inlet.velocity_m_s,
                {},false,{},df_data::hx_velocity_absolute_tolerance);
            continue;
        }
        const auto factors=drag_factors(input,inlet,i,records,evidence,input.continuous.has_value(),"scalar");
        const bool scalar_summary=inlet.fluid!=Fluid::co2;
        const std::size_t size=scalar_summary?1:cells;
        const std::vector<double> scale_k(size,factors.K),scale_f(size,factors.cF);
        const auto applied_k=df_apply_scale({output.permeability.data(),size},{scale_k.data(),size},scalar_summary);
        const auto applied_f=df_apply_scale({output.forchheimer.data(),size},{scale_f.data(),size},scalar_summary);
        evidence.base_permeability=df_summary({output.permeability.data(),size},scalar_summary);
        evidence.base_forchheimer=df_summary({output.forchheimer.data(),size},scalar_summary);
        evidence.applied_permeability=df_summary({applied_k.data(),size},scalar_summary);
        evidence.applied_forchheimer=df_summary({applied_f.data(),size},scalar_summary);
        evidence.scale_permeability=factors.K;evidence.scale_forchheimer=factors.cF;
        if (input.continuous && inlet.fluid!=Fluid::co2) {
            evidence.geometry_application="continuous-field-extrapolation";
            evidence.reference_geometry_mm=std::array<double,2>{input.geometry.cell_length_mm,input.geometry.wall_thickness_mm};
            evidence.application_scope="Exploratory continuous L/t trend prediction using "
                "frozen uniform-HX factors; gradient accuracy unvalidated";
        }
    }
    for (std::size_t axis=0;axis<3;++axis)
        output.edges[axis]=g::cumulative_widths({output.widths[axis].data(),output.widths[axis].size()});
    model_evidence(input,output.evidence,input.continuous.has_value() || input.geometry_mode==2);
    const std::vector<std::size_t> shape{output.widths[0].size(),output.widths[1].size(),output.widths[2].size()};
    if (input.continuous || input.geometry_mode==2) {
        auto cell_mm=output.cell_length,wall_mm=output.wall_thickness;
        for (auto& value:cell_mm) value*=1e3;
        for (auto& value:wall_mm) value*=1e3;
        records.range({"geometry","L_field_m"},"shared","prepared-geometry","physical-cell","fixed geometry domain","cell length","mm",
            {df_data::df_L_nodes.front(),df_data::df_L_nodes.back()},cell_mm,shape);
        records.range({"geometry","t_field_m"},"shared","prepared-geometry","physical-cell","fixed geometry domain","wall thickness","mm",
            {df_data::df_t_nodes.front(),df_data::df_t_nodes.back()},wall_mm,shape);
    } else {
        records.range({"geometry","L_field_m"},"shared","prepared-geometry","physical-cell","fixed geometry domain","cell length","mm",
            {df_data::df_L_nodes.front(),df_data::df_L_nodes.back()},
            output.cell_length.front()*1e3,shape);
        records.range({"geometry","t_field_m"},"shared","prepared-geometry","physical-cell","fixed geometry domain","wall thickness","mm",
            {df_data::df_t_nodes.front(),df_data::df_t_nodes.back()},
            output.wall_thickness.front()*1e3,shape);
    }
    finish_warnings(records);
}

void capacities_3d(const PreparedCase3D& prepared,InletFlow3D& flow) {
    const std::array<std::size_t,3> shape{{prepared.widths[0].size(),prepared.widths[1].size(),prepared.widths[2].size()}};
    const auto field=[](const std::vector<double>& values) {return FlowValues{values.data(),values.size()};};
    for (std::size_t i=0;i<2;++i) {
        const auto& side=prepared.sides[i];
        const auto& porosity=i && !prepared.side_b_porosity.empty()?prepared.side_b_porosity:prepared.side_porosity;
        flow.capacities[i]=inlet_capacity_3d(field(porosity),shape,prepared.input.sides[i].port.direction,
            field(prepared.widths[static_cast<std::size_t>(side.axes[0])]),
            field(prepared.widths[static_cast<std::size_t>(side.axes[2])]),field(side.openings[0]),side.properties[0]);
        if (!std::isfinite(flow.capacities[i]) || flow.capacities[i]<=0.)
            throw std::invalid_argument("side "+std::string(i?"B":"A")+": inlet density times open pore area must be finite and positive");
    }
    flow.have_capacities=true;
}

std::array<std::optional<double>, 2> flow_targets(const InletFlowRequest3D& request, CaseInput3D& input) {
    return extract_flow_targets<false>(request, input);
}
void resolve_speeds(const std::array<std::optional<double>, 2>& targets,
                    InletFlow3D& flow, CaseScope3D scope, const PreparationOptions& options = {}) {
    assign_resolved_speeds(targets, flow);
    flow.input = validate_3d(flow.input, scope, true, true, options);
}
}  // namespace

PreparedCase3D prepare_case_3d(const CaseInput3D& requested,const PreparationOptions& options,
                             const PreparationCallbacks& callbacks,CaseScope3D scope) {
    FloatingEnvironment floating_environment;
    PreparedCase3D output{};
    output.input=validate_3d(requested,scope,false,true,options);
    output.options=options;
    Records records{output.evidence,callbacks,{},{}};
    prepare_geometry_3d(output,records,!options.per_cell_hx_transfer);
    if (options.per_cell_hx_transfer) preflight_per_cell_3d(output,records);
    finish_case_3d(output,records);
    return output;
}

InletFlow3D prepare_inlet_mass_capacities_3d(const CaseInput3D& input,const PreparationOptions& options,
                                          const PreparationCallbacks& callbacks,CaseScope3D scope) {
    FloatingEnvironment floating_environment;
    InletFlow3D output;output.input=input;
    PreparedCase3D prepared{};
    prepared.input=validate_3d(input,scope,true,false,options);
    prepared.options=options;
    Records records{prepared.evidence,callbacks,{},{}};
    prepare_geometry_3d(prepared,records,false);capacities_3d(prepared,output);finish_warnings(records);
    output.evidence=std::move(prepared.evidence);return output;
}

InletFlow3D resolve_inlet_flow_3d(const InletFlowRequest3D& request,const PreparationOptions& options,
                               const PreparationCallbacks& callbacks,CaseScope3D scope) {
    FloatingEnvironment floating_environment;
    validate_per_cell_options_3d(options);
    InletFlow3D output;const auto targets=flow_targets(request,output.input);
    if (!targets[0] && !targets[1]) return output;
    output=prepare_inlet_mass_capacities_3d(output.input,options,callbacks,scope);
    resolve_speeds(targets,output,scope,options);return output;
}

PreparedFlowCase3D prepare_flow_case_3d(const InletFlowRequest3D& request,const PreparationOptions& options,
                                     const PreparationCallbacks& callbacks,CaseScope3D scope) {
    FloatingEnvironment floating_environment;
    PreparedFlowCase3D output;const auto targets=flow_targets(request,output.flow.input);
    if (!targets[0] && !targets[1]) {
        output.prepared=prepare_case_3d(output.flow.input,options,callbacks,scope);return output;
    }
    auto& prepared=output.prepared;
    prepared.input=validate_3d(output.flow.input,scope,true,false,options);
    prepared.options=options;
    Records records{prepared.evidence,callbacks,{},{}};
    prepare_geometry_3d(prepared,records,false);capacities_3d(prepared,output.flow);
    output.flow.evidence=prepared.evidence;
    Records preliminary{output.flow.evidence,callbacks,records.warning_order,records.plain_warnings};
    finish_warnings(preliminary);
    resolve_speeds(targets,output.flow,scope,options);
    prepared.input=output.flow.input;
    if (options.per_cell_hx_transfer) preflight_per_cell_3d(prepared,records);
    else preflight(prepared.input,options,prepared.input.sides,records);
    finish_case_3d(prepared,records);return output;
}

}  // namespace tpmshx::preparation
