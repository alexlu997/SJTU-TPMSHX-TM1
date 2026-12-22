#include "stage/saved_plane.hpp"
#include "stage/stage_algorithms.hpp"
#include "stage/stage_capture_2d.hpp"
#include "thermal/enthalpy_c_views.hpp"
#include "tpmshx/preparation_flow.hpp"
#include "tpmshx/preparation_df.hpp"
#include "tpmshx/grid.hpp"
#include "tpmshx/model_coefficients.hpp"
#include "tpmshx/simple_convergence.hpp"
#include "stage/stage_saved_models.hpp"
#include "stage/buffer_checks.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <vector>

namespace tpmshx::stages {
namespace {
namespace boundary=tpmshx::solver::buffers;
void flag(uint32_t value) {
    if (value>1) throw std::invalid_argument("stage run option flags require 0 or 1");
}
double number(tpmshx_stage_double_option_v1 option,double fallback,const char* name) {
    flag(option.present);
    if (!option.present) return fallback;
    if (!std::isfinite(option.value) || option.value<=0.)
        throw std::invalid_argument(std::string(name)+" must be positive and finite");
    return option.value;
}
size_t count(tpmshx_stage_size_option_v1 option,size_t fallback,size_t minimum,const char* name) {
    flag(option.present);
    if (!option.present) return fallback;
    if (option.value<minimum) throw std::invalid_argument(std::string(name)+" is below its minimum");
    return option.value;
}
void array(tpmshx_preparation_array_v1 input,size_t size) {
    boundary::require_buffer(input.data,input.size);
    if (input.size!=size) throw std::invalid_argument("prepared stage array has the wrong extent");
}
using tpmshx::stages::text_view;

void validate_saved_design(const SavedPlane& saved,
                           const tpmshx_preparation_case_2d_v1& p,size_t cells) {
    const bool spatial=p.input.geometry_mode!=0;
    const auto field=[&](const char* name,tpmshx_preparation_array_v1 data,size_t index,double reference,bool length) {
        if (spatial && index==4 && !data.size) return;
        array(data,cells);
        const double expected=length?reference*1e3:reference;
        for (size_t i=0;i<cells;++i) {
            const double value=length?data.data[i]*1e3:data.data[i];
            if (!std::isfinite(value))
                throw std::invalid_argument(std::string("prepared design field ")+name+" does not match the physical grid");
            if (spatial && length && value<=0.)
                throw std::invalid_argument(std::string("prepared zoned 2D case requires a positive ")+name+
                    "; prepare the original configuration again");
            if (!spatial && (value!=expected || !std::isfinite(expected)))
                throw std::invalid_argument(std::string("uniform design field ")+name+" disagrees with its scalar input");
        }
    };
    field("L_field",p.cell_length,0,p.cell_length_m,true);
    field("t_field",p.wall_thickness,1,p.wall_thickness_m,true);
    field("eps_arr",p.total_porosity,2,p.epsilon,false);
    field("r_h_arr",p.hydraulic_radius,4,p.hydraulic_radius_m,false);
    for (size_t i=0;i<cells;++i) {
        const auto k=p.solid_conductivity.data[i];
        if (!std::isfinite(k)) throw std::invalid_argument("prepared design field K_ss_arr does not match the physical grid");
        if (!spatial && (k<=0. || k!=p.solid_conductivity.data[0]))
            throw std::invalid_argument("uniform solid conductivity must be positive and uniform");
    }
    for (size_t i=0;i<saved.additional_count;++i) {
        const auto& item=saved.additional_fields[i];array(item.values,cells);
        if (!std::all_of(item.values.data,item.values.data+cells,[](double x){return std::isfinite(x);}))
            throw std::invalid_argument("prepared design field "+std::string(text_view(item.name))+
                " does not match the physical grid");
    }
}

void validate_saved_drag(const tpmshx_preparation_side_2d_v1& side,const std::string& label,
                         size_t stream,size_t cells,bool continuous) {
    const auto valid=[](double value,bool positive) {
        return std::isfinite(value) && (positive ? value>0. : value>=0.);
    };
    const auto values=[&](tpmshx_preparation_array_v1 data,size_t size,bool positive,const char* key,bool local) {
        if (data.size!=size || !std::all_of(data.data,data.data+data.size,[&](double v){return valid(v,positive);}))
            throw std::invalid_argument(std::string("invalid prepared ")+(local?"local ":"")+"flow "+label+" "+key);
    };
    values(side.row_permeability,stream,true,"K_m2",false);
    values(side.row_forchheimer,stream,false,"cF_per_m",false);
    if (!valid(side.seed_permeability_m2,true)) throw std::invalid_argument("invalid prepared flow "+label+" seed_K_m2");
    if (!valid(side.seed_forchheimer_per_m,false)) throw std::invalid_argument("invalid prepared flow "+label+" seed_cF_per_m");
    if (continuous) {
        values(side.permeability,cells,true,"K_field_m2",true);
        values(side.forchheimer,cells,false,"cF_field_per_m",true);
    }
}

std::vector<double> saved_outlet(const tpmshx_preparation_case_2d_v1& prepared,
    const PlaneFlowGrid& grid, size_t index) {
    const auto& side = prepared.sides[index];
    const auto direction = grid.direction;
    if (direction > 3 || direction != static_cast<uint32_t>(side.inlet.port.direction))
        throw std::invalid_argument("prepared flow direction disagrees with the solver direction");
    const auto cross = direction < 2 ? prepared.dy : prepared.dx;
    const auto stream = direction < 2 ? prepared.dx : prepared.dy;
    const std::string label = index ? "B" : "A";
    const bool reverse = direction == 1 || direction == 3;
    if (grid.cross.size != cross.size || grid.stream.size != stream.size ||
        !std::equal(cross.data, cross.data + cross.size, grid.cross.data))
        throw std::invalid_argument("prepared flow " + label + " grid disagrees with the thermal grid");
    for (size_t i = 0; i < stream.size; ++i)
        if (grid.stream.data[i] != stream.data[reverse ? stream.size - 1 - i : i])
            throw std::invalid_argument("prepared flow " + label + " grid disagrees with the thermal grid");
    const auto bound = [&](size_t i) {
        const auto& value = grid.bounds[i];
        const double expected = i < 2 ? side.inlet_bounds[i] : side.outlet_bounds[i-2];
        if (value != expected) throw std::invalid_argument("saved port bounds disagree");
        return value;
    };
    const tpmshx::ArrayView<const double> widths{cross.data,cross.size};
    for (size_t end = 0; end < 2; ++end) {
        const auto expected = tpmshx::port_fractions_1d_unchecked(widths,
            bound(2*end),bound(2*end+1),end == 0 && side.inlet.port.uniform_inlet);
        const auto check = [&](tpmshx_preparation_array_v1 saved,const std::vector<double>& wanted,const char* kind) {
            if (saved.size != wanted.size() || !std::equal(wanted.begin(),wanted.end(),saved.data,
                [](double reference,double actual) {return std::abs(actual-reference) <= 1e-15+1e-12*std::abs(reference);}))
                throw std::invalid_argument("prepared Fluid " + label + (end ? " out_" : " in_") + kind +
                    "_frac disagrees with its grid and port geometry");
        };
        check(end ? side.outlet_geometry : side.inlet_geometry,expected.first,"geom");
        check(end ? side.outlet_profile : side.inlet_profile,expected.second,"profile");
    }
    return tpmshx::port_overlap_1d_unchecked(widths,bound(2),bound(3),true);
}
struct Packed2D {
    std::array<size_t,2> shape;
    std::array<std::vector<double>,6> fields;
    std::array<std::vector<double>,2> outlets;
    std::array<const double*,29> arrays;
    std::array<size_t,29> sizes;
    double depth=1.;
    PlaneConfig config{};
    tpmshx_energy_options_v1 energy = tpmshx::default_stage_energy_options();
    PlaneEnergyControl partial_energy{};
    bool has_partial=false;
    Packed2D(const tpmshx_preparation_case_2d_v1& p,const PlaneRequest& request,
             const PlaneControl& control,const SavedPlane& saved):shape{p.nx,p.ny} {
        if (!p.nx || !p.ny) throw std::invalid_argument("prepared stage requires nonempty physical axes");
        const auto cells=boundary::product(p.nx,p.ny);
        const bool spatial=p.input.geometry_mode==1 || p.input.geometry_mode==2;
        if (p.input.geometry_mode>2u || p.input.df_mode>1u
            || p.sides[0].inlet.fluid>3u || p.sides[1].inlet.fluid>3u)
            throw std::invalid_argument("stage run requires supported uniform symmetric preparation");
        const bool eos=(p.sides[0].inlet.fluid>=2 || p.sides[1].inlet.fluid>=2) && p.input.geometry_mode!=2;
        const bool water=p.sides[0].inlet.fluid==1 || p.sides[1].inlet.fluid==1;
        if(request.energy)energy=*request.energy;
        tpmshx_energy_effective_settings_v1 defaults{};
        if ((request.energy || eos) && full_enthalpy_defaults(2,energy.algorithm,water?1:0,&defaults))
            throw std::invalid_argument("invalid native full enthalpy defaults request");
        array(p.dx,p.nx);array(p.dy,p.ny);array(p.total_porosity,cells);array(p.solid_conductivity,cells);
        {
            tpmshx::stages::validate_saved_models(p.models,p.sco2_nu,saved.resource_nu,
                saved.resource_fluids,saved.resource_topology,
                {p.sides[0].inlet.fluid,p.sides[1].inlet.fluid},p.input.topology,false);
            validate_saved_design(saved,p,cells);
            const tpmshx_preparation_array_v1 widths[]{p.dx,p.dy};
            for (size_t axis=0; axis<2; ++axis) {
                double length=0.;
                for (size_t i=0; i<widths[axis].size; ++i) length+=widths[axis].data[i];
                const auto expected=saved.lengths_m[axis];
                if (!std::isfinite(expected) || !(std::abs(length-expected)<=1e-15+1e-12*std::abs(expected)))
                    throw std::invalid_argument(std::string("prepared ")+(axis?"y":"x")+" grid does not cover the physical domain");
            }
        }
        if (p.input.topology>1) throw std::invalid_argument("stage run requires Diamond or Gyroid");
        if (request.convergence_mode && std::strcmp(request.convergence_mode,"f2")!=0)
            throw std::invalid_argument("convergence_mode must be 'f2'; the legacy mass/velocity exit has been retired");
        auto set=[&](size_t i,tpmshx_preparation_array_v1 value) {arrays[i]=value.data;sizes[i]=value.size;};
        set(0,p.dx);set(1,p.dy);arrays[2]=&depth;sizes[2]=1;
        const double reference=p.cell_length_m*1e3;
        std::vector<double> cell_mm(cells,reference);
        const auto area=saved.area_density_per_m;
        const auto diameter=saved.hydraulic_diameter_m;
        if(spatial) {
            const auto conductivity_a=saved.fluid_conductivity[0];
            const auto conductivity_b=saved.fluid_conductivity[1];
            for(const auto value:{p.cell_length,area,diameter,conductivity_a,conductivity_b})array(value,cells);
            fields[4].resize(cells);
            for(size_t i=0;i<cells;++i) {
                cell_mm[i]=p.cell_length.data[i]*1e3;
                fields[4][i]=cell_mm[i]*1e-3;
            }
            set(3,conductivity_a);set(4,conductivity_b);set(7,area);set(8,diameter);
        } else {
            const double values[]{p.sides[0].properties.fluid_conductivity_W_mK,
                p.sides[1].properties.fluid_conductivity_W_mK,p.area_density_per_m,
                p.hydraulic_diameter_m,reference*1e-3};
            for (size_t i=0;i<5;++i) fields[i].assign(cells,values[i]);
            set(3,{fields[0].data(),cells});set(4,{fields[1].data(),cells});
            set(7,{fields[2].data(),cells});set(8,{fields[3].data(),cells});
            if(saved.fluid_conductivity[0].size || saved.fluid_conductivity[1].size)
                throw std::invalid_argument("saved uniform stage uses inlet conductivity properties");
            if(area.size || diameter.size) {
                array(area,cells);array(diameter,cells);set(7,area);set(8,diameter);
            }
        }
        fields[5]=tpmshx::preparation::closure_geometry_ratio({arrays[8],cells},{cell_mm.data(),cells});
        set(5,p.solid_conductivity);set(6,p.total_porosity);
        set(9,{fields[4].data(),cells});
        set(28,{fields[5].data(),cells});
        auto& c=config;
        c.asymmetric=p.input.delta_levelset!=0.;
        c.topology=p.input.topology;c.thermal_mode=eos?2:!c.asymmetric && p.input.geometry_mode!=2?1:0;
        c.spatial_geometry=spatial?1:0;
        c.reference_cell_length=reference*1e-3;
        c.reference_porosity=!spatial?p.total_porosity.data[0]:p.epsilon;c.split_a=p.split_a;c.sco2_nu_multiplier=1.;
        if(eos && p.sco2_nu.mode)c.sco2_nu_multiplier=p.sco2_nu.alpha[p.input.topology];
        flag(request.solid_seed_K.present);c.have_solid_seed=request.solid_seed_K.present;
        c.solid_seed=number(request.solid_seed_K,0.,"solid_seed_K");
        flag(request.have_pressure_shooting);flag(request.pressure_shooting);
        c.pressure_shooting=request.have_pressure_shooting?request.pressure_shooting:1;
        for (size_t side=0;side<2;++side) {
            const auto& s=p.sides[side];const auto& port=s.inlet.port;
            if (port.direction<0 || port.direction>3) throw std::invalid_argument("invalid 2D stage direction");
            flag(port.uniform_inlet);
            const size_t cross=port.direction<2?p.ny:p.nx,stream=port.direction<2?p.nx:p.ny;
            validate_saved_drag(s,side?"B":"A",stream,cells,p.input.geometry_mode==1);
            array(s.row_permeability,stream);array(s.row_forchheimer,stream);
            array(s.inlet_geometry,cross);array(s.outlet_geometry,cross);
            array(s.inlet_profile,cross);array(s.outlet_profile,cross);auto outlet = s.outlet_u_fraction;
            if (outlet.size) throw std::invalid_argument("saved v6 computes its staggered outlet");
            outlets[side] = saved_outlet(p,saved.flow_grid[side],side);
            outlet = {outlets[side].data(),outlets[side].size()};
            array(outlet,cross+1);
            const std::array<tpmshx_preparation_array_v1,9> side_arrays{s.row_permeability,s.row_forchheimer,
                s.permeability,s.forchheimer,s.inlet_geometry,s.outlet_geometry,s.inlet_profile,s.outlet_profile,
                outlet};
            for(size_t i=0;i<9;++i)set(10+9*side+i,side_arrays[i]);
            c.sides[side]={s.inlet.fluid,static_cast<uint32_t>(port.direction),port.uniform_inlet,
                s.inlet.temperature_K,s.inlet.pressure_Pa,s.inlet.velocity_m_s,s.properties.mu,
                s.seed_permeability_m2,s.seed_forchheimer_per_m,s.inlet_bounds[0],s.inlet_bounds[1],
                s.outlet_bounds[0],s.outlet_bounds[1],0.,0.,0.,0.};
            if(saved.have_side_geometry) {
                const auto* geometry=saved.side_geometry[side];
                c.sides[side].side_area_density=geometry[0];c.sides[side].side_hydraulic_diameter=geometry[1];
                c.sides[side].reference_area_density=geometry[2];c.sides[side].reference_hydraulic_diameter=geometry[3];
            }
        }
        c.f2={number(request.mom_tol,1e-4,"mom_tol"),number(request.mass_local_tol,1e-6,"mass_local_tol"),
            number(request.mass_global_tol,1e-6,"mass_global_tol"),tpmshx::simple_f2_backflow_maximum,1e-4,1e-3,2,5,60};
        c.simple_iterations=count(request.max_iter_simple,10000,1,"max_iter_simple");c.simple_sweeps=2;
        c.outer_iterations=count(request.max_outer_ltne,tpmshx::model_coefficients::max_outer_ltne_2d,2,"max_outer_ltne");
        c.outer_temperature_tolerance=number(request.outer_tol_K,tpmshx::model_coefficients::outer_tol_K,"outer_tol_K");
        c.outer_density_tolerance=.01;c.outer_relaxation=.7;
        if(eos) {
            c.thermal_iterations=defaults.max_iterations;c.enthalpy_update_tolerance=defaults.update_tolerance;
            c.thermal_q_tolerance=.1*2e-3;
        } else {
            c.thermal_iterations=100;c.thermal_q_tolerance=1e-3;
            c.enthalpy_update_tolerance=water?.01:.005;
        }
        c.alpha_velocity=number(request.simple_velocity_relaxation,.7,"simple_velocity_relaxation");
        if(c.alpha_velocity>1.)throw std::invalid_argument("simple_velocity_relaxation must be in (0, 1]");
        c.alpha_pressure=.3;c.alpha_density=.3;
        c.gas_constant=tpmshx::model_coefficients::envelope_r_air;c.cf_anisotropy=0.;
        c.massflux_inlet=1;c.close_outlet_on_exit=1;
        c.envelope_mode=request.envelope_mode?request.envelope_mode:"raise";
        c.table_directory=control.table_directory;
        flag(request.require_enthalpy_update_on_temperature);
        for(const auto present:{request.energy_iterations.present,request.energy_sweeps.present,
                request.energy_omega.present,request.energy_update_tolerance.present,
                request.energy_coupled_tolerance.present,request.energy_equation_tolerance.present})flag(present);
        has_partial=request.energy_iterations.present || request.energy_sweeps.present || request.energy_omega.present
            || request.energy_update_tolerance.present || request.energy_coupled_tolerance.present
            || request.energy_equation_tolerance.present || request.require_enthalpy_update_on_temperature;
        const auto& h=request.model_h;
        const bool active_model_h=h.max_iterations || h.temperature_tolerance || h.q_relative_tolerance;
        if(active_model_h) {
            if(request.energy)
                throw std::invalid_argument("model-h iteration controls cannot be combined with energy options");
            if(has_partial || c.thermal_mode==2)
                throw std::invalid_argument("model-h iteration controls require an integral h(T) route");
        }
        if(has_partial) {
            if(!eos)throw std::invalid_argument("explicit full 2D energy controls require the existing true-h route");
            partial_energy={count(request.energy_iterations,defaults.max_iterations,1,"energy_iterations"),
                count(request.energy_sweeps,defaults.sweeps,0,"energy_sweeps"),
                number(request.energy_omega,defaults.omega,"energy_omega"),
                number(request.energy_update_tolerance,defaults.update_tolerance,"energy_update_tolerance"),
                {energy.algorithm,energy.temperature_update_tolerance,
                 number(request.energy_coupled_tolerance,defaults.coupled_energy_tolerance,"energy_coupled_tolerance"),
                 number(request.energy_equation_tolerance,defaults.equation_energy_tolerance,"energy_equation_tolerance"),
                 request.require_enthalpy_update_on_temperature}};
        }
    }
};
void validate_saved_experiment(const PlaneExperiment& settings,
    tpmshx_preparation_case_failure_v2* failure,const tpmshx_preparation_case_2d_v1* prepared=nullptr) {
    namespace preparation=tpmshx::preparation;
    const auto positive=[](double value) {return std::isfinite(value) && value>0.;};
    if (settings.topology>1 || settings.geometry_mode>2 || settings.domain_count<2 || settings.domain_count>3
            || settings.fluids[0]>3 || settings.fluids[1]>3
            || !positive(settings.cell_length_mm) || !positive(settings.wall_thickness_mm)
            || !std::isfinite(settings.delta_levelset)
            || !std::all_of(settings.domain_m,settings.domain_m+settings.domain_count,positive))
        throw std::invalid_argument("invalid saved experimental settings");
    if (prepared && (settings.topology!=prepared->input.topology
            || settings.fluids[0]!=prepared->sides[0].inlet.fluid
            || settings.fluids[1]!=prepared->sides[1].inlet.fluid))
        throw std::invalid_argument("saved experimental topology or fluids disagree with the prepared case");
    const auto geometry_mode=prepared?prepared->input.geometry_mode:settings.geometry_mode;
    const auto scope=preparation::df_experiment_scope(settings.topology,settings.fluids[0],settings.fluids[1],
        geometry_mode,settings.delta_levelset==0.,settings.cell_length_mm,settings.wall_thickness_mm,
        {settings.domain_m,settings.domain_count});
    if (!(scope&TPMSHX_DF_EXPERIMENT_LAYOUT))
        throw std::invalid_argument(preparation::experimental_layout_error);
    for (std::size_t side=0;side<2;++side) {
        flag(settings.configured_flow[side]);
        if (settings.configured_flow[side] && !prepared) continue;
        const double speed=prepared?prepared->sides[side].inlet.velocity_m_s:settings.velocity_m_s[side];
        if (!positive(speed)) throw std::invalid_argument("invalid saved experimental inlet velocity");
        if (settings.fluids[side]==3) continue;
        try {
            const auto selected=preparation::df_experiment_side(settings.topology,settings.fluids[side],
                settings.cell_length_mm,settings.wall_thickness_mm,speed,
                (scope&TPMSHX_DF_HX_TRANSFER)!=0).first;
            if (selected.scope) {
                if (settings.fluids[side]==2 || (scope&TPMSHX_DF_HX_TRANSFER)) {
                    if (!(scope&TPMSHX_DF_HX_DOMAIN))
                        throw std::invalid_argument(preparation::experimental_domain_error(side));
                } else if (!(scope&TPMSHX_DF_SYMMETRIC)) {
                    throw std::invalid_argument(preparation::experimental_symmetry_error(side));
                }
            }
        } catch (const preparation::DfExperimentError& problem) {
            if(failure) {
                failure->kind=1;
                failure->side=static_cast<uint32_t>(side);
                failure->cause_count=problem.velocity_window ? 2u : 1u;
                failure->causes[0].kind=1;
                boundary::message(failure->causes[0].message,sizeof(failure->causes[0].message),problem.what());
                if(problem.velocity_window) {
                    failure->causes[1].kind=1;
                    boundary::message(failure->causes[1].message,sizeof(failure->causes[1].message),
                                      "HX velocity outside application window");
                }
            }
            throw preparation::DfExperimentError("experimental calibration unavailable for active side "+
                std::string(side?"B":"A")+": "+problem.what(),problem.velocity_window);
        }
    }
}

bool same_experimental_reference(double mm,double m) {
    const double expected=mm*1e-3;
    // The archive's SI round trip can change a double by a few ULPs.
    return std::isfinite(m) && std::isfinite(expected)
        && std::abs(expected-m)<=8.*std::numeric_limits<double>::epsilon()*std::abs(expected);
}

}  // namespace

void admit_plane_experiment(const PlaneExperiment& settings, const tpmshx_preparation_case_2d_v1* prepared) {
    tpmshx_preparation_case_failure_v2 detail{};
    try {
        validate_saved_experiment(settings, &detail, prepared);
    } catch (const preparation::DfExperimentError& problem) {
        PlaneError error(problem.velocity_window ? 8 : 7, problem.what());
        error.detail = detail;
        throw error;
    }
}

SavedPlaneRun::SavedPlaneRun(const SavedPlane& saved, const PlaneRequest& request,
    const PlaneControl& control, const RunStateRecord* state) : saved_(saved), result_id_(control.result_id) {
    if (!control.cpu_threads) throw std::invalid_argument("stage run requires a positive CPU limit and result label");
    const auto& prepared = *saved.prepared;
    if (prepared.abi_version != TPMSHX_PREPARATION_CASE_ABI_VERSION || prepared.struct_size != sizeof(prepared)
        || prepared.input.abi_version != TPMSHX_PREPARATION_CASE_ABI_VERSION || prepared.input.struct_size != sizeof(prepared.input))
        throw std::invalid_argument("prepared stage ABI version or struct size is invalid");
    if (prepared.input.df_mode == 1) {
        const auto& settings = saved.experiment;
        admit_plane_experiment(settings);
        admit_plane_experiment(settings, &prepared);
        if (settings.delta_levelset != prepared.input.delta_levelset
            || !same_experimental_reference(settings.cell_length_mm, prepared.cell_length_m)
            || !same_experimental_reference(settings.wall_thickness_mm, prepared.wall_thickness_m))
            throw std::invalid_argument("saved experimental nominal geometry disagrees with the prepared case");
    }
    Packed2D packed(prepared, request, control, saved);
    config_ = packed.config;
    if (config_.table_directory) {
        table_directory_ = config_.table_directory;
        config_.table_directory = table_directory_.c_str();
    }
    if (config_.envelope_mode) {
        envelope_mode_ = config_.envelope_mode;
        config_.envelope_mode = envelope_mode_.c_str();
    }
    const auto& h = request.model_h;
    const auto* model_h = (h.max_iterations || h.temperature_tolerance || h.q_relative_tolerance) ? &h : nullptr;
    const auto* energy = model_h || packed.has_partial ? nullptr : &packed.energy;
    initialize(packed.shape.data(), packed.arrays.data(), packed.sizes.data(), energy, packed.has_partial ? &packed.partial_energy : nullptr,
               model_h, control, state);
}

int SavedPlaneRun::drive(tpmshx_checkpoint_due_v1 due, void* context) {
    bool advanced = false;
    for (;;) {
        const auto current = phase();
        if (current == Full2DPhase::completed) return TPMSHX_DRIVE_COMPLETED;
        if (current == Full2DPhase::cancelled) return TPMSHX_DRIVE_CANCELLED;
        if (current == Full2DPhase::failed) throw PlaneError(5, "native run is in the failed phase");
        if (advanced && due && (current == Full2DPhase::outer_boundary || current == Full2DPhase::ready_to_finish
                || (current >= Full2DPhase::flow_boundary && current <= Full2DPhase::refinement_boundary))) {
            const int decision = due(context);
            if (decision == 1) return TPMSHX_DRIVE_CHECKPOINT;
            if (decision != 0) throw PlaneError(5, "checkpoint predicate failed");
        }
        advance();
        advanced = true;
    }
}

OwnedCapture2D SavedPlaneRun::take_result() {
    if (phase() == Full2DPhase::cancelled) throw PlaneError(6, "compute cancelled by user");
    return capture_2d(*saved_.prepared, transfer(), config_, result_id_.c_str(),
                      saved_.inlet_recorded, saved_.range_captured);
}

bool plane_port_windows_fit(double cross_length,double inlet_center,
    double inlet_width,double outlet_center,double outlet_width) {
    const auto fits=[&](double center,double width) {
        return std::isfinite(center) && std::isfinite(width) && width>0.
            && tpmshx::grid::port_window_within(cross_length,center,width);
    };
    return std::isfinite(cross_length) && cross_length>0.
        && fits(inlet_center,inlet_width) && fits(outlet_center,outlet_width);
}
}  // namespace tpmshx::stages
