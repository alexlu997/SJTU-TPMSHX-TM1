#include "stage/saved_plane.hpp"
#include "tpmshx/full_2d.hpp"
#include "tpmshx/full_2d_state.hpp"
#include "thermal/property_sampling_c_views.hpp"
#include "thermal/model_h_c_views.hpp"
#include "thermal/enthalpy_c_views.hpp"
#include "thermal/temperature_c_views.hpp"
#include "flow/simple_2d_c_views.hpp"
#include "thermal/closure_evidence_c_views.hpp"
#include <CoolProp/Exceptions.h>
#include <cmath>
#include <memory>

namespace tpmshx::stages {
using Array=tpmshx_model_h_array_v1;
using Vector=std::vector<double>;
Array array(const Vector& x) { return {x.data(),x.size()}; }
struct PlaneBuffers {
    std::vector<tpmshx_model_h_iteration_record_v1> model_h_iterations;
    std::vector<std::vector<tpmshx_model_h_linear_step_v1>> model_h_linear_steps;
    Full2DResult result;
    Vector dx,dy,epsilon;
    std::array<Vector,2> inlet,outlet,momentum;
    std::array<std::vector<tpmshx_model_h_check_v1>,2> finishing;
    std::array<std::vector<tpmshx_model_h_linear_step_v1>,2> plane_linear_steps;
    std::array<std::vector<PlanePressureStep>,2> pressure;
    std::array<std::vector<const char*>,2> envelope;
    std::vector<PlaneOuterStep> outer;
    std::vector<tpmshx_energy_result_v1> energy_outer;
    tpmshx_energy_effective_settings_v1 energy_settings{};
    std::vector<tpmshx_energy_effective_settings_v1> energy_outer_settings;
    std::vector<tpmshx_range_observation_v1> ranges,last_ranges;
    std::vector<tpmshx_property_sample_v1> property_sampling;
};
static void flag(uint32_t value) {
    if (value>1) throw std::invalid_argument("full2D flags must be zero or one");
}
bool cancel(void* context) {
    const auto* cb=static_cast<const PlaneCallbacks*>(context);
    return cb && cb->cancel && cb->cancel(cb->context)!=0;
}
void progress(void* context,std::size_t iteration,std::size_t total) {
    const auto* cb=static_cast<const PlaneCallbacks*>(context);
    if (cb && cb->progress) cb->progress(cb->context,iteration,total);
}
void residual(void* context,std::size_t side,std::size_t iteration,double value) {
    const auto* cb=static_cast<const PlaneCallbacks*>(context);
    if (cb && cb->residual) cb->residual(cb->context,side,iteration,value);
}
void thermal(PlaneThermal& o,PlaneBuffers& owner,const Full2DThermalState& t,
             std::size_t stage,Full2DThermalMode mode) {
    o.mode=static_cast<uint32_t>(mode);
    std::visit([&](const auto& r) {
        o.stop=static_cast<uint32_t>(r.stop); o.iterations=r.iterations; o.residual=r.residual; o.q_b=r.q_b;
    },t.result);
    for (std::size_t k=0;k<3;++k) o.temperature[k]=array(t.temperature[k]);
    for (std::size_t k=0;k<2;++k) {
        o.hv[k]=array(t.hv[k]); o.conductivity[k]=array(t.conductivity[k]); o.pressure[k]=array(t.pressure[k]);
        o.rho_cp[k]=array(t.rho_cp[k]); o.mass_x[k]=array(t.mass_x[k]); o.mass_y[k]=array(t.mass_y[k]);
        o.inlet_capacity[k]=array(t.inlet_capacity[k]);
    }
    o.solid_conductivity=array(t.solid_conductivity); o.enthalpy[0]=array(t.h_a); o.enthalpy[1]=array(t.h_b);
    if (const auto* m=std::get_if<ModelHResult2D>(&t.result)) {
        model_h_c_views::plane(o.model_h,owner.finishing[stage],owner.plane_linear_steps[stage],*m);
        o.model_h.finishing_checks=owner.finishing[stage].data(); o.model_h.finishing_count=owner.finishing[stage].size();
    } else if (const auto* h=std::get_if<EnthalpyResult>(&t.result)) o.true_h=enthalpy_c_view(*h);
}
void fill(PlaneRaw& o,PlaneBuffers& owner,const Full2DProblem& p) {
    const auto& r=owner.result;
    o.cancelled=r.cancelled; o.iterations=r.iterations;
    if (r.cancelled) return;
    append_property_samples(owner.property_sampling,r.thermal.property_sampling);
    for(const auto& flow:r.flow) append_property_samples(owner.property_sampling,flow.property_sampling);
    append_property_samples(owner.property_sampling,r.property_sampling);
    if(r.refined) append_property_samples(owner.property_sampling,r.refined->thermal.property_sampling);
    o.converged=r.converged; o.outer_converged=r.outer_converged; o.post_after_last_thermal=r.post_after_last_thermal;
    o.simple_ok=r.simple_ok; o.thermal_ok=r.thermal_ok; o.envelope_ok=r.envelope_ok;
    o.pair_balance_ok=r.pair_balance_ok; o.model_balance_ok=r.model_balance_ok;
    owner.dx.assign(p.grid.dx.data,p.grid.dx.data+p.grid.dx.size);
    owner.dy.assign(p.grid.dy.data,p.grid.dy.data+p.grid.dy.size);
    owner.epsilon.assign(p.total_porosity.data,p.total_porosity.data+p.total_porosity.size);
    for (std::size_t side=0;side<2;++side) {
        const auto& f=r.flow[side]; auto& d=o.flow[side];
#define COPY_ARRAY(name) d.name=array(f.name)
        COPY_ARRAY(dx); COPY_ARRAY(dy); COPY_ARRAY(u); COPY_ARRAY(v); COPY_ARRAY(pressure); COPY_ARRAY(pressure_correction);
        COPY_ARRAY(d_u); COPY_ARRAY(d_v); COPY_ARRAY(density); COPY_ARRAY(inlet_velocity); COPY_ARRAY(viscosity);
        COPY_ARRAY(effective_viscosity); COPY_ARRAY(temperature); COPY_ARRAY(epsilon); COPY_ARRAY(uc); COPY_ARRAY(vc);
        COPY_ARRAY(absolute_pressure); COPY_ARRAY(mass_x); COPY_ARRAY(mass_y);
#undef COPY_ARRAY
        d.reference_pressure=f.reference_pressure; d.taper_flux_scale=f.taper_flux_scale;
        d.result=simple_2d_c_view(f.result,f.massflux_target);
        d.history[0]=array(f.history.legacy); d.history[1]=array(f.history.local_mass); d.history[2]=array(f.history.global_mass);
        for (const auto& h:f.history.momentum) {
            owner.momentum[side].push_back(static_cast<double>(h.iteration)); owner.momentum[side].push_back(h.residual.maximum);
            for (const auto& values:{h.residual.numerator,h.residual.denominator,h.residual.component})
                owner.momentum[side].insert(owner.momentum[side].end(),values.begin(),values.begin()+2);
        }
        d.history[3]=array(owner.momentum[side]);
        if (f.pressure_state) {
            const auto& s=*f.pressure_state;
            d.inlet_pressure={1,static_cast<uint32_t>(s.passed),s.specified_Pa,s.realized_Pa,s.outlet_Pa,
                s.outlet_gauge_Pa,s.minimum_Pa,s.relative_error,s.relative_tolerance,s.definition.c_str()};
        }
        for (const auto& h:f.pressure_iterations) owner.pressure[side].push_back({h.stage.c_str(),h.anchor_Pa,
            static_cast<uint32_t>(h.estimate_Pa2.has_value()),static_cast<uint32_t>(h.relative_error.has_value()),
            static_cast<uint32_t>(h.target_Pa2.has_value()),static_cast<uint32_t>(h.step_fraction.has_value()),
            h.estimate_Pa2.value_or(0.),h.relative_error.value_or(0.),h.target_Pa2.value_or(0.),h.step_fraction.value_or(0.),
            h.method?h.method->c_str():nullptr});
        d.pressure_iterations=owner.pressure[side].data(); d.pressure_iteration_count=owner.pressure[side].size();
        d.envelope_valid=r.envelope[side].valid;
        for (const auto& reason:r.envelope[side].reasons) owner.envelope[side].push_back(reason.c_str());
        d.envelope_reasons=owner.envelope[side].data(); d.envelope_reason_count=owner.envelope[side].size();
        o.density[side]=array(r.density[side]); o.viscosity[side]=array(r.viscosity[side]); o.rho_cp[side]=array(r.rho_cp[side]);
        o.pressure_drop[side]=r.pressure_drop[side]; o.outlet_temperature[side]=r.outlet_temperature[side];
        o.inlet_mass[side]=r.inlet_mass[side]; o.duty[side]=r.duty[side];
        const auto& s=p.sides[side];
        owner.inlet[side].assign(s.inlet_profile.data,s.inlet_profile.data+s.inlet_profile.size);
        owner.outlet[side].assign(s.outlet_profile.data,s.outlet_profile.data+s.outlet_profile.size);
    }
    thermal(o.main,owner,r.thermal,0,p.thermal_mode);
    o.main.nx=p.grid.nx; o.main.ny=p.grid.ny; o.main.dx=array(owner.dx); o.main.dy=array(owner.dy);
    o.main.epsilon=array(owner.epsilon);
    for (std::size_t side=0;side<2;++side) {
        o.main.uc[side]=array(r.flow[side].uc); o.main.vc[side]=array(r.flow[side].vc);
        o.main.inlet_profile[side]=array(owner.inlet[side]); o.main.outlet_profile[side]=array(owner.outlet[side]);
    }
    if (r.refined) {
        const auto& f=*r.refined;
        o.have_fine=1; o.fine_accepted=f.accepted; o.fine_extrapolated=f.extrapolated; o.fine_warning=f.warning;
        thermal(o.fine,owner,f.thermal,1,p.thermal_mode);
        o.fine.nx=f.dx.size(); o.fine.ny=f.dy.size(); o.fine.dx=array(f.dx); o.fine.dy=array(f.dy); o.fine.epsilon=array(f.epsilon);
        for (std::size_t side=0;side<2;++side) {
            o.fine.uc[side]=array(f.uc[side]); o.fine.vc[side]=array(f.vc[side]);
            o.fine.inlet_profile[side]=array(f.inlet_profile[side]); o.fine.outlet_profile[side]=array(f.outlet_profile[side]);
            o.fine_duty[side]=f.duty[side]; o.extrapolated_duty[side]=f.extrapolated_duty[side];
        }
    }
    const auto append_model_h_record=[&](const ModelHIterationSettings& settings,
            const std::optional<ModelHCoupledCallRecord>& call,std::size_t outer_idx,bool refined) {
        auto rec=model_h_c_views::iteration_record(settings,outer_idx,0,refined);
        owner.model_h_linear_steps.emplace_back();
        if(call) {
            rec.total_krylov_steps=call->total_krylov_steps;
            rec.max_step_krylov_steps=call->max_step_krylov_steps;
            rec.factorizations=call->factorizations;
            rec.max_step_true_residual=call->max_step_true_residual;
            auto& steps=owner.model_h_linear_steps.back();
            steps.reserve(call->linear_steps.size());
            for(const auto& st:call->linear_steps) {
                steps.push_back({st.newton_step,st.krylov_steps,static_cast<uint32_t>(st.rebuilt),
                    static_cast<uint32_t>(st.rebuild_reason),st.row_scale_min,st.row_scale_max,
                    st.true_residual,st.alpha,st.factor_nnz});
            }
            rec.linear_steps=steps.data();
            rec.linear_step_count=steps.size();
        }
        owner.model_h_iterations.push_back(rec);
    };
    owner.model_h_linear_steps.reserve(r.outer_history.size()+1);
    for (const auto& h:r.outer_history) {
        if(h.model_h_iterations) append_model_h_record(*h.model_h_iterations,h.model_h_coupled_call,h.iteration,false);
        owner.outer.push_back({h.iteration,h.thermal_iterations,
        static_cast<uint32_t>(h.thermal_converged),static_cast<uint32_t>(h.outer_converged),
        {h.relative_density_change[0],h.relative_density_change[1]},
        {h.temperature_change[0],h.temperature_change[1],h.temperature_change[2]}});
        owner.energy_outer.push_back({static_cast<uint32_t>(h.enthalpy_algorithm.value_or(EnthalpyAlgorithm::temperature_sou)),
            h.thermal_temperature_update.has_value()?1u:0u,h.thermal_temperature_update.value_or(0.),
            h.thermal_picard_relaxation.value_or(1.)});
        auto settings=owner.energy_settings;
        settings.available=h.enthalpy_algorithm.has_value();
        owner.energy_outer_settings.push_back(settings);
    }
    if(r.refined && r.refined->thermal.model_h_iterations)
        append_model_h_record(*r.refined->thermal.model_h_iterations,r.refined->thermal.model_h_coupled_call,
            r.iterations>0?r.iterations-1:0,true);
    o.outer_history=owner.outer.data(); o.outer_history_count=owner.outer.size();
    o.q_total=r.q_total; o.q_solid=r.q_solid; o.energy_imbalance=r.energy_imbalance;
    for (std::size_t side=0;side<2;++side) o.nu_observations[side]=nu_observation_view(r.nu_observations[side]);
    for (const auto& record:r.range_observations) {
        owner.ranges.push_back(range_observation_view(record));
        owner.last_ranges.push_back(last_range_observation_view(record));
    }
    o.range_observations=owner.ranges.data(); o.range_observation_count=owner.ranges.size();
}
void prepare(const size_t* shape,const double* const* arrays,const size_t* sizes,
    const PlaneConfig* config,const tpmshx_energy_options_v1* energy,
    const PlaneEnergyControl* explicit_energy,
    const tpmshx_model_h_iteration_options_v1* model_h,
    const PlaneCallbacks* callbacks,Full2DProblem& p,Full2DControl& control) {
    if(!shape || !arrays || !sizes || !config)throw std::invalid_argument("null full2D argument");
    const auto& c=*config;
    for (auto value:{c.asymmetric,c.have_solid_seed,c.pressure_shooting,c.spatial_geometry,
                    c.massflux_inlet,c.close_outlet_on_exit}) flag(value);
    const auto v=[&](std::size_t i) { return ArrayView<const double>{arrays[i],sizes[i]}; };
    p.grid={shape[0],shape[1],1,v(0),v(1),v(2)};
    p.fluid_conductivity={v(3),v(4)}; p.solid_conductivity=v(5); p.total_porosity=v(6);
    p.area_density=v(7); p.hydraulic_diameter=v(8); p.cell_length=v(9);
    p.nu_geometry_ratio=v(28);
    p.topology=static_cast<Topology>(c.topology); p.thermal_mode=static_cast<Full2DThermalMode>(c.thermal_mode);
    p.asymmetric=c.asymmetric; p.reference_cell_length=c.reference_cell_length; p.reference_porosity=c.reference_porosity;
    p.split_a=c.split_a; p.sco2_nu_multiplier=c.sco2_nu_multiplier;
    p.spatial_geometry=c.spatial_geometry;
    if (c.have_solid_seed) p.initial_solid_temperature=c.solid_seed;
    for (std::size_t side=0;side<2;++side) {
        const auto& s=c.sides[side]; flag(s.uniform_inlet); const std::size_t a=10+9*side;
        p.sides[side]={static_cast<Fluid>(s.fluid),static_cast<int>(s.direction),
            s.inlet_temperature,s.inlet_pressure,s.inlet_velocity,s.initial_viscosity,s.seed_permeability,s.seed_forchheimer,
            v(a),v(a+1),v(a+2),v(a+3),v(a+4),v(a+5),v(a+6),v(a+7),v(a+8),
            s.inlet_lo,s.inlet_hi,s.outlet_lo,s.outlet_hi,s.uniform_inlet!=0,
            s.side_area_density,s.side_hydraulic_diameter,s.reference_area_density,s.reference_hydraulic_diameter};
    }
    control.flow={c.simple_iterations,c.simple_sweeps,c.alpha_velocity,c.alpha_pressure,c.alpha_density,0.,c.gas_constant,
        c.cf_anisotropy,true,c.massflux_inlet!=0,c.close_outlet_on_exit!=0,
        {c.f2.momentum_tolerance,c.f2.local_mass_tolerance,c.f2.global_mass_tolerance,c.f2.backflow_maximum,
         c.f2.velocity_check_tolerance,c.f2.stall_ratio,c.f2.confirmations,c.f2.momentum_interval,c.f2.stall_window}};
    control.outer_iterations=c.outer_iterations; control.thermal_iterations=c.thermal_iterations;
    control.outer_temperature_tolerance=c.outer_temperature_tolerance; control.outer_density_tolerance=c.outer_density_tolerance;
    control.outer_relaxation=c.outer_relaxation; control.thermal_q_tolerance=c.thermal_q_tolerance;
    control.pressure_shooting=c.pressure_shooting;
    if(model_h)control.model_h_iterations=model_h_c_views::iteration_options(*model_h);
    control.envelope_mode=c.envelope_mode?c.envelope_mode:"raise";
    control.enthalpy=full_enthalpy_control(2,energy ? energy_algorithm(*energy) : default_enthalpy_algorithm,
        p.sides[0].fluid==Fluid::water || p.sides[1].fluid==Fluid::water);
    control.enthalpy.max_iterations=c.thermal_iterations;
    control.enthalpy.update_tolerance=c.enthalpy_update_tolerance;
    if(energy)apply_energy_options(control.enthalpy,*energy);
    if(explicit_energy) {
        const auto& e=*explicit_energy;
        if(p.thermal_mode!=Full2DThermalMode::true_h)
            throw std::invalid_argument("explicit full 2D energy controls require the existing true-h route");
        if(!e.max_iterations || !std::isfinite(e.omega) || e.omega<=0. || e.omega>1.
            || !std::isfinite(e.update_tolerance) || e.update_tolerance<=0.)
            throw std::invalid_argument("invalid explicit full 2D thermal controls");
        control.thermal_iterations=control.enthalpy.max_iterations=e.max_iterations;
        control.enthalpy.sweeps=e.sweeps; control.enthalpy.omega=e.omega;
        control.enthalpy.update_tolerance=e.update_tolerance;
        apply_energy_options(control.enthalpy,e.energy);
    }
    control.cancel=cancel; control.progress=progress; control.residual=residual;
    control.context=const_cast<PlaneCallbacks*>(callbacks);
}

template<class Work> static decltype(auto) plane_work(Work&& work) {
    try {
        return work();
    } catch (const WaterStateError& error) { throw PlaneError(2, error.what()); }
    catch (const ChokedFlowError& error) { throw PlaneError(4, error.what()); }
    catch (const CoolProp::CoolPropBaseError& error) { throw PlaneError(1, error.what()); }
    catch (const std::invalid_argument& error) { throw PlaneError(1, error.what()); }
    catch (const std::domain_error& error) { throw PlaneError(3, error.what()); }
    catch (const std::exception& error) { throw PlaneError(5, error.what()); }
    catch (...) { throw PlaneError(5, "unexpected full2D native exception"); }
}

struct SavedPlaneRun::Impl {
    PlaneCallbacks callbacks{};
    Full2DProblem data{};
    Full2DControl control{};
    std::vector<Vector> storage;
    std::unique_ptr<Full2DRun> run;
    Impl(const size_t* shape,const double* const* arrays,const size_t* sizes,
    const PlaneConfig* config,const tpmshx_energy_options_v1* energy,
    const PlaneEnergyControl* explicit_energy,
    const tpmshx_model_h_iteration_options_v1* model_h,
    const PlaneCallbacks* callbacks,size_t cpu_threads) {
        if((energy!=nullptr)+(explicit_energy!=nullptr)+(model_h!=nullptr)>1)
            throw std::invalid_argument("conflicting full energy options");
        if(callbacks)this->callbacks=*callbacks;
        prepare(shape,arrays,sizes,config,energy,explicit_energy,model_h,
            callbacks?&this->callbacks:nullptr,data,control);
        if(!cpu_threads)throw std::invalid_argument("CPU thread count must be positive");
        control.enthalpy.cpu_threads=cpu_threads;
        storage.reserve(29);
        const auto copy=[&](ArrayView<const double>& field) {
            if(field.size && !field.data)throw std::invalid_argument("null full 2D input array");
            if(field.size)storage.emplace_back(field.data,field.data+field.size);else storage.emplace_back();
            field={storage.back().data(),storage.back().size()};
        };
        for(auto* field:{&data.grid.dx,&data.grid.dy,&data.grid.dz,&data.fluid_conductivity[0],
            &data.fluid_conductivity[1],&data.solid_conductivity,&data.total_porosity,&data.area_density,
            &data.hydraulic_diameter,&data.cell_length,&data.nu_geometry_ratio})copy(*field);
        for(auto& side:data.sides)
            for(auto* field:{&side.row_permeability,&side.row_forchheimer,&side.permeability,&side.forchheimer,
                &side.inlet_geometry,&side.outlet_geometry,&side.inlet_profile,&side.outlet_profile,&side.outlet_u_fraction})copy(*field);
    }
};
PlaneEnergyState energy_state(const Full2DThermalState& state) {
    PlaneEnergyState out{};
    const auto* e=std::get_if<EnthalpyResult>(&state.result);
    if(!e)return out;
    out.energy=energy_c_view(*e);
    out.available=e->stop!=EnthalpyStop::cancelled
        && e->final_audit.has_value();
    if(out.available)for(std::size_t s=0;s<2;++s) {
        out.actual_conductivity[s]=array(state.actual_conductivity[s]);
        for(std::size_t f=0;f<6;++f)out.boundary_power[s][f]=array(state.enthalpy_boundary_power[s][f]);
    }
    return out;
}
PlaneRaw::~PlaneRaw() = default;
SavedPlaneRun::~SavedPlaneRun() = default;
void SavedPlaneRun::ImplDeleter::operator()(Impl* p) const noexcept { delete p; }

void SavedPlaneRun::initialize(const size_t* shape, const double* const* arrays, const size_t* sizes,
    const tpmshx_energy_options_v1* energy, const PlaneEnergyControl* explicit_energy,
    const tpmshx_model_h_iteration_options_v1* model_h, const PlaneControl& host, const RunStateRecord* state) {
    plane_work([&] {
        impl_.reset(new Impl(shape, arrays, sizes, &config_, energy, explicit_energy, model_h,
                             &host.callbacks, host.cpu_threads));
        auto& data = impl_->data;
        auto& control = impl_->control;
        if (state) {
            auto restored = import_full_2d_state(data, control, *state);
            impl_->run = std::make_unique<Full2DRun>(data, control, restored);
        } else {
            impl_->run = std::make_unique<Full2DRun>(data, control);
        }
    });
}

Full2DPhase SavedPlaneRun::phase() const { return impl_->run->phase(); }
Full2DPhase SavedPlaneRun::advance() { return plane_work([&] { return impl_->run->advance_step(); }); }

RunStateRecord SavedPlaneRun::snapshot() const {
    return plane_work([&] { return export_full_2d_state(impl_->data, impl_->control, impl_->run->snapshot()); });
}

std::unique_ptr<PlaneRaw> SavedPlaneRun::transfer() {
    return plane_work([&] {
        auto out = std::make_unique<PlaneRaw>();
        out->buffers = std::make_unique<PlaneBuffers>();
        auto& owner = *out->buffers;
        owner.result = impl_->run->take_result();
        const auto& r = owner.result;
        const auto* h = std::get_if<EnthalpyResult>(&r.thermal.result);
        owner.energy_settings = energy_settings_c_view(impl_->control.enthalpy,
            !r.cancelled && h && h->stop != EnthalpyStop::cancelled);
        fill(*out, owner, impl_->data);
        out->settings = {owner.energy_settings, owner.energy_settings,
            owner.energy_outer_settings.data(), owner.energy_outer_settings.size()};
        out->update_scale = energy_update_scale_c_view(h);
        out->energy.main = energy_state(r.thermal);
        if (r.refined) out->energy.fine = energy_state(r.refined->thermal);
        out->energy.outer = owner.energy_outer.data();
        out->energy.outer_count = owner.energy_outer.size();
        const auto ledger = [](const Full2DThermalState& t, tpmshx_model_enthalpy_evidence_v1& temperature,
                               tpmshx_physical_heat_ledger_v1& heat) {
            if (t.physical_audit) {
                heat = physical_ledger_c_view(*t.physical_audit, 2);
                if (!t.temperature_algorithm.empty())
                    temperature = model_enthalpy_c_view(*t.physical_audit, t.temperature_cp_coefficients,
                                                         t.temperature_algorithm.c_str(), 2);
            }
        };
        ledger(r.thermal, out->temperature.main, out->ledgers.main);
        if (r.refined) ledger(r.refined->thermal, out->temperature.fine, out->ledgers.fine);
        out->last_ranges = {owner.last_ranges.data(), owner.last_ranges.size()};
        out->sampling = {owner.property_sampling.data(), owner.property_sampling.size()};
        out->model_h = {owner.model_h_iterations.data(), owner.model_h_iterations.size()};
        for (std::size_t side = 0; side < 2; ++side) {
            const auto& value = r.flow[side].result;
            if (value.iterations) out->methods[side] = {value.fixed_density_acceleration
                ? "simple_2d_fixed_density_anderson_v1" : "simple_2d_v1", value.iterations,
                value.acceleration_attempts, value.acceleration_accepted};
        }
        return out;
    });
}
}  // namespace tpmshx::stages
