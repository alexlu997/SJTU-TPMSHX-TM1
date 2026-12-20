#include "tpmshx/full_2d.hpp"
#include "tpmshx/full_3d.hpp"
#include "tpmshx/port_check.hpp"
#include "tpmshx/model_coefficients.hpp"
#include "../../native/solver/closure_ranges.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

using namespace tpmshx;

void require_at(bool value,int line) {
    if(!value) throw std::runtime_error("side physics check failed at line "+std::to_string(line));
}
#define require(value) require_at((value),__LINE__)

void energy_model_cases() {
    EnthalpyEOS energy;
    PropertyEvaluator transport;
    for(auto fluid:{Fluid::air,Fluid::water}) {
        const auto model=EnergyRelation::integral_cp_T;
        const std::array<double,6> temperatures=fluid==Fluid::air
            ?std::array<double,6>{225.,250.,300.,500.,1000.,1100.}
            :std::array<double,6>{280.,300.,320.,340.,360.,363.15};
        for(double t:temperatures) {
            const auto reference=energy.evaluate_state(fluid,t,2e6,"model reference",model);
            for(double pressure:{2e5,2e6,8e6}) {
                const auto state=energy.evaluate_state(fluid,t,pressure,"model state",model);
                const auto properties=transport.evaluate(fluid,t,pressure);
                require(state.enthalpy==reference.enthalpy && state.cp==properties.cp
                        && state.conductivity==properties.k);
                const double step=1e-3;
                const double derivative=(energy.bracket_enthalpy(fluid,t+step,pressure,model)
                    -energy.bracket_enthalpy(fluid,t-step,pressure,model))/(2.*step);
                require(std::abs(derivative-state.cp)<1e-7*state.cp);
            }
        }
        // Fused products can leave roundoff at the enthalpy reference.
        require(std::abs(energy.bracket_enthalpy(fluid,300.,2e6,model))<1e-9);
        const auto implicit=energy.evaluate_state(fluid,350.,2e6,"default EOS");
        const auto explicit_eos=energy.evaluate_state(fluid,350.,2e6,"explicit EOS",EnergyRelation::eos_h_TP);
        require(implicit.enthalpy==explicit_eos.enthalpy && implicit.cp==explicit_eos.cp
                && implicit.conductivity==explicit_eos.conductivity);
    }
    bool rejected=false;
    try { energy.evaluate_state(Fluid::water,420.,2e5,"boiling model water",EnergyRelation::integral_cp_T); }
    catch(const WaterStateError&) { rejected=true; }
    require(rejected);
    rejected=false;
    try { energy.evaluate_state(Fluid::co2,350.,8e6,"invalid integral fluid",EnergyRelation::integral_cp_T); }
    catch(const std::invalid_argument&) { rejected=true; }
    require(rejected);

}

void energy_port_errors() {
    const std::array<double,4> widths{1.,1.,1.,1.};
    const GridView grid{2,3,4,{widths.data(),2},{widths.data(),3},{widths.data(),4}};
    std::vector<double> mask(12,1.);
    mask[7]=0.;
    Full2DSide plane{};
    plane.direction=0;
    plane.inlet_geometry=plane.outlet_geometry={mask.data()+5,3};
    Full3DSide volume{};
    volume.direction=0;
    volume.solver_axes={2,0,1};
    volume.inlet_opening=volume.outlet_opening={mask.data(),mask.size()};
    std::vector<double> mx(9,-0.), my(8,0.);
    std::array<std::vector<double>,3> mass{std::vector<double>(36,-0.),
        std::vector<double>(32),std::vector<double>(30)};
    const auto plane_error=[&] {return port_check::energy_error(grid,plane,mx,my);};
    const auto volume_error=[&] {return port_check::energy_error(grid,volume,mass);};
    require(!plane_error() && !volume_error());
    mx.back()=mass[0][30]=-1.;
    const std::string closed="candidate energy mass crosses a closed port face";
    const std::string inward="candidate energy has exterior inflow without a defined inlet state";
    require(plane_error()==closed && volume_error()==inward);
    mask[7]=1.;
    require(plane_error()==inward && volume_error()==inward);
    mx.back()=mass[0][30]=std::numeric_limits<double>::quiet_NaN();
    require(!plane_error() && !volume_error());
    mask[7]=0.;
    require(plane_error()==closed && volume_error()==closed);
    mx.back()=mass[0][30]=0.;
    my.front()=mass[1].front()=1.;
    const std::string non_port="candidate energy mass crosses a non-port boundary";
    require(plane_error()==non_port && volume_error()==non_port);

    my.front()=mass[1].front()=0.;
    plane.direction=3;
    volume.direction=5;
    volume.solver_axes={1,2,0};
    mask[1]=0.;
    plane.inlet_geometry=plane.outlet_geometry={mask.data(),2};
    volume.inlet_opening=volume.outlet_opening={mask.data(),6};
    // The low y face at x=1 and the low z face at (x=1, y=0) use mask entry 1.
    my[4]=mass[2][15]=-1.;
    require(plane_error()==closed && volume_error()==closed);
    my[4]=mass[2][15]=1.;
    require(plane_error()==closed && volume_error()==inward);
}

void coarse_bootstrap_f2_default() {
    // 3D coarse-grid bootstrap (full_3d.cpp) constructs its control from Full3DControl{}.simple.
    const auto coarse_f2 = Full3DControl{}.simple.convergence;
    require(coarse_f2.backflow_maximum == 0.);
    const double velocity[]{1.};
    SimpleF2Monitor monitor({{velocity, 1}, {}, {}}, coarse_f2, 1);
    const SimpleMassAudit tiny{1e-7, 1., 1., 1e-7, 1e-6, 1};
    const SimpleMassAudit one_percent{1e-7, 1., 1., 1e-7, .01, 1};
    const SimpleMassAudit zero{1e-7, 1., 1., 1e-7, 0., 1};
    require(!monitor.gates_hold(1e-5, tiny) && !monitor.gates_hold(1e-5, one_percent));
    require(monitor.gates_hold(1e-5, zero));
    require(monitor.submit(1, 1e-5, tiny, 0.) == SimpleStop::ongoing);
    require(monitor.submit(2, 1e-5, zero, 0.) == SimpleStop::ongoing);
    require(monitor.submit(3, 1e-5, zero, 0.) == SimpleStop::tol);
}

int main() {
    coarse_bootstrap_f2_default();
    energy_port_errors();
    energy_model_cases();
    try {
        closure_ranges::nu(Fluid::air,static_cast<Topology>(2),0,"nu","inlet","scalar",{});
        throw std::runtime_error("Nu range accepted topology 2");
    } catch (const std::invalid_argument& error) {
        require(std::string(error.what()).find("topology 2")!=std::string::npos);
    }
    auto rejects_fluid=[](auto query) {
        try {
            query(static_cast<Fluid>(4));
        } catch (const std::invalid_argument& error) {
            return std::string(error.what()).find("fluid 4")!=std::string::npos;
        }
        return false;
    };
    require(rejects_fluid([](Fluid fluid) { closure_ranges::fluid_name(fluid); }));
    require(rejects_fluid([](Fluid fluid) {
        closure_ranges::property(fluid,"cp",0,"property","inlet","scalar",{});
    }));
    require(rejects_fluid([](Fluid fluid) {
        closure_ranges::nu(fluid,Topology::diamond,0,"nu","inlet","scalar",{});
    }));
    require(Full3DControl{}.simple.gas_constant==model_coefficients::envelope_r_air);
    const std::array<Fluid,4> fluids{Fluid::air,Fluid::water,Fluid::sco2,Fluid::co2};
    for(auto a:fluids) for(auto b:fluids) {
        Full2DProblem planar{};planar.sides[0].fluid=a;planar.sides[1].fluid=b;
        planar.thermal_mode=Full2DThermalMode::true_h;
        const auto eos=resolve_full_2d_physics(planar);
        for(std::size_t side=0;side<2;++side) {
            const auto fluid=side?b:a;const auto& selected=eos[side];
            require(selected.transport_fluid==fluid);
            require(selected.energy==(uses_co2_eos(fluid)?EnergyRelation::eos_h_TP:EnergyRelation::integral_cp_T));
            require(selected.conductivity==(uses_co2_eos(fluid)?ConductivitySource::local_eos:ConductivitySource::prepared));
            require(selected.local_heat_transfer()==uses_co2_eos(fluid));
            if(!uses_co2_eos(fluid))
                require(selected.heat_transfer==HeatTransferSampling::outer_mean_inlet_reference);
        }
        if(!uses_co2_eos(a) && !uses_co2_eos(b))
            for(auto mode:{Full2DThermalMode::model_h,Full2DThermalMode::temperature}) {
                planar.thermal_mode=mode;
                for(const auto& selected:resolve_full_2d_physics(planar)) {
                    require(selected.energy==EnergyRelation::integral_cp_T);
                    require(selected.conductivity==ConductivitySource::prepared);
                    require(selected.heat_transfer==HeatTransferSampling::outer_mean_inlet_reference);
                }
            }

        Full3DInput spatial{};spatial.geometry.grid.nz=2;spatial.a.fluid=a;spatial.b.fluid=b;
        Full3DControl control;
        const bool co2=uses_co2_eos(a)||uses_co2_eos(b);
        const auto selected=resolve_full_3d_physics(spatial,control);
        const auto ordinary=co2?EnergyRelation::eos_h_TP:EnergyRelation::integral_cp_T;
        for(std::size_t side=0;side<2;++side) {
            const auto fluid=side?b:a;const auto& physics=selected[side];
            require(physics.energy==(co2 && !uses_co2_eos(fluid)?EnergyRelation::integral_cp_T:ordinary));
            require(physics.conductivity==(uses_co2_eos(fluid)?ConductivitySource::local_eos:ConductivitySource::outer_transport));
            require(physics.local_heat_transfer(false)==!uses_co2_eos(fluid));
            require(physics.local_heat_transfer(true));
            require(physics.current_flow_pressure_heat_transfer()==(fluid==Fluid::air));
        }
        if(co2) continue;
        spatial.geometry.asymmetric=true;
        for(const auto& physics:resolve_full_3d_physics(spatial,control))
            require(physics.energy==EnergyRelation::integral_cp_T);
        control.conservative=false;
        for(const auto& physics:resolve_full_3d_physics(spatial,control))
            require(physics.energy==EnergyRelation::integral_cp_T);
        control.force_cell_centered=false;
        for(const auto& physics:resolve_full_3d_physics(spatial,control))
            require(physics.energy==EnergyRelation::capacity_temperature);
        spatial.geometry.grid.nz=1;
        for(const auto& physics:resolve_full_3d_physics(spatial,control))
            require(physics.energy==EnergyRelation::integral_cp_T);
    }
    for(auto a:{Fluid::air,Fluid::water}) {
        Full3DInput single{};single.geometry.grid.nz=2;single.a.fluid=a;
        single.b.fluid=Fluid::co2;single.solve_b=false;
        Full3DControl control;control.conservative=false;
        const auto selected=resolve_full_3d_physics(single,control);
        require(selected[0].energy==EnergyRelation::integral_cp_T);
        require(selected[1].energy==EnergyRelation::prescribed_temperature);
        require(selected[1].conductivity==ConductivitySource::prescribed);
        require(selected[1].heat_transfer==HeatTransferSampling::prescribed);
    }
}
