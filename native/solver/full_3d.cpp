#include "tpmshx/full_3d.hpp"
#include "tpmshx/port_check.hpp"
#include "tpmshx/conservative_energy.hpp"
#include "tpmshx/model_coefficients.hpp"
#include "tpmshx/thread_pool.hpp"
#include "eos_pt_table.hpp"
#include "true_h_preparation.hpp"
#include "model_h_common.hpp"
#include "full_3d_fields.hpp"
#include "checkpoint_flow_3d.hpp"
#include "full_3d_thermal_controls.hpp"
#include "closure_ranges.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <future>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace tpmshx {
namespace {
using Values = std::vector<double>;
using Faces = std::array<Values,3>;
template <typename T> ArrayView<const double> view(const T& x) { return {x.data(),x.size()}; }
ArrayView<double> writable(Values& x) { return {x.data(),x.size()}; }
std::array<ArrayView<const double>,3> views(const Faces& x) {
    return {view(x[0]),view(x[1]),view(x[2])};
}
std::size_t product(std::size_t a,std::size_t b) {
    if (!a || !b || a>std::numeric_limits<std::size_t>::max()/b)
        throw std::invalid_argument("invalid full 3D grid extent");
    return a*b;
}
std::array<std::size_t,3> shape(const GridView& g) { return {g.nx,g.ny,g.nz}; }
std::size_t index(const std::array<std::size_t,3>& n,std::size_t i,std::size_t j,std::size_t k) {
    return (i*n[1]+j)*n[2]+k;
}
std::size_t index(const std::array<std::size_t,3>& n,const std::array<std::size_t,3>& p) {
    return index(n,p[0],p[1],p[2]);
}
void extent(ArrayView<const double> a,std::size_t n,bool positive=false,bool nonnegative=false) {
    if (!a.data || a.size!=n) throw std::invalid_argument("full 3D array extent mismatch");
    for (std::size_t p=0;p<n;++p)
        if (!std::isfinite(a[p]) || (positive && a[p]<=0.) || (nonnegative && a[p]<0.))
            throw std::invalid_argument("invalid full 3D field coefficient");
}
bool finite(const Values& v) {
    return std::all_of(v.begin(),v.end(),[](double x){return std::isfinite(x);});
}
double sum(ArrayView<const double> v) { return std::accumulate(v.data,v.data+v.size,0.); }
double average(const Values& v) { return std::accumulate(v.begin(),v.end(),0.)/v.size(); }
double cell_average(const GridView& g,const Values& field) {
    double numerator=0.,denominator=0.; const auto n=shape(g);
    for(std::size_t i=0;i<g.nx;++i) for(std::size_t j=0;j<g.ny;++j) for(std::size_t k=0;k<g.nz;++k) {
        const double volume=g.dx[i]*g.dy[j]*g.dz[k];
        numerator+=field[index(n,i,j,k)]*volume; denominator+=volume;
    }
    return numerator/denominator;
}
GridView grid(const Full3DFlowState& s) {
    return {s.widths[0].size(),s.widths[1].size(),s.widths[2].size(),
            view(s.widths[0]),view(s.widths[1]),view(s.widths[2])};
}
Faces empty_faces(const GridView& g) {
    return {Values((g.nx+1)*g.ny*g.nz),Values(g.nx*(g.ny+1)*g.nz),Values(g.nx*g.ny*(g.nz+1))};
}
Values to_solver(const GridView& real,const Full3DSide& side,ArrayView<const double> field) {
    const auto rn=shape(real);
    const std::array<std::size_t,3> sn{rn[side.solver_axes[0]],rn[side.solver_axes[1]],rn[side.solver_axes[2]]};
    Values out(field.size);
    for(std::size_t i=0;i<sn[0];++i) for(std::size_t j=0;j<sn[1];++j) for(std::size_t k=0;k<sn[2];++k) {
        std::array<std::size_t,3> p{};
        p[side.solver_axes[0]]=i; p[side.solver_axes[1]]=(side.direction%2 ? sn[1]-1-j:j);
        p[side.solver_axes[2]]=k;
        out[index(sn,i,j,k)]=field[index(rn,p)];
    }
    return out;
}
Values to_real(const GridView& real,const Full3DSide& side,ArrayView<const double> field,
               int staggered_axis=-1,double sign=1.) {
    auto rn=shape(real);
    if(staggered_axis>=0) ++rn[side.solver_axes[static_cast<std::size_t>(staggered_axis)]];
    const std::array<std::size_t,3> sn{rn[side.solver_axes[0]],rn[side.solver_axes[1]],rn[side.solver_axes[2]]};
    Values out(field.size);
    for(std::size_t i=0;i<sn[0];++i) for(std::size_t j=0;j<sn[1];++j) for(std::size_t k=0;k<sn[2];++k) {
        std::array<std::size_t,3> p{};
        p[side.solver_axes[0]]=i; p[side.solver_axes[1]]=(side.direction%2 ? sn[1]-1-j:j);
        p[side.solver_axes[2]]=k;
        out[index(rn,p)]=sign*field[index(sn,i,j,k)];
    }
    return out;
}
}  // namespace

namespace detail {
void update_real(const GridView& real,const Full3DSide& side,Full3DFlowState& state) {
    const auto g=grid(state); const auto sn=shape(g); const std::size_t count=g.nx*g.ny*g.nz;
    const Values* components[]{&state.u,&state.v,&state.w};
    for(std::size_t d=0;d<3;++d) {
        const double sign=(d==1 && side.direction%2) ? -1.:1.;
        const auto real_axis=static_cast<std::size_t>(side.solver_axes[d]);
        state.face_velocity_real[real_axis]=to_real(real,side,view(*components[d]),static_cast<int>(d),sign);
        Values cc(count); auto fs=sn; ++fs[d];
        for(std::size_t i=0;i<g.nx;++i) for(std::size_t j=0;j<g.ny;++j) for(std::size_t k=0;k<g.nz;++k) {
            std::array<std::size_t,3> p{i,j,k},next=p; ++next[d];
            cc[index(sn,p)]=.5*((*components[d])[index(fs,p)]+(*components[d])[index(fs,next)]);
        }
        state.velocity_real[real_axis]=to_real(real,side,view(cc),-1,sign);
    }
    Values absolute=state.pressure;
    for(double& p:absolute) p+=state.pressure_reference;
    state.pressure_real=to_real(real,side,view(absolute));
    state.density_real=to_real(real,side,view(state.density));
}
}  // namespace detail

namespace {
using detail::update_real;
Values multiply(ArrayView<const double> a,ArrayView<const double> b) {
    Values out(a.size); for(std::size_t p=0;p<a.size;++p) out[p]=a[p]*b[p]; return out;
}
Faces mass_faces(const GridView& g,const Faces& velocity,ArrayView<const double> epsilon,
                 const Values& rho) {
    auto out=empty_faces(g); const auto coefficient=multiply(epsilon,view(rho));
    simple_face_mass_flux(3,g,{view(velocity[0]),view(velocity[1]),view(velocity[2])},view(coefficient),
        {writable(out[0]),writable(out[1]),writable(out[2])});
    return out;
}
// Enumerate a physical boundary in its native transverse C order. No mask is
// multiplied here: SIMPLE's face-average velocity already contains open area.
template<typename F> void boundary(const GridView& g,int axis,bool high,F operation) {
    const auto n=shape(g); auto fn=n; ++fn[axis];
    const std::array<ArrayView<const double>,3> widths{g.dx,g.dy,g.dz};
    std::array<int,2> cross{}; int next=0;
    for(int d=0;d<3;++d) if(d!=axis) cross[next++]=d;
    std::size_t face_index=0;
    for(std::size_t i=0;i<n[cross[0]];++i) for(std::size_t j=0;j<n[cross[1]];++j) {
        std::array<std::size_t,3> cell{},face{};
        cell[cross[0]]=face[cross[0]]=i; cell[cross[1]]=face[cross[1]]=j;
        cell[axis]=high?n[axis]-1:0; face[axis]=high?n[axis]:0;
        operation(face_index++,index(n,cell),index(fn,face),widths[cross[0]][i]*widths[cross[1]][j]);
    }
}
Values inlet_capacity(const GridView& g,int direction,const Faces& velocity,
                      ArrayView<const double> epsilon,const Values& rho,double cp) {
    const int axis=direction/2; const bool reverse=direction%2;
    Values result(rho.size()/shape(g)[axis]);
    boundary(g,axis,reverse,[&](std::size_t q,std::size_t p,std::size_t f,double area) {
        result[q]=epsilon[p]*rho[p]*cp*velocity[axis][f]*area*(reverse?-1.:1.);
    });
    return result;
}
}  // namespace

namespace detail {
void balance_outflow(const GridView& g,int direction,Faces& velocity,const Values& coefficient) {
    const int axis=direction/2; const bool reverse=direction%2; double low=0.,high=0.;
    boundary(g,axis,false,[&](std::size_t,std::size_t p,std::size_t f,double area) {
        low+=coefficient[p]*velocity[axis][f]*area;
    });
    boundary(g,axis,true,[&](std::size_t,std::size_t p,std::size_t f,double area) {
        high+=coefficient[p]*velocity[axis][f]*area;
    });
    const double inlet=reverse?high:low,outlet=reverse?low:high;
    if(std::abs(outlet)<1e-12*(std::abs(inlet)+1e-30)) return;
    const double scale=inlet/outlet;
    if(!std::isfinite(scale) || scale<=0.) return;
    boundary(g,axis,!reverse,[&](std::size_t,std::size_t,std::size_t f,double) { velocity[axis][f]*=scale; });
}
}  // namespace detail

namespace {
using detail::balance_outflow;
std::optional<PressurePortState> inlet_state(const Full3DSide& side,const Full3DFlowState& state) {
    if(side.fluid!=Fluid::air) return std::nullopt;
    return inlet_pressure_state(grid(state),view(state.pressure),view(state.inlet_opening),
        view(state.outlet_opening),state.pressure_reference,side.inlet_pressure);
}
void anchor(const Full3DSide& side,Full3DFlowState& state) {
    if(side.fluid==Fluid::air) return;
    const auto measured=inlet_pressure_state(grid(state),view(state.pressure),view(state.inlet_opening),
        view(state.outlet_opening),0.,side.inlet_pressure);
    state.pressure_reference=side.inlet_pressure-measured.realized_Pa;
}
struct Cancelled {};
void cancel(const Full3DControl& c) { if(c.cancel && c.cancel(c.context)) throw Cancelled{}; }

constexpr std::size_t model_h_3d_default_budget = 100;
constexpr double water_startup_alpha_min = 1. / 4096.;

bool strict_model_h(const Full3DInput& in) {
    return in.geometry.asymmetric || (in.a.fluid==Fluid::water && in.b.fluid==Fluid::water);
}

Full3DThermalMode thermal_mode(const Full3DInput& in,const Full3DControl& c) {
    if(in.solve_b && (uses_co2_eos(in.a.fluid) || uses_co2_eos(in.b.fluid)))return Full3DThermalMode::true_h;
    if(in.geometry.grid.nz>1 && c.variable_rho_cp && in.solve_b && c.conservative)
        return Full3DThermalMode::model_h;
    return Full3DThermalMode::temperature;
}

bool uses_coupled_model_h_route(const Full3DInput& in,const Full3DControl& c) {
    return thermal_mode(in,c)!=Full3DThermalMode::true_h;
}

std::size_t model_h_3d_budget(const Full3DControl& c) {
    return c.model_h_iterations.max_iterations?c.model_h_iterations.max_iterations:model_h_3d_default_budget;
}

void validate_opening(ArrayView<const double> opening,const std::array<double,4>& rectangle,
                      ArrayView<const double> dx,ArrayView<const double> dz) {
    const auto x=port_overlap_1d(dx,rectangle[0],rectangle[1]);
    const auto z=port_overlap_1d(dz,rectangle[2],rectangle[3]);
    for(std::size_t i=0;i<x.size();++i) for(std::size_t k=0;k<z.size();++k) {
        const double expected=x[i]*z[k];
        if(std::abs(opening[i*z.size()+k]-expected)>1e-15+1e-12*std::abs(expected))
            throw std::invalid_argument("prepared full 3D openings disagree with rectangles");
    }
}

void validate(const Full3DInput& in,const Full3DControl& c) {
    const auto& x=in.geometry; const auto& g=x.grid; const auto n=product(product(g.nx,g.ny),g.nz);
    extent(g.dx,g.nx,true);extent(g.dy,g.ny,true);extent(g.dz,g.nz,true);
    for(auto a:{x.epsilon,x.epsilon_a,x.epsilon_b}) {
        extent(a,n,true); for(std::size_t p=0;p<n;++p) if(a[p]>=1.)
            throw std::invalid_argument("full 3D porosity must be below one");
    }
    for(std::size_t p=0;p<n;++p) if(std::abs(x.epsilon_a[p]+x.epsilon_b[p]-x.epsilon[p])>1e-9)
        throw std::invalid_argument("full 3D side porosities must partition total porosity");
    if(!x.asymmetric) for(std::size_t p=0;p<n;++p)
        if(x.epsilon_a[p]!=.5*x.epsilon[p] || x.epsilon_b[p]!=.5*x.epsilon[p])
            throw std::invalid_argument("symmetric full 3D geometry requires exactly half porosity per side");
    for(auto a:{x.permeability,x.cell_length,x.area_density,x.hydraulic_diameter}) extent(a,n,true);
    extent(x.forchheimer,n,false,true);extent(x.solid_conductivity,n,false,true);
    for(auto source:in.sources) if(source.size) extent(source,n);
    for(const auto* side:{&in.a,&in.b}) {
        const auto& s=*side;
        if(side==&in.b && !in.solve_b) {
            if(s.forchheimer_scale_field.size)
                throw std::invalid_argument("inactive full 3D side B cannot set forchheimer_scale_field");
            if(!std::isfinite(s.inlet_temperature) || s.inlet_temperature<=0.
               || !std::isfinite(s.inlet_pressure) || s.inlet_pressure<=0.)
                throw std::invalid_argument("invalid prescribed B inlet state");
            continue;
        }
        if(s.direction<0 || s.direction>5 || s.solver_axes[1]!=s.direction/2)
            throw std::invalid_argument("full 3D direction disagrees with prepared axes");
        auto axes=s.solver_axes;std::sort(axes.begin(),axes.end());
        if(axes!=std::array<int,3>{0,1,2}) throw std::invalid_argument("invalid full 3D prepared axes");
        for(double v:{s.inlet_temperature,s.inlet_pressure,s.permeability_scale,s.forchheimer_scale,
                      s.sco2_nusselt_multiplier,x.reference_cell_length,x.reference_hydraulic_diameter})
            if(!std::isfinite(v) || v<=0.) throw std::invalid_argument("invalid full 3D scalar input");
        if(s.forchheimer_scale_field.size) {
            extent(s.forchheimer_scale_field,n,true);
            if(s.forchheimer_scale!=1.)
                throw std::invalid_argument("full 3D forchheimer_scale_field requires scalar forchheimer_scale == 1.0");
        }
        if(!std::isfinite(s.inlet_velocity) || !std::isfinite(s.dispersion))
            throw std::invalid_argument("nonfinite full 3D flow or dispersion input");
        const auto counts=shape(g);const auto np=counts[s.solver_axes[0]]*counts[s.solver_axes[2]];
        for(auto a:{s.inlet_opening,s.outlet_opening}) {
            extent(a,np,false,true); if(std::any_of(a.data,a.data+a.size,[](double v){return v>1.;}))
                throw std::invalid_argument("full 3D geometric opening exceeds one");
        }
        const std::array<ArrayView<const double>,3> widths{g.dx,g.dy,g.dz};
        const auto dx=widths[s.solver_axes[0]],dz=widths[s.solver_axes[2]];
        validate_opening(s.inlet_opening,s.inlet_rectangle,dx,dz);
        validate_opening(s.outlet_opening,s.outlet_rectangle,dx,dz);
    }
    if(!c.conservative)
        throw std::invalid_argument("non-conservative LTNE mode has been retired; use conservative energy");
    model_h_common::validate_iteration_overrides(c.model_h_iterations);
    if(c.model_h_iterations.active()) {
        const auto mode=thermal_mode(in,c);
        const bool integral=mode!=Full3DThermalMode::true_h
            && !uses_co2_eos(in.a.fluid) && (!in.solve_b || !uses_co2_eos(in.b.fluid));
        if(!integral)throw std::invalid_argument("model-h iteration controls require an integral h(T) route");
    }
    if(!c.enthalpy.cpu_threads)throw std::invalid_argument("CPU thread count must be positive");
    const bool uses_mh=uses_coupled_model_h_route(in,c);
    if(!c.max_outer || !c.initial_simple_iterations || !c.warm_simple_iterations
       || (!uses_mh && !c.thermal_iterations)
       || !std::isfinite(c.outer_temperature_tolerance) || c.outer_temperature_tolerance<=0.
       || (!uses_mh && (!std::isfinite(c.thermal_relaxation) || c.thermal_relaxation<=0. || c.thermal_relaxation>1.)))
        throw std::invalid_argument("invalid full 3D iteration controls");
    if(c.envelope_mode<0 || c.envelope_mode>2)
        throw std::invalid_argument("invalid full 3D resolved mode");
    for(const auto tolerance:{c.enthalpy.coupled_energy_tolerance,c.enthalpy.equation_energy_tolerance})
        if(!tolerance || !std::isfinite(*tolerance) || *tolerance<=0.)
            throw std::invalid_argument("full 3D requires finite positive true-h coupled and equation gates");
    if(c.enthalpy.algorithm!=EnthalpyAlgorithm::temperature_sou)
        throw std::invalid_argument("retired or unknown full 3D energy algorithm; use T-SOU");
    if(in.solve_b && (uses_co2_eos(in.a.fluid) || uses_co2_eos(in.b.fluid))) {
        for(auto source:in.sources)
            if(source.size && std::any_of(source.data,source.data+source.size,[](double x){return x!=0.;}))
                throw std::invalid_argument("full 3D true-h energy does not support physical sources");
        if(!c.enthalpy.max_iterations || !std::isfinite(c.enthalpy.omega)
           || c.enthalpy.omega<=0. || c.enthalpy.omega>1.
           || !std::isfinite(c.enthalpy.temperature_update_tolerance) || c.enthalpy.temperature_update_tolerance<=0.)
            throw std::invalid_argument("invalid full 3D energy controls");
        if(c.enthalpy.require_enthalpy_update_on_temperature
           && (!std::isfinite(c.enthalpy.update_tolerance) || c.enthalpy.update_tolerance<=0.))
            throw std::invalid_argument("full 3D T energy h-update tolerance must be finite and positive");
    }
    // These existing options are implemented in subsequent qualified slices;
    // failing before state initialization prevents a silent substitute solve.
    if(g.nz==1) {
        if((!uses_mh && c.thermal_relaxation!=.7) || in.a.direction>3 || (in.solve_b && in.b.direction>3))
            throw std::invalid_argument("Nz=1 uses the original 2D thermal direction and relaxation contract");
        if(std::any_of(in.sources.begin(),in.sources.end(),[](auto x){return x.size>0;}))
            throw std::invalid_argument("Nz=1 thermal delegate has no MMS source hooks");
    }
    if(c.coarse_bootstrap && !c.coarse_iterations)
        throw std::invalid_argument("coarse bootstrap requires a positive iteration cap");
}

}  // namespace

const char* port_check::energy_error(const GridView& g,const Full3DSide& side,const Faces& mass) {
    const auto counts=shape(g);
    const char* error=nullptr;
    for(int axis=0;axis<3;++axis) for(bool high:{false,true})
        boundary(g,axis,high,[&](std::size_t,std::size_t p,std::size_t f,double) {
            if (error) return;
            const double flux=mass[axis][f];
            const bool inlet=high==static_cast<bool>(side.direction%2);
            const auto face=port_check::inspect(high?flux:-flux, axis==side.direction/2, inlet, [&] {
                const std::array<std::size_t,3> coord{p/(g.ny*g.nz),(p/g.nz)%g.ny,p%g.nz};
                const auto q=coord[side.solver_axes[0]]*counts[side.solver_axes[2]]+coord[side.solver_axes[2]];
                return (inlet?side.inlet_opening:side.outlet_opening)[q];
            });
            error=face.energy_error(3);
        });
    return error;
}

namespace {

Simple3DMaterialView material(const Full3DFlowState& geometry, const Full3DFlowState& s) {
    return {view(geometry.epsilon),view(s.viscosity),view(s.effective_viscosity),
        view(geometry.permeability),view(geometry.forchheimer),view(s.temperature)};
}
Simple3DMaterialView material(const Full3DFlowState& s) {
    return material(s, s);
}
Simple3DBoundaryView ports(const Full3DFlowState& s) {
    return {view(s.outlet_u_fraction),view(s.outlet_w_fraction)};
}
Simple3DStateView flow_view(Full3DFlowState& s) {
    return {writable(s.u),writable(s.v),writable(s.w),writable(s.pressure),writable(s.pressure_correction),
        writable(s.d_u),writable(s.d_v),writable(s.d_w),writable(s.density),writable(s.inlet_velocity)};
}
Values block_average(const Values& values,const std::array<std::size_t,3>& n) {
    const std::array<std::size_t,3> c{n[0]/2,n[1]/2,n[2]/2}; Values out(c[0]*c[1]*c[2]);
    for(std::size_t i=0;i<c[0];++i) for(std::size_t j=0;j<c[1];++j) for(std::size_t k=0;k<c[2];++k) {
        double value=0.;
        for(std::size_t x=0;x<2;++x) for(std::size_t y=0;y<2;++y) for(std::size_t z=0;z<2;++z)
            value+=values[index(n,2*i+x,2*j+y,2*k+z)];
        out[index(c,i,j,k)]=value/8.;
    }
    return out;
}
// scipy.ndimage.zoom(order=1, mode='nearest', grid_mode=False): points are
// aligned at the first and last samples, including staggered endpoints.
Values prolong(const Values& v,const std::array<std::size_t,3>& n,const std::array<std::size_t,3>& target,
               ThreadPool* pool=nullptr) {
    const std::size_t total = target[0]*target[1]*target[2];
    Values out(total);
    auto run_slabs = [&](std::size_t i_lo, std::size_t i_hi) {
        for(std::size_t i=i_lo;i<i_hi;++i) for(std::size_t j=0;j<target[1];++j) for(std::size_t k=0;k<target[2];++k) {
            const std::array<std::size_t,3> p{i,j,k};std::array<std::size_t,3> lower{},upper{};std::array<double,3> fraction{};
            for(std::size_t d=0;d<3;++d) {
                const double coordinate=target[d]>1?double(p[d])*double(n[d]-1)/double(target[d]-1):0.;
                lower[d]=static_cast<std::size_t>(std::floor(coordinate));upper[d]=std::min(lower[d]+1,n[d]-1);
                fraction[d]=coordinate-double(lower[d]);
            }
            double value=0.;
            for(std::size_t x=0;x<2;++x) for(std::size_t y=0;y<2;++y) for(std::size_t z=0;z<2;++z)
                value+=v[index(n,x?upper[0]:lower[0],y?upper[1]:lower[1],z?upper[2]:lower[2])]
                    *(x?fraction[0]:1.-fraction[0])*(y?fraction[1]:1.-fraction[1])*(z?fraction[2]:1.-fraction[2]);
            out[index(target,p)]=value;
        }
    };
    if (pool && pool->thread_count() > 1 && total >= 32768) pool->parallel_for(0, target[0], 2, run_slabs);
    else run_slabs(0, target[0]);
    return out;
}
Values open_intersections(const Values& fine,const Values& coarse,double lo,double hi) {
    Values f(fine.size()+1),c(coarse.size()+1),out(fine.size()*coarse.size());
    std::partial_sum(fine.begin(),fine.end(),f.begin()+1);std::partial_sum(coarse.begin(),coarse.end(),c.begin()+1);
    for(std::size_t i=0;i<coarse.size();++i) for(std::size_t j=0;j<fine.size();++j)
        out[i*fine.size()+j]=std::max(std::min({c[i+1],f[j+1],hi})-std::max({c[i],f[j],lo}),0.);
    return out;
}
void bootstrap(const Full3DSide& a,const Full3DFlowState& geometry, Full3DFlowState& fine,Simple3DSolver& solver,
               const Simple3DControl& parent,std::size_t iterations,
               Full3DFlowState::BootstrapTrace& trace,std::size_t depth=1) {
    Full3DFlowState::Bootstrap info;const auto fg=grid(geometry);const auto fn=shape(fg);
    const std::array<std::size_t,3> cn{fg.nx/2,fg.ny/2,fg.nz/2};info.shape=cn;
    const auto level_index=trace.levels.size();trace.levels.emplace_back();
    trace.levels[level_index].depth=depth;trace.levels[level_index].fine_shape=fn;
    trace.levels[level_index].coarse_shape=cn;trace.levels[level_index].iteration_cap=iterations;
    if(*std::min_element(cn.begin(),cn.end())<bootstrap_min_coarse_axis) {
        info.reason="coarse-too-small";trace.levels[level_index].stop=info.reason;
        if(depth==1)trace.decision=info.reason;fine.bootstrap=info;return;
    }
    try {
        Full3DFlowState c;const auto count=cn[0]*cn[1]*cn[2];
        for(std::size_t d=0;d<3;++d) {
            c.widths[d].resize(cn[d]);
            for(std::size_t q=0;q<cn[d];++q) {
                const std::size_t f0=2*q, f1=(q+1==cn[d])?fn[d]:(2*q+2);
                double w=0.; for(std::size_t idx=f0;idx<f1;++idx) w+=geometry.widths[d][idx];
                c.widths[d][q]=w;
            }
        }
        const auto cg=grid(c);c.permeability=block_average(geometry.permeability,fn);c.forchheimer=block_average(geometry.forchheimer,fn);
        const double eps_mean=average(geometry.epsilon);double variance=0.;
        for(double v:geometry.epsilon)variance+=(v-eps_mean)*(v-eps_mean);
        c.epsilon=std::sqrt(variance/geometry.epsilon.size())>1e-12?block_average(geometry.epsilon,fn):Values(count,geometry.epsilon[0]);
        const double rho=average(fine.density),mu=fine.viscosity[0];
        c.density.assign(count,rho);c.temperature.assign(count,a.inlet_temperature);c.viscosity.assign(count,mu);
        c.effective_viscosity.resize(count);for(std::size_t p=0;p<count;++p)c.effective_viscosity[p]=mu/c.epsilon[p];
        auto faces=empty_faces(cg);c.u=std::move(faces[0]);c.v=std::move(faces[1]);c.w=std::move(faces[2]);
        c.d_u.assign(c.u.size(),0.);c.d_v.assign(c.v.size(),0.);c.d_w.assign(c.w.size(),0.);
        c.pressure.assign(count,0.);c.pressure_correction.assign(count,0.);
        const auto xi=port_overlap_1d(cg.dx,a.inlet_rectangle[0],a.inlet_rectangle[1]);
        const auto zi=port_overlap_1d(cg.dz,a.inlet_rectangle[2],a.inlet_rectangle[3]);
        const auto xo=port_overlap_1d(cg.dx,a.outlet_rectangle[0],a.outlet_rectangle[1]);
        const auto zo=port_overlap_1d(cg.dz,a.outlet_rectangle[2],a.outlet_rectangle[3]);
        const auto xu=port_overlap_1d(cg.dx,a.outlet_rectangle[0],a.outlet_rectangle[1],true);
        const auto zw=port_overlap_1d(cg.dz,a.outlet_rectangle[2],a.outlet_rectangle[3],true);
        c.inlet_opening.resize(cg.nx*cg.nz);c.outlet_opening.resize(cg.nx*cg.nz);
        c.outlet_u_fraction.resize((cg.nx+1)*cg.nz);c.outlet_w_fraction.resize(cg.nx*(cg.nz+1));
        std::vector<unsigned char> opened(cg.nx*cg.nz);
        for(std::size_t i=0;i<cg.nx;++i) for(std::size_t k=0;k<cg.nz;++k) {
            const auto p=i*cg.nz+k;c.inlet_opening[p]=xi[i]*zi[k];c.outlet_opening[p]=xo[i]*zo[k];opened[p]=c.outlet_opening[p]>0.;
        }
        for(std::size_t i=0;i<=cg.nx;++i) for(std::size_t k=0;k<cg.nz;++k)c.outlet_u_fraction[i*cg.nz+k]=xu[i]*zo[k];
        for(std::size_t i=0;i<cg.nx;++i) for(std::size_t k=0;k<=cg.nz;++k)c.outlet_w_fraction[i*(cg.nz+1)+k]=xo[i]*zw[k];
        const auto ox=open_intersections(geometry.widths[0],c.widths[0],a.inlet_rectangle[0],a.inlet_rectangle[1]);
        const auto oz=open_intersections(geometry.widths[2],c.widths[2],a.inlet_rectangle[2],a.inlet_rectangle[3]);
        Values mass_open(fg.nx*fg.nz);
        for(std::size_t i=0;i<fg.nx;++i) for(std::size_t k=0;k<fg.nz;++k) {
            const auto p=i*fg.nz+k;mass_open[p]=geometry.inlet_opening[p]>0.?
                geometry.fixed_inlet_massflux[p]*geometry.epsilon[i*fg.ny*fg.nz+k]/geometry.inlet_opening[p]:0.;
        }
        c.inlet_velocity.resize(cg.nx*cg.nz);c.fixed_inlet_massflux.resize(cg.nx*cg.nz);
        for(std::size_t i=0;i<cg.nx;++i) for(std::size_t k=0;k<cg.nz;++k) {
            double mass=0.;
            for(std::size_t z=0;z<fg.nz;++z) {double integrated=0.;
                for(std::size_t x=0;x<fg.nx;++x)integrated+=ox[i*fg.nx+x]*mass_open[x*fg.nz+z];
                mass+=integrated*oz[k*fg.nz+z];}
            const auto p=i*cg.nz+k;c.inlet_velocity[p]=mass/(cg.dx[i]*cg.dz[k]*rho*c.epsilon[i*cg.ny*cg.nz+k]);
            c.fixed_inlet_massflux[p]=c.inlet_velocity[p]*rho;c.v[i*(cg.ny+1)*cg.nz+k]=c.inlet_velocity[p];
        }
        Simple3DSolver coarse(cg,{opened.data(),opened.size()});
        auto controls=Full3DControl{}.simple;controls.max_iterations=iterations;
        controls.alpha_velocity=parent.alpha_velocity;controls.alpha_pressure=parent.alpha_pressure;controls.alpha_density=parent.alpha_density;
        controls.ideal_gas=parent.ideal_gas;controls.gas_constant=parent.gas_constant;controls.pressure_reference_absolute=parent.pressure_reference_absolute;
        controls.adaptive_pressure_tolerance=parent.adaptive_pressure_tolerance;controls.cancel=parent.cancel;controls.context=parent.context;
        controls.ordering=count>=16384?Simple3DOrdering::red_black:Simple3DOrdering::natural;
        controls.cpu_threads=parent.cpu_threads;
        controls.consistent_pressure_coupling=parent.consistent_pressure_coupling;
        if(controls.ideal_gas && controls.massflux_inlet)coarse.capture_massflux_target(view(c.fixed_inlet_massflux));
        trace.levels[level_index].child_selected=count>bootstrap_auto_cell_threshold;
        if(count>bootstrap_auto_cell_threshold)bootstrap(a,c,c,coarse,controls,bootstrap_recursive_iterations,trace,depth+1);
        try {c.last=coarse.solve(material(c),ports(c),flow_view(c),controls);}
        catch(...) {
            trace.levels[level_index].charged_iterations=coarse.charged_iterations();
            trace.levels[level_index].solve_started=coarse.charged_iterations()>0;throw;
        }
        auto& level=trace.levels[level_index];
        level.charged_iterations=c.last.iterations;level.converged=c.last.converged;
        level.solve_started=level.charged_iterations>0;
        level.stop=simple_stop_name(c.last.stop);
        if(c.last.stop==SimpleStop::cancelled)throw Cancelled{};
        if(c.last.stop==SimpleStop::pressure_failure)throw std::runtime_error(c.last.linear.detail);
        Values pin(fg.nx*fg.nz);
        for(std::size_t i=0;i<fg.nx;++i) for(std::size_t k=0;k<fg.nz;++k)pin[i*fg.nz+k]=fine.pressure[(i*fg.ny+fg.ny-1)*fg.nz+k];
        ThreadPool bpool(std::max<std::size_t>(1, parent.cpu_threads));
        for(std::size_t d=0;d<3;++d) {auto from=cn,to=fn;++from[d];++to[d];
            Values* dest[]{&fine.u,&fine.v,&fine.w};const Values* source[]{&c.u,&c.v,&c.w};*dest[d]=prolong(*source[d],from,to,&bpool);}
        fine.pressure=prolong(c.pressure,cn,fn,&bpool);
        if(finite(fine.u)&&finite(fine.v)&&finite(fine.w)&&finite(fine.pressure)&&finite(fine.density)) {
            for(std::size_t i=0;i<fg.nx;++i) for(std::size_t k=0;k<fg.nz;++k) {
                const auto p=i*fg.nz+k;
                if(geometry.outlet_opening[p]>0.)fine.pressure[(i*fg.ny+fg.ny-1)*fg.nz+k]=pin[p];
                fine.v[i*(fg.ny+1)*fg.nz+k]=fine.inlet_velocity[p];
            }
            solver.refresh_after_seed(material(geometry,fine),ports(geometry),flow_view(fine),parent);
        }
        info.applied=true;info.converged=c.last.converged;info.iterations=c.last.iterations;
        level.applied=true;
        if(!coarse.history().legacy.empty())info.residual=coarse.history().legacy.back();
    } catch(const Cancelled&) {
        trace.levels[level_index].stop="cancelled";if(depth==1)trace.decision="cancelled";throw;
    } catch(const std::exception& error) {
        info.reason="exception:"+std::string(error.what());
        if(trace.levels[level_index].stop=="not-started")trace.levels[level_index].stop="error";
    }
    if(depth==1)trace.decision=info.applied?"applied":"error";
    fine.bootstrap=std::move(info);
}

struct RangeRecorder {
    const Full3DInput& input;
    std::vector<RangeObservation>& observations;
    const Full3DSide& side(std::size_t s) const { return s?input.b:input.a; }
    void property(std::size_t s,const char* source,const char* stage,const char* layout,
                  const std::vector<std::size_t>& dims,ArrayView<const double> values,unsigned mask);
    void temperature(const std::array<Values,3>& values,const char* stage,const char* layout);
    RangeObservation nu(std::size_t s,const char* source,const char* stage,const char* layout,
                        std::vector<std::size_t> dims) const;
    void bulk(const std::array<FluidProperties,2>& inlet);
};

void RangeRecorder::property(std::size_t s,const char* source,const char* stage,const char* layout,
                             const std::vector<std::size_t>& dims,ArrayView<const double> values,unsigned mask) {
    const auto fluid=side(s).fluid;if(uses_co2_eos(fluid))return;
    const char* names[]{"density","viscosity","conductivity","cp"};
    for(unsigned bit=0;bit<4;++bit) if((mask&(1u<<bit)) && (fluid==Fluid::water || bit!=0)) {
        observe_range(observations,closure_ranges::property(fluid,names[bit],s,source,stage,layout,dims),values);
    }
}

void RangeRecorder::temperature(const std::array<Values,3>& values,const char* stage,const char* layout) {
    const auto& g=input.geometry.grid;
    for(std::size_t s=0;s<2;++s) property(s,"property_state",stage,layout,{g.nx,g.ny,g.nz},view(values[s]),15);
}

RangeObservation RangeRecorder::nu(std::size_t s,const char* source,const char* stage,const char* layout,
                                   std::vector<std::size_t> dims) const {
    return closure_ranges::nu(side(s).fluid,input.topology,s,source,stage,layout,std::move(dims));
}

void RangeRecorder::bulk(const std::array<FluidProperties,2>& inlet) {
    const auto& g=input.geometry.grid;const auto& geo=input.geometry;
    for(std::size_t s=0;s<2;++s) if((s==0 || input.solve_b) && side(s).fluid!=Fluid::air) {
        const auto& a=side(s);
        property(s,"property","inlet","scalar-hv-property",{},{&a.inlet_temperature,1},15);
        auto raw=nu(s,"nu_raw","inlet",geo.spatial?"real-cell(x,y,z)-bulk-Re":"scalar-hv-bulk",
                          geo.spatial?std::vector<std::size_t>{g.nx,g.ny,g.nz}:std::vector<std::size_t>{});
        auto source=nu(s,"nu","inlet",geo.spatial?"scalar-zoned-call":"scalar-hv-bulk",{});
        for(std::size_t p=0;p<(geo.spatial?g.nx*g.ny*g.nz:1);++p) {
            const double re=inlet[s].rho*std::max(std::abs(a.inlet_velocity),0.)*std::max(geo.hydraulic_diameter[p],1e-12)
                /std::max(inlet[s].mu,1e-30);
            observe_range_value(raw,re,p);auto one=source;observe_range_value(one,std::max(re,1.),0);
            merge_range_observation(observations,std::move(one));
        }
        merge_range_observation(observations,std::move(raw));
    }
}

struct TransportProperties {
    const Full3DInput& input;
    PropertyEvaluator evaluator;
    std::array<FluidProperties,2> inlet;
    std::array<Values,2> sampled_temperature;
    std::array<std::vector<FluidProperties>,2> sampled_values;
    explicit TransportProperties(const Full3DInput& i):input(i) {}
    const Full3DSide& side(std::size_t s) const { return s?input.b:input.a; }
    void check_water(const std::array<Values,3>& temperature,const std::array<Values,2>& pressure);
    void prefetch_parallel(std::size_t s,const Values& temperature,std::size_t cpu_threads);
    const FluidProperties& sample(std::size_t s,std::size_t p,const Values& temperature);
};

void TransportProperties::check_water(const std::array<Values,3>& t,const std::array<Values,2>& pressure) {
    for(std::size_t s=0;s<2;++s) if(side(s).fluid==Fluid::water)
        for(std::size_t p=0;p<t[s].size();++p)
            evaluator.check_water(t[s][p],(s==0 || input.solve_b)?pressure[s][p]:side(s).inlet_pressure);
}

void TransportProperties::prefetch_parallel(std::size_t s,const Values& temperature,std::size_t cpu_threads) {
    const std::size_t n=temperature.size();
    if(n<8192 || cpu_threads<=1)return;
    auto& sampled=sampled_temperature[s];auto& values=sampled_values[s];
    if(values.empty()) {
        sampled.assign(n,std::numeric_limits<double>::quiet_NaN());
        values.resize(n);
    }
    const Fluid fl=side(s).fluid;
    const double p_in=side(s).inlet_pressure;
    const std::size_t lanes=std::min<std::size_t>(std::max<std::size_t>(1,cpu_threads),16);
    ThreadPool pool(lanes);
    EosPtTable table;
    if(uses_co2_eos(fl)) {
        double t_min=std::numeric_limits<double>::infinity(), t_max=-std::numeric_limits<double>::infinity();
        bool any_stale=false;
        for(std::size_t p=0;p<n;++p) {
            if(sampled[p]!=temperature[p]) {
                any_stale=true;
                if(std::isfinite(temperature[p])) {
                    t_min=std::min(t_min,temperature[p]);
                    t_max=std::max(t_max,temperature[p]);
                }
            }
        }
        if(!any_stale)return;
        if(std::isfinite(t_min) && std::isfinite(t_max))
            table.build_transport(fl,t_min,t_max,p_in,p_in,pool,513,1);
    }
    std::vector<std::exception_ptr> errors(lanes);
    pool.parallel_for_chunks(0,n,1024,[&](std::size_t lo,std::size_t hi,std::size_t lane) {
        try {
            PropertyEvaluator local;
            for(std::size_t p=lo;p<hi;++p) {
                if(sampled[p]!=temperature[p]) {
                    FluidProperties prop{};
                    if(!table.lookup_transport(temperature[p],p_in,prop))
                        prop=local.transport(fl,temperature[p],p_in);
                    values[p]=prop;
                    sampled[p]=temperature[p];
                }
            }
        } catch(...) {
            if(!errors[lane])errors[lane]=std::current_exception();
        }
    });
    for(auto& err:errors)if(err)std::rethrow_exception(err);
}

const FluidProperties& TransportProperties::sample(std::size_t s,std::size_t p,const Values& temperature) {
    auto& sampled=sampled_temperature[s];auto& values=sampled_values[s];
    if(values.empty()) {
        sampled.assign(temperature.size(),std::numeric_limits<double>::quiet_NaN());
        values.resize(temperature.size());
    }
    // Side, fluid and inlet pressure are fixed for this runtime; restore starts empty.
    if(sampled[p]!=temperature[p]) {
        values[p]=evaluator.transport(side(s).fluid,temperature[p],side(s).inlet_pressure);
        sampled[p]=temperature[p];
    }
    return values[p];
}

std::optional<std::size_t> active_flow(Full3DPhase phase);
bool initial_flow(Full3DPhase phase);

struct FlowRun {
    const Full3DInput& input; const Full3DControl& control;
    Full3DResult& result;
    TransportProperties& properties;
    RangeRecorder& ranges;
    std::array<std::unique_ptr<Simple3DSolver>,2> simple;
    std::atomic<bool> stop_second{false};
    std::array<double,2> drag_k{},drag_cf{},mass_flux{};
    const Full3DSide& side(std::size_t s) const { return s?input.b:input.a; }
    FlowRun(const Full3DInput& i,const Full3DControl& c,Full3DResult& r,
            TransportProperties& p,RangeRecorder& observations)
        :input(i),control(c),result(r),properties(p),ranges(observations) {
        const auto physical=shape(i.geometry.grid);
        for(std::size_t s=0;s<2;++s) if(s==0||i.solve_b) {
            auto& trace=result.flow[s].bootstrap_trace;trace.available=true;
            trace.selected=c.coarse_bootstrap;trace.coarse_iteration_cap=c.coarse_iterations;
            trace.policy=c.coarse_bootstrap?"explicit_on":"explicit_off";
            trace.decision=c.coarse_bootstrap?"not-started":"disabled";
            for(std::size_t d=0;d<3;++d)trace.fine_shape[d]=physical[side(s).solver_axes[d]];
        }
    }
    bool sequential_large_flow() const {
        const auto& g = input.geometry.grid;
        return input.solve_b && g.nx * g.ny * g.nz >= 32768 && control.enthalpy.cpu_threads >= 4;
    }
    Simple3DControl call_control(std::size_t s, std::size_t cap, const Full3DFlowState&) const;
    void seed(std::size_t s, const Full3DFlowState& geometry, Full3DFlowState&,
              Simple3DSolver&, const Simple3DControl&) const;
    void prepare(std::size_t s, std::size_t outer, const std::optional<PressurePortState>& pressure,
                 const Values& temperature, Full3DFlowState& flow, RangeRecorder& observations);
    void initialize(std::size_t s);
    void start(std::size_t s,std::size_t cap,const Simple3DRunState* saved=nullptr,bool worker=false);
    bool advance(std::size_t s,const std::string& stage);
    void finish(std::size_t s,const std::string& stage);
    void drain(std::size_t s);
    void advance_pair(const std::string& stage);
    void refresh(std::size_t s,std::size_t outer,const std::optional<PressurePortState>& pressure,
                 const Values& temperature,bool worker=false);
    void snapshot(Full3DRunState& state) const;
    void restore(const Full3DRunState& state);
};

void FlowRun::initialize(std::size_t s) {
    const auto& a=side(s);auto& state=result.flow[s];const auto& geo=input.geometry;const auto& g=geo.grid;
    const std::array<ArrayView<const double>,3> widths{g.dx,g.dy,g.dz};
    for(std::size_t d=0;d<3;++d) {
        const auto w=widths[static_cast<std::size_t>(a.solver_axes[d])];
        state.widths[d]=Values(w.data,w.data+w.size);
        if(d==1 && a.direction%2) std::reverse(state.widths[d].begin(),state.widths[d].end());
    }
    const auto sg=grid(state);const auto n=sg.nx*sg.ny*sg.nz;
    state.epsilon=to_solver(g,a,geo.epsilon);
    state.permeability=to_solver(g,a,geo.permeability);state.forchheimer=to_solver(g,a,geo.forchheimer);
    for(double& value:state.permeability) value*=a.permeability_scale;
    if(a.forchheimer_scale_field.size) {
        const auto scale_f=to_solver(g,a,a.forchheimer_scale_field);
        for(std::size_t p=0;p<n;++p) state.forchheimer[p]*=scale_f[p];
    } else {
        for(double& value:state.forchheimer) value*=a.forchheimer_scale;
    }
    // Uniform preparation retains scalar drag coefficients for its 1D pressure
    // seed. Summing repeated copies would introduce a grid-dependent roundoff.
    // Opt-in per-cell scale fields also keep exact scalar seeds when uniform.
    const auto seed_drag=[&](const Values& values) {
        if(!geo.spatial) return values[0];
        if((input.a.forchheimer_scale_field.size!=0 || input.b.forchheimer_scale_field.size!=0)
           && std::all_of(values.begin(),values.end(),[&](double v) { return v==values[0]; }))
            return values[0];
        return average(values);
    };
    drag_k[s]=seed_drag(state.permeability);
    drag_cf[s]=seed_drag(state.forchheimer);
    state.inlet_opening=Values(a.inlet_opening.data,a.inlet_opening.data+a.inlet_opening.size);
    state.outlet_opening=Values(a.outlet_opening.data,a.outlet_opening.data+a.outlet_opening.size);
    const auto xo=port_overlap_1d(sg.dx,a.outlet_rectangle[0],a.outlet_rectangle[1]);
    const auto zo=port_overlap_1d(sg.dz,a.outlet_rectangle[2],a.outlet_rectangle[3]);
    const auto xu=port_overlap_1d(sg.dx,a.outlet_rectangle[0],a.outlet_rectangle[1],true);
    const auto zw=port_overlap_1d(sg.dz,a.outlet_rectangle[2],a.outlet_rectangle[3],true);
    std::vector<unsigned char> opened(state.outlet_opening.size());
    state.outlet_u_fraction.resize((sg.nx+1)*sg.nz);state.outlet_w_fraction.resize(sg.nx*(sg.nz+1));
    for(std::size_t p=0;p<opened.size();++p) opened[p]=state.outlet_opening[p]>0.;
    for(std::size_t i=0;i<=sg.nx;++i) for(std::size_t k=0;k<sg.nz;++k) state.outlet_u_fraction[i*sg.nz+k]=xu[i]*zo[k];
    for(std::size_t i=0;i<sg.nx;++i) for(std::size_t k=0;k<=sg.nz;++k) state.outlet_w_fraction[i*(sg.nz+1)+k]=xo[i]*zw[k];
    state.temperature.assign(n,a.inlet_temperature);state.density.assign(n,properties.inlet[s].rho);
    state.viscosity.assign(n,properties.inlet[s].mu);state.effective_viscosity.resize(n);
    for(std::size_t p=0;p<n;++p) state.effective_viscosity[p]=state.viscosity[p]/state.epsilon[p];
    auto faces=empty_faces(sg);state.u=std::move(faces[0]);state.v=std::move(faces[1]);state.w=std::move(faces[2]);
    state.d_u.assign(state.u.size(),0.);state.d_v.assign(state.v.size(),0.);state.d_w.assign(state.w.size(),0.);
    state.pressure.assign(n,0.);state.pressure_correction.assign(n,0.);
    state.inlet_velocity.resize(sg.nx*sg.nz);state.fixed_inlet_massflux.resize(sg.nx*sg.nz);
    for(std::size_t i=0;i<sg.nx;++i) for(std::size_t k=0;k<sg.nz;++k) {
        const auto p=i*sg.nz+k;state.inlet_velocity[p]=state.inlet_opening[p]*a.inlet_velocity;
        state.fixed_inlet_massflux[p]=state.inlet_velocity[p]*properties.inlet[s].rho;
        state.v[i*(sg.ny+1)*sg.nz+k]=state.inlet_velocity[p];
    }
    mass_flux[s]=properties.inlet[s].rho*a.inlet_velocity;
    const double drag=properties.inlet[s].mu*mass_flux[s]/std::max(drag_k[s],1e-16)+drag_cf[s]*mass_flux[s]*mass_flux[s];
    if(a.fluid==Fluid::air)
        state.pressure_reference=pressure_initial_reference(predict_outlet_p_sq(a.inlet_pressure,a.inlet_temperature,drag,sum(sg.dy)),
                                                           a.inlet_pressure,state.pressure_iterations);
    else state.pressure_reference=std::max(a.inlet_pressure-drag*sum(sg.dy)/properties.inlet[s].rho,1e4);
    simple[s]=std::make_unique<Simple3DSolver>(sg,ArrayView<const unsigned char>{opened.data(),opened.size()});
    record_property_samples(state.property_sampling,s,-1,"flow",
        a.fluid==Fluid::air?"ideal_gas":uses_co2_eos(a.fluid)?"HEOS":"model_resource","inlet",
        a.fluid==Fluid::air?"current_SIMPLE_absolute":"inlet",
        a.fluid==Fluid::air?"local_evaluation":"scalar_evaluation",{"density"});
    record_property_samples(state.property_sampling,s,-1,"flow",
        uses_co2_eos(a.fluid)?"HEOS":"model_resource","inlet","inlet","scalar_evaluation",{"viscosity"});
}

Simple3DControl FlowRun::call_control(std::size_t s, std::size_t cap, const Full3DFlowState& state) const {
    auto c=control.simple;
    c.max_iterations=cap;
    c.ideal_gas=side(s).fluid==Fluid::air;
    c.pressure_reference_absolute=state.pressure_reference;
    c.cancel=control.cancel;
    c.context=control.context;
    const auto& g=input.geometry.grid;
    const std::size_t n=g.nx*g.ny*g.nz;
    if (n >= 8192 && !c.second_order_upwind) {
        c.consistent_pressure_coupling = true;
        if (c.alpha_velocity == 0.5 && c.alpha_pressure == 0.2) {
            c.alpha_velocity = 0.7;
            c.alpha_pressure = 0.8;
            c.alpha_density = 0.45;
        }
    }
    const std::size_t total_threads = std::max<std::size_t>(1, control.enthalpy.cpu_threads);
    c.cpu_threads = (input.solve_b && !sequential_large_flow())
        ? std::max<std::size_t>(1, total_threads / 2)
        : total_threads;
    return c;
}

void FlowRun::seed(std::size_t s, const Full3DFlowState& geometry, Full3DFlowState& state,
                   Simple3DSolver& solver, const Simple3DControl& c) const {
    if (control.coarse_bootstrap && solver.history().legacy.empty() && !state.bootstrap) {
        if(c.ideal_gas && c.massflux_inlet)solver.capture_massflux_target(view(geometry.fixed_inlet_massflux));
        bootstrap(side(s),geometry,state,solver,c,control.coarse_iterations,state.bootstrap_trace);
    }
}

void FlowRun::start(std::size_t s,std::size_t cap,const Simple3DRunState* saved,bool worker) {
    auto& v=result.flow[s];
    auto c=call_control(s,cap,v);
    if(!saved)seed(s,v,v,*simple[s],c);
    if(worker) {
        stop_second.store(false);
        c.cancel=[](void* context) {return static_cast<std::atomic<bool>*>(context)->load();};
        c.context=&stop_second;
    }
    if(saved)simple[s]->restore_active(material(v),ports(v),flow_view(v),c,*saved);
    else simple[s]->start(material(v),ports(v),flow_view(v),c);
    if(simple[s]->phase()==SimplePhase::cancelled)throw Cancelled{};
}

bool FlowRun::advance(std::size_t s,const std::string& stage) {
    if(simple[s]->phase()==SimplePhase::active && simple[s]->advance()==SimplePhase::active)return false;
    finish(s,stage);
    return true;
}

void FlowRun::finish(std::size_t s,const std::string& stage) {
    auto& v=result.flow[s];const auto& a=side(s);v.last=simple[s]->take_result();
    if(v.last.stop==SimpleStop::cancelled) throw Cancelled{};
    if(v.last.stop==SimpleStop::pressure_failure) throw std::runtime_error("full 3D SIMPLE pressure solve failed: "+v.last.linear.detail);
    anchor(a,v);v.history=simple[s]->history();
    if(!v.last.converged) {
        result.simple_failures.push_back(std::string(s?"B@":"A@")+stage+"["+simple_stop_name(v.last.stop)+"]");
    }
    update_real(input.geometry.grid,a,v);v.inlet_pressure=inlet_state(a,v);
}

void FlowRun::drain(std::size_t s) {
    while(simple[s]->phase()==SimplePhase::active)simple[s]->advance();
}

void FlowRun::advance_pair(const std::string& stage) {
    // B operates only on its own SIMPLE state. The driver runs callbacks and
    // publishes both sides in the same order as a single-threaded run.
    auto second=std::async(std::launch::async,[this] {drain(1);});
    try {
        drain(0);
        finish(0,stage);
        if(control.cancel) {
            while(second.wait_for(std::chrono::milliseconds(20))!=std::future_status::ready)
                cancel(control);
        }
        second.get();
    } catch(...) {
        stop_second.store(true);
        if(second.valid())second.wait();
        throw;
    }
    finish(1,stage);
}

void FlowRun::refresh(std::size_t s,std::size_t outer,const std::optional<PressurePortState>& pressure,const Values& temperature,bool worker) {
    prepare(s,outer,pressure,temperature,result.flow[s],ranges);
    start(s,control.warm_simple_iterations,nullptr,worker);
}

void FlowRun::prepare(std::size_t s, std::size_t outer, const std::optional<PressurePortState>& pressure,
                      const Values& temperature, Full3DFlowState& flow, RangeRecorder& observations) {
    const auto& a=side(s);const auto& geometry=result.flow[s];const auto& g=input.geometry.grid;
    const bool air=a.fluid==Fluid::air;
    const bool local_sco2=s==0 && a.fluid==Fluid::sco2 && control.sco2_local_pressure_a;
    flow.property_sampling.clear();
    const auto sample_index=static_cast<std::int64_t>(outer);
    const char* provider=uses_co2_eos(a.fluid)?"HEOS":"model_resource";
    record_property_samples(flow.property_sampling,s,sample_index,"flow_post",air?"ideal_gas":provider,
        "current_thermal_return",air?"current_SIMPLE_absolute":local_sco2?"previous_SIMPLE_absolute":"inlet",
        air?"local_evaluation":outer?"relax_0.6":"local_evaluation",{"density"});
    record_property_samples(flow.property_sampling,s,sample_index,"flow_post",provider,
        "current_thermal_return",local_sco2?"previous_SIMPLE_absolute":"inlet",
        outer&&!air?"relax_0.6":"local_evaluation",{"viscosity"});
    auto next_temperature=to_solver(g,a,view(temperature));
    const auto local_grid=grid(geometry);
    observations.property(s,"property","property-refresh","solver-cell(cross1,stream,cross2)",
        {local_grid.nx,local_grid.ny,local_grid.nz},view(next_temperature),air?2:3);
    Values rho_new(flow.density.size()),mu_new(flow.viscosity.size());
    const auto physical_shape=shape(g);
    if(!local_sco2) properties.prefetch_parallel(s,temperature,control.enthalpy.cpu_threads);
    if(local_sco2 && rho_new.size()>=8192 && control.enthalpy.cpu_threads>1) {
        const std::size_t lanes=std::min<std::size_t>(control.enthalpy.cpu_threads,16);
        std::vector<std::exception_ptr> errors(lanes);
        ThreadPool pool(lanes);
        double t_min=next_temperature[0], t_max=next_temperature[0];
        double p_min=flow.pressure_reference+geometry.pressure[0], p_max=p_min;
        for(std::size_t p=1;p<rho_new.size();++p) {
            t_min=std::min(t_min,next_temperature[p]);
            t_max=std::max(t_max,next_temperature[p]);
            const double ap=flow.pressure_reference+geometry.pressure[p];
            p_min=std::min(p_min,ap);
            p_max=std::max(p_max,ap);
        }
        EosPtTable tbl;
        const bool have_tbl=tbl.build_transport(a.fluid,t_min,t_max,p_min,p_max,pool,513,9);
        pool.parallel_for_chunks(0,rho_new.size(),1024,[&](std::size_t lo,std::size_t hi,std::size_t lane) {
            try {
                PropertyEvaluator local;
                for(std::size_t p=lo;p<hi;++p) {
                    const double absolute=flow.pressure_reference+geometry.pressure[p];
                    FluidProperties property{};
                    if(!have_tbl || !tbl.lookup_transport(next_temperature[p],absolute,property)) {
                        property=local.transport(a.fluid,next_temperature[p],absolute);
                    }
                    rho_new[p]=property.rho;
                    mu_new[p]=property.mu;
                }
            } catch(...) {
                if(!errors[lane])errors[lane]=std::current_exception();
            }
        });
        for(auto& err:errors)if(err)std::rethrow_exception(err);
    } else for(std::size_t p=0;p<rho_new.size();++p) {
        const double absolute=flow.pressure_reference+geometry.pressure[p];
        FluidProperties property;
        if(local_sco2) property=properties.evaluator.transport(a.fluid,next_temperature[p],absolute);
        else {
            std::array<std::size_t,3> cell{};
            const auto stream=(p/local_grid.nz)%local_grid.ny;
            cell[a.solver_axes[0]]=p/(local_grid.ny*local_grid.nz);
            cell[a.solver_axes[1]]=a.direction%2?local_grid.ny-1-stream:stream;
            cell[a.solver_axes[2]]=p%local_grid.nz;
            property=properties.sample(s,index(physical_shape,cell),temperature);
        }
        rho_new[p]=air?absolute/(model_coefficients::envelope_r_air*next_temperature[p]):property.rho;
        mu_new[p]=property.mu;
    }
    // Keep A's temperature update before the property blend and B's update after it.
    if(s==0) {
        flow.temperature=next_temperature;
        if(air) flow.viscosity=mu_new;
    }
    double prop_relax = outer ? .6 : 1.;
    if (outer >= 1 && rho_new.size() >= 8192) {
        prop_relax = .75;
        if (outer >= 2 && !result.outer.empty()) {
            const auto& dt = result.outer.back().temperature_change;
            const double max_dt = std::max({dt[0], dt[1], dt[2]});
            if (std::isfinite(max_dt) && max_dt < 2.0) prop_relax = 1.0;
        }
    }
    const double keep_relax = 1. - prop_relax;
    for(std::size_t p=0;p<rho_new.size();++p) {
        flow.density[p]=prop_relax*rho_new[p]+keep_relax*flow.density[p];
        flow.viscosity[p]=prop_relax*mu_new[p]+keep_relax*flow.viscosity[p];
    }
    for(std::size_t p=0;p<flow.viscosity.size();++p) flow.effective_viscosity[p]=flow.viscosity[p]/geometry.epsilon[p];
    const auto sg=grid(geometry);
    if(!air) for(std::size_t i=0;i<sg.nx;++i) for(std::size_t k=0;k<sg.nz;++k) {
        const auto face=i*sg.nz+k;
        flow.inlet_velocity[face]=geometry.fixed_inlet_massflux[face]/std::max(flow.density[(i*sg.ny)*sg.nz+k],1e-9);
    }
    if(air) {
        if(control.pressure_shooting) flow.pressure_reference=pressure_shooting_reference(*pressure,flow.pressure_iterations);
        else {
            const double mean=cell_average(g,temperature);
            observations.property(s,"property","property-refresh","mean",{},{&mean,1},2);
            const double mu=properties.evaluator.transport(a.fluid,mean,a.inlet_pressure).mu;
            record_property_samples(flow.property_sampling,s,sample_index,"pressure_seed",provider,
                "volume_mean_current_thermal_return","inlet","scalar_evaluation",{"viscosity"});
            const double drag=mu*mass_flux[s]/std::max(drag_k[s],1e-16)+drag_cf[s]*mass_flux[s]*mass_flux[s];
            flow.pressure_reference=pressure_initial_reference(predict_outlet_p_sq(a.inlet_pressure,mean,drag,sum(sg.dy)),
                                                               a.inlet_pressure,flow.pressure_iterations);
        }
    } else if(s==0) {
        const double mean=cell_average(g,temperature);
        observations.property(s,"property","property-refresh","mean",{},{&mean,1},2);
        if(a.fluid==Fluid::water) properties.evaluator.check_water(mean,a.inlet_pressure);
        const double mu=properties.evaluator.transport(a.fluid,mean,a.inlet_pressure).mu;
        record_property_samples(flow.property_sampling,s,sample_index,"pressure_seed",provider,
                "volume_mean_current_thermal_return","inlet","scalar_evaluation",{"viscosity"});
        const double drag=mu*mass_flux[s]/std::max(drag_k[s],1e-16)+drag_cf[s]*mass_flux[s]*mass_flux[s];
        if(local_sco2) {
            const double rho=std::max(cell_average(sg,flow.density),1e-9);
            const double outlet=a.inlet_pressure-drag*sum(sg.dy)/rho;
            if(outlet<=model_coefficients::pressure_floor_pa) {
                const std::string message="A-side local-pressure sCO2 property experiment has an inadmissible 1D D-F pressure seed; this approximation does not establish physical choking";
                if(control.envelope_mode==0) throw ChokedFlowError(message);
                if(control.envelope_mode==1) result.warnings.push_back(message);
            }
            flow.pressure_reference=std::max(outlet,model_coefficients::pressure_floor_pa);
        } else flow.pressure_reference=std::max(a.inlet_pressure-drag*sum(sg.dy)/properties.inlet[s].rho,1e4);
    }
    if(s==1) {
        flow.temperature=std::move(next_temperature);
        if(air) {
            flow.viscosity=std::move(mu_new);
            for(std::size_t p=0;p<flow.viscosity.size();++p) flow.effective_viscosity[p]=flow.viscosity[p]/geometry.epsilon[p];
        }
    }
}

void FlowRun::snapshot(Full3DRunState& state) const {
    state.drag_k=drag_k;state.drag_cf=drag_cf;state.mass_flux=mass_flux;
    const auto flow=active_flow(state.phase);
    for(std::size_t side=0;side<2;++side) {
        if(flow==side) {
            auto active=simple[side]->snapshot_active();
            state.simple[side]=std::move(active.owner);
            state.flow_convergence=std::move(active.convergence);state.flow_iteration=std::move(active.result);
        } else if(simple[side])state.simple[side]=simple[side]->snapshot();
    }
}

void FlowRun::restore(const Full3DRunState& state) {
    drag_k=state.drag_k;drag_cf=state.drag_cf;mass_flux=state.mass_flux;
    const auto active=active_flow(state.phase);
    for(std::size_t side=0;side<2;++side)if(state.simple[side]) {
        auto& flow=result.flow[side];const auto sg=grid(flow);
        std::vector<unsigned char> opened(flow.outlet_opening.size());
        for(std::size_t j=0;j<opened.size();++j)opened[j]=flow.outlet_opening[j]>0.;
        simple[side]=std::make_unique<Simple3DSolver>(sg,ArrayView<const unsigned char>{opened.data(),opened.size()});
        if(active==side) {
            Simple3DRunState saved;
            saved.owner=*state.simple[side];saved.convergence=*state.flow_convergence;saved.result=*state.flow_iteration;
            saved.fields={flow.u,flow.v,flow.w,flow.pressure,flow.pressure_correction,flow.d_u,flow.d_v,flow.d_w,flow.density,flow.inlet_velocity};
            start(side,initial_flow(state.phase)?control.initial_simple_iterations:control.warm_simple_iterations,&saved);
        } else simple[side]->restore(*state.simple[side]);
    }
}

struct ThermalRun {
    const Full3DInput& input; const Full3DControl& control;
    Full3DResult& result;
    TransportProperties& properties;
    RangeRecorder& ranges;
    const Full3DThermalMode mode;
    const std::array<SidePhysics,2> physics;
    const bool cell_centered;
    EnthalpyEOS eos;
    StaggeredTemperatureDriver staggered;
    std::array<double,2> dispersion{},hv_ratio{1.,1.};
    std::array<Values,2> conductivity,rho_cp,hv;
    std::array<Values,3> temperature;
    std::optional<Full3DThermalRunState> pending;
    std::unique_ptr<ModelHRun2D> model_h_2d;
    std::unique_ptr<ModelHRun3D> model_h_3d;
    std::unique_ptr<EnthalpyRun> enthalpy;
    std::array<std::array<Values,2>,2> planar_mass;
    std::array<Values,2> planar_capacity;
    double unit_depth=1.;
    bool last_thermal_was_strict=true;
    bool use_relaxed_intermediate_thermal(std::size_t outer, double& prev_max_dt) const {
        prev_max_dt = std::numeric_limits<double>::infinity();
        const auto& g = input.geometry.grid;
        const std::size_t n = g.nx * g.ny * g.nz;
        if (n < 16384 || g.nz <= 1 || control.max_outer <= 1 || outer + 1 >= control.max_outer) return false;
        if (control.model_h_iterations.active()) return false;
        if (outer == 0) return true;
        // Outer 0 records temperature_change = 0 (no prior outer iterate); outer 1 solves
        // on the first non-isothermal flow update, so relax it when at least one later
        // strict outer remains (outer + 1 < max_outer already guaranteed above).
        if (outer == 1) {
            prev_max_dt = 10.0;
            return true;
        }
        if (result.outer.empty()) return false;
        const auto& dt = result.outer.back().temperature_change;
        prev_max_dt = std::max({dt[0], dt[1], dt[2]});
        return std::isfinite(prev_max_dt) && prev_max_dt > 1.0;
    }
    const Full3DSide& side(std::size_t s) const { return s?input.b:input.a; }
    ArrayView<const double> epsilon(std::size_t s) const { return s?input.geometry.epsilon_b:input.geometry.epsilon_a; }
    bool active(std::size_t s) const { return !s || input.solve_b; }
    ThermalRun(const Full3DInput& i,const Full3DControl& c,Full3DResult& r,
               TransportProperties& p,RangeRecorder& observations)
        :input(i),control(c),result(r),properties(p),ranges(observations),
         mode(thermal_mode(i,c)),physics(resolve_full_3d_physics(i,c)),
         cell_centered(mode==Full3DThermalMode::temperature) {}
    void initialize_side(std::size_t s);
    void initialize_temperature();
    void heat_transfer(std::size_t s,bool warm);
    Full3DThermalEvidence prepare(bool warm,std::size_t outer);
    void begin(std::size_t outer);
    void start(const Full3DThermalRunState* saved=nullptr);
    void start_enthalpy(const EnthalpyRunState* saved=nullptr);
    bool advance();
    void finish();
    void refresh_properties(std::size_t outer,bool defer_a_density=false);
    void evaluate_properties(std::size_t outer, bool defer_a_density,
            std::array<Values,2>& next_conductivity, std::array<Values,2>& next_rho_cp,
            std::vector<PropertySample>& sampling, RangeRecorder& observations);
    void finish_deferred_a_density();
    void snapshot(Full3DRunState& state) const;
    void restore_fields(const Full3DRunState& state);
    void restore_active(const std::optional<Full3DThermalRunState>& state);
};

void ThermalRun::initialize_side(std::size_t s) {
    const auto& g=input.geometry.grid;const auto n=g.nx*g.ny*g.nz;
    const auto& a=side(s);
    record_property_samples(result.property_sampling,s,-1,"initialize",
        uses_co2_eos(a.fluid)?"HEOS":"model_resource","inlet","inlet","scalar_evaluation",
        {"density","viscosity","conductivity","rho_cp","dispersion"});
    conductivity[s].resize(n);rho_cp[s].assign(n,properties.inlet[s].rho*properties.inlet[s].cp);hv[s].assign(n,0.);
    dispersion[s]=a.dispersion>0.?a.dispersion*properties.inlet[s].rho*properties.inlet[s].cp*std::abs(a.inlet_velocity)*input.geometry.reference_hydraulic_diameter:0.;
    for(std::size_t p=0;p<n;++p) conductivity[s][p]=epsilon(s)[p]*properties.inlet[s].k+dispersion[s];
    if(input.geometry.asymmetric) {
        const auto& z=a.heat_transfer_geometry;
        ranges.property(s,"property","inlet","scalar-hv-property",{},{&a.inlet_temperature,1},a.fluid==Fluid::air?6:15);
        std::size_t geometry_call=0;
        auto coefficient=[&](double area,double diameter) {
            diameter=std::max(diameter,1e-12);
            const double re=properties.inlet[s].rho*std::max(std::abs(a.inlet_velocity),0.)*diameter/std::max(properties.inlet[s].mu,1e-30);
            const char* layout=geometry_call++?"scalar-geometry-side":"scalar-geometry-reference";
            auto raw=ranges.nu(s,"nu_raw","inlet",layout,{});observe_range_value(raw,re,0);
            merge_range_observation(result.range_observations,std::move(raw));
            auto source=ranges.nu(s,"nu","inlet",layout,{});observe_range_value(source,std::max(re,1.),0);
            merge_range_observation(result.range_observations,std::move(source));
            const double nu=std::max(fluid_nusselt(a.fluid,input.topology,std::max(re,1.),properties.inlet[s].pr,
                input.geometry.reference_cell_length,diameter,a.sco2_nusselt_multiplier),nusselt_floor(a.fluid));
            return area*nu/diameter;
        };
        const double reference=coefficient(z[2],z[3]);
        hv_ratio[s]=reference>0.?coefficient(z[0],z[1])/reference:1.;
    }
}

void ThermalRun::initialize_temperature() {
    const auto& g=input.geometry.grid;const auto n=g.nx*g.ny*g.nz;
    temperature[0].assign(n,input.a.inlet_temperature);temperature[1].assign(n,input.b.inlet_temperature);
    temperature[2].assign(n,control.initial_solid_temperature.value_or(.5*(input.a.inlet_temperature+input.b.inlet_temperature)));
}

void ThermalRun::heat_transfer(std::size_t s,bool warm) {
    if(!active(s)) return;
    const auto& a=side(s);const auto& geo=input.geometry;const auto& velocity=result.flow[s].velocity_real;
    const auto& g=geo.grid;
    const bool local=physics[s].local_heat_transfer(warm);
    const bool current_flow_pressure=physics[s].current_flow_pressure_heat_transfer();
    const bool observe_eos_nu=uses_co2_eos(a.fluid) && local;
    if(local && !uses_co2_eos(a.fluid))
        ranges.property(s,"property","main","real-cell(x,y,z)-hv-property",
            {g.nx,g.ny,g.nz},view(temperature[s]),a.fluid==Fluid::air?6:15);
    else
        ranges.property(s,"property","main","scalar-hv-property",{},{&a.inlet_temperature,1},a.fluid==Fluid::air?6:15);
    auto raw_range=ranges.nu(s,"nu_raw","main","real-cell(x,y,z)-hv-speed",{g.nx,g.ny,g.nz});
    auto source_range=ranges.nu(s,"nu","main","real-cell(x,y,z)-hv-speed",{g.nx,g.ny,g.nz});
    auto pr_range=source_range; pr_range.view="nu_pr"; pr_range.bounds=model_coefficients::co2_nu_pr_range;
    auto& observation=result.nu_observations[s];
    if(observe_eos_nu) {
        observation={};observation.available=true;observation.cells=hv[s].size();observation.pressure=a.inlet_pressure;
        observation.raw_min=observation.re_min=observation.pr_min=observation.temperature_min=std::numeric_limits<double>::infinity();
        observation.raw_max=observation.re_max=observation.pr_max=observation.temperature_max=-std::numeric_limits<double>::infinity();
    }
    if(local) properties.prefetch_parallel(s,temperature[s],control.enthalpy.cpu_threads);
    for(std::size_t p=0;p<hv[s].size();++p) {
        auto property=properties.inlet[s];
        if(local) property=properties.sample(s,p,temperature[s]);
        if(current_flow_pressure) {
            const double absolute=result.flow[s].pressure_real[p];
            property.rho=absolute/(model_coefficients::envelope_r_air*temperature[s][p]);
        }
        const double speed=std::abs(std::sqrt(velocity[0][p]*velocity[0][p]+velocity[1][p]*velocity[1][p]
                                           +velocity[2][p]*velocity[2][p]))+1e-12;
        const double re=property.rho*speed*geo.hydraulic_diameter[p]/property.mu;
        observe_range_value(raw_range,re,p);observe_range_value(source_range,std::max(re,1.),p);
        if(a.fluid==Fluid::co2)observe_range_value(pr_range,property.pr,p);
        const double raw_nu=fluid_nusselt(a.fluid,input.topology,std::max(re,1.),property.pr,
            geo.cell_length[p],geo.hydraulic_diameter[p],a.sco2_nusselt_multiplier);
        const double nu=std::max(raw_nu,nusselt_floor(a.fluid));
        if(observation.available) {
            observation.floor_cells+=raw_nu<nusselt_floor(a.fluid);
            observation.raw_min=std::min(observation.raw_min,raw_nu);observation.raw_max=std::max(observation.raw_max,raw_nu);
            observation.re_min=std::min(observation.re_min,re);observation.re_max=std::max(observation.re_max,re);
            observation.pr_min=std::min(observation.pr_min,property.pr);observation.pr_max=std::max(observation.pr_max,property.pr);
            observation.temperature_min=std::min(observation.temperature_min,temperature[s][p]);
            observation.temperature_max=std::max(observation.temperature_max,temperature[s][p]);
        }
        const double value=geo.area_density[p]*(nu*property.k/geo.hydraulic_diameter[p]);
        hv[s][p]=value*hv_ratio[s];
    }
    merge_range_observation(result.range_observations,std::move(raw_range));
    merge_range_observation(result.range_observations,std::move(source_range));
    if(a.fluid==Fluid::co2)merge_range_observation(result.range_observations,std::move(pr_range));
}

Full3DThermalEvidence ThermalRun::prepare(bool warm,std::size_t outer) {
    Full3DThermalEvidence e;const auto& geo=input.geometry;const auto& g=geo.grid;
    e.mode=mode;
    const bool true_h=mode==Full3DThermalMode::true_h,model_h=mode==Full3DThermalMode::model_h;
    const bool cc=cell_centered;
    if(warm)ranges.temperature(temperature,"main","real-cell(x,y,z)-warm");
    for(std::size_t s=0;s<2;++s) if(active(s)) e.pressure[s]=result.flow[s].pressure_real;
    if(!true_h) properties.check_water(temperature,e.pressure);
    for(const auto& t:temperature) if(!finite(t)) throw std::domain_error("nonfinite full 3D thermal warm start");
    for(std::size_t s=0;s<2;++s) {
        heat_transfer(s,warm);e.hv[s]=hv[s];e.conductivity[s]=conductivity[s];
        if(!active(s)) {
            e.face_velocity[s]=empty_faces(g);e.rho_cp[s]=rho_cp[s];
            if(cc) {
                e.mass[s]=empty_faces(g);
                e.temperature_cp_coefficients[s].fill(std::numeric_limits<double>::quiet_NaN());
            }
            continue;
        }
        const auto& a=side(s);const auto& flow=result.flow[s];e.face_velocity[s]=flow.face_velocity_real;
        const auto sample_index=static_cast<std::int64_t>(outer);
        const char* provider=physics[s].transport_provider();
        record_property_samples(e.property_sampling,s,sample_index,"thermal_hv",provider,
            physics[s].local_heat_transfer(warm)?"previous_thermal_or_seed":"inlet",
            physics[s].current_flow_pressure_heat_transfer()?"current_flow":"inlet",
            physics[s].local_heat_transfer(warm)?"local_evaluation":"scalar_evaluation",{"density","viscosity","conductivity","Pr"});
        record_property_samples(e.property_sampling,s,sample_index,true_h?"thermal_prepare":"thermal",
            "outer_property_state",outer?"previous_thermal_return":"inlet","inlet","copy",{"conductivity"});
        if(control.variable_rho_cp && a.fluid==Fluid::air)
            record_property_samples(e.property_sampling,s,sample_index,true_h?"thermal_prepare":"thermal",
                "model_resource",warm?"previous_thermal_or_seed":"inlet","inlet",
                "current_SIMPLE_density_times_cp",{"rho_cp"});
        else if(!model_h && (!cc || true_h))
            record_property_samples(e.property_sampling,s,sample_index,true_h?"thermal_prepare":"thermal",
                "outer_property_state",outer?"previous_thermal_return":"inlet","inlet","copy",{"rho_cp"});
        if(physics[s].energy==EnergyRelation::integral_cp_T)
            record_property_samples(e.property_sampling,s,sample_index,"thermal","model_resource",
                "current_thermal_iterate",nullptr,"integral_cp_T",{"energy_relation"});
        else if(!true_h)
            record_property_samples(e.property_sampling,s,sample_index,"thermal","outer_property_state",
                outer?"previous_thermal_return":"inlet",nullptr,"frozen_capacity_temperature",{"energy_relation"});
        if(model_h||cc) e.mass[s]=mass_faces(g,e.face_velocity[s],epsilon(s),flow.density_real);
        e.inlet_capacity[s]=inlet_capacity(g,a.direction,e.face_velocity[s],epsilon(s),flow.density_real,properties.inlet[s].cp);
        if(control.variable_rho_cp && a.fluid==Fluid::air)
            for(std::size_t p=0;p<rho_cp[s].size();++p) {
                const double sampled_cp=properties.evaluator.transport(a.fluid,warm?temperature[s][p]:a.inlet_temperature,a.inlet_pressure).cp;
                rho_cp[s][p]=flow.density_real[p]*sampled_cp;
            }
        if(control.variable_rho_cp && a.fluid==Fluid::air)
            ranges.property(s,"property","property-refresh","real-cell(x,y,z)-thermal-cp",
                warm?std::vector<std::size_t>{g.nx,g.ny,g.nz}:std::vector<std::size_t>{},
                warm?view(temperature[s]):ArrayView<const double>{&a.inlet_temperature,1},8);
        e.rho_cp[s]=rho_cp[s];
        if(cc || model_h) {
            if(!control.variable_rho_cp) {
                e.temperature_cp_coefficients[s]={properties.inlet[s].cp,0.,0.,0.,0.};
            } else if(a.fluid==Fluid::air) e.temperature_cp_coefficients[s]=model_coefficients::model_h_air;
            else if(a.fluid==Fluid::water) e.temperature_cp_coefficients[s]=model_coefficients::model_h_water;
            else throw std::invalid_argument("full CC model enthalpy requires air or water on solved sides");
        }
    }
    return e;
}

void warm_start_model_h_coarse(const Full3DInput& input, const Full3DControl& control,
                               const Full3DThermalEvidence& e,
                               const std::array<Values, 2>& conductivity,
                               const std::array<Values, 2>& hv,
                               std::array<double, 2> constant_cp,
                               bool strict_balance,
                               std::array<Values, 3>& temperature) {
    const auto& g = input.geometry.grid;
    const std::size_t n = g.nx * g.ny * g.nz;
    if (n < 32768 || g.nx < 16 || g.ny < 16 || g.nz < 8) return;
    for (auto src : input.sources) {
        if (src.size && std::any_of(src.data, src.data + src.size, [](double v) { return v != 0.; })) return;
    }
    std::array<std::size_t, 3> fn{g.nx, g.ny, g.nz};
    std::vector<std::array<std::size_t, 3>> fmg_shapes;
    std::array<std::size_t, 3> cur = fn;
    while (cur[0] * cur[1] * cur[2] > 16384 && (cur[0] >= 12 || cur[1] >= 12 || cur[2] >= 8)) {
        std::array<std::size_t, 3> next = cur;
        if (next[0] >= 12) next[0] /= 2;
        if (next[1] >= 12) next[1] /= 2;
        if (next[2] >= 8) next[2] /= 2;
        if (next == cur || next[2] <= 1) break;
        fmg_shapes.push_back(next);
        cur = next;
    }
    if (fmg_shapes.empty()) return;

    try {
        const double t_lo = std::min(input.a.inlet_temperature, input.b.inlet_temperature);
        const double t_hi = std::max(input.a.inlet_temperature, input.b.inlet_temperature);
        const std::array<ArrayView<const double>, 3> fw{g.dx, g.dy, g.dz};
        const auto& fks = input.geometry.solid_conductivity;

        // Solve coarse-to-fine FMG cascade (e.g. 15k -> 125k -> 1M) so the fine grid
        // always starts from a 2x-coarser converged thermal field rather than jumping 64x.
        ThreadPool pool(std::max<std::size_t>(1, control.enthalpy.cpu_threads));
        std::array<std::size_t, 3> prev_shape{};
        std::array<Values, 3> prev_t;
        bool have_prev = false;

        for (auto it = fmg_shapes.rbegin(); it != fmg_shapes.rend(); ++it) {
            const auto cn = *it;
            std::array<std::vector<std::size_t>, 3> bounds;
            std::array<Values, 3> cw;
            for (std::size_t d = 0; d < 3; ++d) {
                bounds[d].resize(cn[d] + 1);
                cw[d].resize(cn[d]);
                for (std::size_t q = 0; q <= cn[d]; ++q) bounds[d][q] = (fn[d] * q) / cn[d];
                for (std::size_t q = 0; q < cn[d]; ++q) {
                    double w = 0.;
                    for (std::size_t idx = bounds[d][q]; idx < bounds[d][q + 1]; ++idx) w += fw[d][idx];
                    cw[d][q] = w;
                }
            }
            const GridView cg{cn[0], cn[1], cn[2], view(cw[0]), view(cw[1]), view(cw[2])};
            const std::size_t nc = cn[0] * cn[1] * cn[2];

            std::array<Values, 2> ck{Values(nc, 0.), Values(nc, 0.)};
            std::array<Values, 2> chv{Values(nc, 0.), Values(nc, 0.)};
            Values cks(nc, 0.);
            pool.parallel_for(0, cn[0], 2, [&](std::size_t I_lo, std::size_t I_hi) {
                for (std::size_t I = I_lo; I < I_hi; ++I) {
                    for (std::size_t J = 0; J < cn[1]; ++J) {
                        for (std::size_t K = 0; K < cn[2]; ++K) {
                            const std::size_t P = (I * cn[1] + J) * cn[2] + K;
                            double vsum = 0., k0 = 0., k1 = 0., h0 = 0., h1 = 0., ks_acc = 0.;
                            for (std::size_t i = bounds[0][I]; i < bounds[0][I + 1]; ++i) {
                                for (std::size_t j = bounds[1][J]; j < bounds[1][J + 1]; ++j) {
                                    for (std::size_t k = bounds[2][K]; k < bounds[2][K + 1]; ++k) {
                                        const std::size_t p = (i * fn[1] + j) * fn[2] + k;
                                        const double vol = g.dx[i] * g.dy[j] * g.dz[k];
                                        vsum += vol;
                                        k0 += conductivity[0][p] * vol;
                                        k1 += conductivity[1][p] * vol;
                                        h0 += hv[0][p] * vol;
                                        h1 += hv[1][p] * vol;
                                        ks_acc += fks[p] * vol;
                                    }
                                }
                            }
                            const double iv = vsum > 0. ? 1. / vsum : 0.;
                            ck[0][P] = k0 * iv; ck[1][P] = k1 * iv;
                            chv[0][P] = h0 * iv; chv[1][P] = h1 * iv;
                            cks[P] = ks_acc * iv;
                        }
                    }
                }
            });

            // Exact conservative coarse face mass fluxes.
            std::array<Faces, 2> cmass{empty_faces(cg), empty_faces(cg)};
            for (std::size_t s = 0; s < 2; ++s) {
                pool.parallel_for(0, cn[0] + 1, 2, [&](std::size_t I_lo, std::size_t I_hi) {
                    for (std::size_t I = I_lo; I < I_hi; ++I) {
                        const std::size_t fi = bounds[0][I];
                        for (std::size_t J = 0; J < cn[1]; ++J) {
                            for (std::size_t K = 0; K < cn[2]; ++K) {
                                double m = 0.;
                                for (std::size_t j = bounds[1][J]; j < bounds[1][J + 1]; ++j)
                                    for (std::size_t k = bounds[2][K]; k < bounds[2][K + 1]; ++k)
                                        m += e.mass[s][0][(fi * fn[1] + j) * fn[2] + k];
                                cmass[s][0][(I * cn[1] + J) * cn[2] + K] = m;
                            }
                        }
                    }
                });
                pool.parallel_for(0, cn[0], 2, [&](std::size_t I_lo, std::size_t I_hi) {
                    for (std::size_t I = I_lo; I < I_hi; ++I) {
                        for (std::size_t J = 0; J <= cn[1]; ++J) {
                            const std::size_t fj = bounds[1][J];
                            for (std::size_t K = 0; K < cn[2]; ++K) {
                                double m = 0.;
                                for (std::size_t i = bounds[0][I]; i < bounds[0][I + 1]; ++i)
                                    for (std::size_t k = bounds[2][K]; k < bounds[2][K + 1]; ++k)
                                        m += e.mass[s][1][(i * (fn[1] + 1) + fj) * fn[2] + k];
                                cmass[s][1][(I * (cn[1] + 1) + J) * cn[2] + K] = m;
                            }
                        }
                        for (std::size_t J = 0; J < cn[1]; ++J) {
                            for (std::size_t K = 0; K <= cn[2]; ++K) {
                                const std::size_t fk = bounds[2][K];
                                double m = 0.;
                                for (std::size_t i = bounds[0][I]; i < bounds[0][I + 1]; ++i)
                                    for (std::size_t j = bounds[1][J]; j < bounds[1][J + 1]; ++j)
                                        m += e.mass[s][2][(i * fn[1] + j) * (fn[2] + 1) + fk];
                                cmass[s][2][(I * cn[1] + J) * (cn[2] + 1) + K] = m;
                            }
                        }
                    }
                });
            }

            // Area-weighted coarse inlet openings in each side's native boundary patch order.
            std::array<Values, 2> copen;
            std::array<TemperatureBoundary, 2> cbc{};
            for (std::size_t s = 0; s < 2; ++s) {
                const auto& sd = s ? input.b : input.a;
                const std::size_t ax = static_cast<std::size_t>(sd.direction) / 2;
                const std::size_t cax0 = (ax == 0) ? 1U : 0U;
                const std::size_t cax1 = (ax == 2) ? 1U : 2U;
                copen[s].assign(cn[cax0] * cn[cax1], 0.);
                for (std::size_t P0 = 0; P0 < cn[cax0]; ++P0) {
                    for (std::size_t P1 = 0; P1 < cn[cax1]; ++P1) {
                        double oa = 0., ta = 0.;
                        for (std::size_t p0 = bounds[cax0][P0]; p0 < bounds[cax0][P0 + 1]; ++p0) {
                            for (std::size_t p1 = bounds[cax1][P1]; p1 < bounds[cax1][P1 + 1]; ++p1) {
                                const double area = fw[cax0][p0] * fw[cax1][p1];
                                ta += area;
                                std::array<std::size_t, 3> pt{};
                                pt[cax0] = p0; pt[cax1] = p1;
                                const std::size_t sq = pt[sd.solver_axes[0]] * fn[sd.solver_axes[2]] + pt[sd.solver_axes[2]];
                                const double op = sd.inlet_opening.size ? sd.inlet_opening[sq] : 1.;
                                oa += op * area;
                            }
                        }
                        copen[s][P0 * cn[cax1] + P1] = ta > 0. ? std::clamp(oa / ta, 0., 1.) : 0.;
                    }
                }
                cbc[s] = {sd.direction, sd.inlet_temperature, {}, view(copen[s]), {}};
            }

            std::array<Values, 3> ct;
            if (have_prev) {
                for (std::size_t s = 0; s < 3; ++s) {
                    ct[s] = prolong(prev_t[s], prev_shape, cn);
                    if (!finite(ct[s])) return;
                    for (double& v : ct[s]) v = std::clamp(v, t_lo, t_hi);
                }
            } else {
                ct = {
                    Values(nc, input.a.inlet_temperature),
                    Values(nc, input.b.inlet_temperature),
                    Values(nc, .5 * (input.a.inlet_temperature + input.b.inlet_temperature))
                };
            }

            ModelHControl3D mc;
            mc.max_iterations = have_prev ? 18 : 25;
            mc.q_relative_tolerance = 1e-3;
            mc.temperature_tolerance = have_prev ? 2e-2 : 1e-2;
            mc.energy_ratio_tolerance = 1e-3;
            mc.warm_start = true;
            mc.cancel = control.cancel;
            mc.context = control.context;
            mc.cpu_threads = control.enthalpy.cpu_threads;
            mc.strict_energy_balance = strict_balance;
            const ModelHFluid3D ca{input.a.fluid, view(ck[0]), view(chv[0]), view(cmass[0][0]), view(cmass[0][1]), view(cmass[0][2]), cbc[0], {}, constant_cp[0]};
            const ModelHFluid3D cb{input.b.fluid, view(ck[1]), view(chv[1]), view(cmass[1][0]), view(cmass[1][1]), view(cmass[1][2]), cbc[1], {}, constant_cp[1]};
            const TemperatureStateView cfields{writable(ct[0]), writable(ct[1]), writable(ct[2])};
            const auto cres = solve_model_h_3d(cg, ca, cb, view(cks), {}, cfields, mc);
            if (cres.stop == TemperatureStop::cancelled) throw Cancelled{};
            if (cres.stop == TemperatureStop::converged || cres.iterations > 0) {
                prev_t = std::move(ct);
                prev_shape = cn;
                have_prev = true;
            } else {
                break;
            }
        }

        if (have_prev) {
            std::array<Values, 3> prolonged;
            for (std::size_t s = 0; s < 3; ++s) {
                prolonged[s] = prolong(prev_t[s], prev_shape, fn, &pool);
                if (!finite(prolonged[s])) return;
                for (double& v : prolonged[s]) v = std::clamp(v, t_lo, t_hi);
            }
            temperature = std::move(prolonged);
        }
    } catch (const Cancelled&) {
        throw;
    } catch (...) {
        // Coarse warm-start is advisory only; keep default fine-grid initial temperature on any error.
    }
}

void warm_start_true_h_coarse(const Full3DInput& input, const Full3DControl& control,
                              const std::array<SidePhysics, 2>& physics,
                              const Full3DThermalEvidence& e,
                              const std::array<Values, 2>& hv,
                              std::array<Values, 3>& temperature) {
    const auto& g = input.geometry.grid;
    const std::size_t n = g.nx * g.ny * g.nz;
    if (n < 32768 || g.nx < 16 || g.ny < 16 || g.nz < 8) return;
    std::array<std::size_t, 3> fn{g.nx, g.ny, g.nz};
    std::vector<std::array<std::size_t, 3>> fmg_shapes;
    std::array<std::size_t, 3> cur = fn;
    while (cur[0] * cur[1] * cur[2] > 16384 && (cur[0] >= 12 || cur[1] >= 12 || cur[2] >= 8)) {
        std::array<std::size_t, 3> next = cur;
        if (next[0] >= 12) next[0] /= 2;
        if (next[1] >= 12) next[1] /= 2;
        if (next[2] >= 8) next[2] /= 2;
        if (next == cur || next[2] <= 1) break;
        fmg_shapes.push_back(next);
        cur = next;
    }
    if (fmg_shapes.empty()) return;

    try {
        const double t_lo = std::min(input.a.inlet_temperature, input.b.inlet_temperature);
        const double t_hi = std::max(input.a.inlet_temperature, input.b.inlet_temperature);
        const std::array<ArrayView<const double>, 3> fw{g.dx, g.dy, g.dz};
        const auto& fks = input.geometry.solid_conductivity;
        const std::array<ArrayView<const double>, 2> feps{input.geometry.epsilon_a, input.geometry.epsilon_b};
        ThreadPool pool(std::max<std::size_t>(1, control.enthalpy.cpu_threads));

        std::array<std::size_t, 3> prev_shape{};
        std::array<Values, 3> prev_t;
        bool have_prev = false;

        for (auto it = fmg_shapes.rbegin(); it != fmg_shapes.rend(); ++it) {
            const auto cn = *it;
            std::array<std::vector<std::size_t>, 3> bounds;
            std::array<Values, 3> cw;
            for (std::size_t d = 0; d < 3; ++d) {
                bounds[d].resize(cn[d] + 1);
                cw[d].resize(cn[d]);
                for (std::size_t q = 0; q <= cn[d]; ++q) bounds[d][q] = (fn[d] * q) / cn[d];
                for (std::size_t q = 0; q < cn[d]; ++q) {
                    double w = 0.;
                    for (std::size_t idx = bounds[d][q]; idx < bounds[d][q + 1]; ++idx) w += fw[d][idx];
                    cw[d][q] = w;
                }
            }
            const GridView cg{cn[0], cn[1], cn[2], view(cw[0]), view(cw[1]), view(cw[2])};
            const std::size_t nc = cn[0] * cn[1] * cn[2];

            std::array<Values, 2> ck{Values(nc, 0.), Values(nc, 0.)};
            std::array<Values, 2> chv{Values(nc, 0.), Values(nc, 0.)};
            std::array<Values, 2> ceps{Values(nc, 0.), Values(nc, 0.)};
            std::array<Values, 2> cpres{Values(nc, 0.), Values(nc, 0.)};
            Values cks(nc, 0.);
            pool.parallel_for(0, cn[0], 2, [&](std::size_t I_lo, std::size_t I_hi) {
                for (std::size_t I = I_lo; I < I_hi; ++I) {
                    for (std::size_t J = 0; J < cn[1]; ++J) {
                        for (std::size_t K = 0; K < cn[2]; ++K) {
                            const std::size_t P = (I * cn[1] + J) * cn[2] + K;
                            double vsum = 0., k0 = 0., k1 = 0., h0 = 0., h1 = 0.;
                            double e0 = 0., e1 = 0., p0 = 0., p1 = 0., ks_acc = 0.;
                            for (std::size_t i = bounds[0][I]; i < bounds[0][I + 1]; ++i) {
                                for (std::size_t j = bounds[1][J]; j < bounds[1][J + 1]; ++j) {
                                    for (std::size_t k = bounds[2][K]; k < bounds[2][K + 1]; ++k) {
                                        const std::size_t p = (i * fn[1] + j) * fn[2] + k;
                                        const double vol = g.dx[i] * g.dy[j] * g.dz[k];
                                        vsum += vol;
                                        k0 += e.conductivity[0][p] * vol; k1 += e.conductivity[1][p] * vol;
                                        h0 += hv[0][p] * vol; h1 += hv[1][p] * vol;
                                        e0 += feps[0][p] * vol; e1 += feps[1][p] * vol;
                                        p0 += e.pressure[0][p] * vol; p1 += e.pressure[1][p] * vol;
                                        ks_acc += fks[p] * vol;
                                    }
                                }
                            }
                            const double iv = vsum > 0. ? 1. / vsum : 0.;
                            ck[0][P] = k0 * iv; ck[1][P] = k1 * iv;
                            chv[0][P] = h0 * iv; chv[1][P] = h1 * iv;
                            ceps[0][P] = e0 * iv; ceps[1][P] = e1 * iv;
                            cpres[0][P] = p0 * iv; cpres[1][P] = p1 * iv;
                            cks[P] = ks_acc * iv;
                        }
                    }
                }
            });

            std::array<Faces, 2> cmass{empty_faces(cg), empty_faces(cg)};
            for (std::size_t s = 0; s < 2; ++s) {
                pool.parallel_for(0, cn[0] + 1, 2, [&](std::size_t I_lo, std::size_t I_hi) {
                    for (std::size_t I = I_lo; I < I_hi; ++I) {
                        const std::size_t fi = bounds[0][I];
                        for (std::size_t J = 0; J < cn[1]; ++J) {
                            for (std::size_t K = 0; K < cn[2]; ++K) {
                                double m = 0.;
                                for (std::size_t j = bounds[1][J]; j < bounds[1][J + 1]; ++j)
                                    for (std::size_t k = bounds[2][K]; k < bounds[2][K + 1]; ++k)
                                        m += e.mass[s][0][(fi * fn[1] + j) * fn[2] + k];
                                cmass[s][0][(I * cn[1] + J) * cn[2] + K] = m;
                            }
                        }
                    }
                });
                pool.parallel_for(0, cn[0], 2, [&](std::size_t I_lo, std::size_t I_hi) {
                    for (std::size_t I = I_lo; I < I_hi; ++I) {
                        for (std::size_t J = 0; J <= cn[1]; ++J) {
                            const std::size_t fj = bounds[1][J];
                            for (std::size_t K = 0; K < cn[2]; ++K) {
                                double m = 0.;
                                for (std::size_t i = bounds[0][I]; i < bounds[0][I + 1]; ++i)
                                    for (std::size_t k = bounds[2][K]; k < bounds[2][K + 1]; ++k)
                                        m += e.mass[s][1][(i * (fn[1] + 1) + fj) * fn[2] + k];
                                cmass[s][1][(I * (cn[1] + 1) + J) * cn[2] + K] = m;
                            }
                        }
                        for (std::size_t J = 0; J < cn[1]; ++J) {
                            for (std::size_t K = 0; K <= cn[2]; ++K) {
                                const std::size_t fk = bounds[2][K];
                                double m = 0.;
                                for (std::size_t i = bounds[0][I]; i < bounds[0][I + 1]; ++i)
                                    for (std::size_t j = bounds[1][J]; j < bounds[1][J + 1]; ++j)
                                        m += e.mass[s][2][(i * fn[1] + j) * (fn[2] + 1) + fk];
                                cmass[s][2][(I * cn[1] + J) * (cn[2] + 1) + K] = m;
                            }
                        }
                    }
                });
            }

            std::array<Values, 3> ct;
            if (have_prev) {
                for (std::size_t s = 0; s < 3; ++s) {
                    ct[s] = prolong(prev_t[s], prev_shape, cn);
                    if (!finite(ct[s])) return;
                    for (double& v : ct[s]) v = std::clamp(v, t_lo, t_hi);
                }
            } else {
                ct = {
                    Values(nc, input.a.inlet_temperature),
                    Values(nc, input.b.inlet_temperature),
                    Values(nc, .5 * (input.a.inlet_temperature + input.b.inlet_temperature))
                };
            }
            Values cha(nc, 0.), chb(nc, 0.);
            auto cc = control.enthalpy;
            cc.cancel = control.cancel;
            cc.context = control.context;
            cc.reference_independent_update = true;
            cc.max_iterations = have_prev ? 15 : 30;
            cc.temperature_update_tolerance = have_prev ? 2e-2 : 1e-2;
            cc.coupled_energy_tolerance = 1e-4;
            cc.equation_energy_tolerance = 1e-4;
            cc.skip_final_heos_refresh = true;
            const EnthalpySideView ca{
                input.a.fluid, input.a.inlet_temperature, input.a.inlet_pressure, view(cpres[0]),
                view(ceps[0]), view(chv[0]), view(cmass[0][0]), view(cmass[0][1]), view(cmass[0][2]),
                input.a.direction, physics[0].energy, physics[0].conductivity,
                physics[0].conductivity == ConductivitySource::local_eos ? ArrayView<const double>{} : view(ck[0])
            };
            const EnthalpySideView cb{
                input.b.fluid, input.b.inlet_temperature, input.b.inlet_pressure, view(cpres[1]),
                view(ceps[1]), view(chv[1]), view(cmass[1][0]), view(cmass[1][1]), view(cmass[1][2]),
                input.b.direction, physics[1].energy, physics[1].conductivity,
                physics[1].conductivity == ConductivitySource::local_eos ? ArrayView<const double>{} : view(ck[1])
            };
            const EnthalpyStateView cfields{writable(cha), writable(chb), writable(ct[0]), writable(ct[1]), writable(ct[2]), true, true, true};
            const auto cres = solve_enthalpy(cg, ca, cb, view(cks), cfields, cc);
            if (cres.stop == EnthalpyStop::cancelled) throw Cancelled{};
            if (cres.stop == EnthalpyStop::converged || cres.iterations > 0) {
                prev_t = std::move(ct);
                prev_shape = cn;
                have_prev = true;
            } else {
                break;
            }
        }

        if (have_prev) {
            std::array<Values, 3> prolonged;
            for (std::size_t s = 0; s < 3; ++s) {
                prolonged[s] = prolong(prev_t[s], prev_shape, fn, &pool);
                if (!finite(prolonged[s])) return;
                for (double& v : prolonged[s]) v = std::clamp(v, t_lo, t_hi);
            }
            temperature = std::move(prolonged);
        }
    } catch (const Cancelled&) {
        throw;
    } catch (...) {
        // Coarse warm-start is advisory only; keep default fine-grid initial temperature on any error.
    }
}

void ThermalRun::begin(std::size_t outer) {
    pending.emplace();auto& run=*pending;
    run.evidence=prepare(outer>0 || control.initial_solid_temperature.has_value(),outer);
    run.record.outer_index=outer;run.evidence.outer_index=outer;
    run.initial=temperature;
    if (outer == 0 && mode != Full3DThermalMode::true_h && input.solve_b
        && input.geometry.grid.nz > 1 && !control.initial_solid_temperature.has_value()) {
        const std::array<double, 2> ccp{
            (mode == Full3DThermalMode::model_h || control.variable_rho_cp) ? 0. : properties.inlet[0].cp,
            (mode == Full3DThermalMode::model_h || control.variable_rho_cp) ? 0. : properties.inlet[1].cp
        };
        const bool strict = (mode == Full3DThermalMode::model_h) ? strict_model_h(input) : true;
        warm_start_model_h_coarse(input, control, run.evidence, conductivity, hv, ccp, strict, temperature);
    }
    const bool uses_mh=uses_coupled_model_h_route(input,control);
    run.remaining=uses_mh ? model_h_3d_budget(control)
        : detail::volume_thermal_controls(control.thermal_iterations,control.model_h_iterations.max_iterations,
            control.thermal_relaxation).max_iterations;
    run.startup_attempt=0;
    run.startup_alpha_max=1.;
    run.budget=mode==Full3DThermalMode::true_h?0:run.remaining;
    start();
}

void ThermalRun::start(const Full3DThermalRunState* saved) {
    auto& run=*pending;auto& e=run.evidence;const auto& g=input.geometry.grid;
    const auto& geo=input.geometry;const bool true_h=mode==Full3DThermalMode::true_h;
    if(saved && saved->enthalpy) {start_enthalpy(&*saved->enthalpy);return;}
    const bool uses_mh=uses_coupled_model_h_route(input,control);
    auto tc=detail::volume_thermal_controls(control.thermal_iterations,control.model_h_iterations.max_iterations,
        control.thermal_relaxation);
    const auto total=uses_mh ? model_h_3d_budget(control) : tc.max_iterations;
    tc.max_iterations=run.budget;tc.cancel=control.cancel;tc.context=control.context;
    std::array<TemperatureBoundary,2> bc;
    for(std::size_t s=0;s<2;++s)bc[s]={active(s)?side(s).direction:3,side(s).inlet_temperature,{},
        active(s)?side(s).inlet_opening:ArrayView<const double>{},view(e.inlet_capacity[s])};
    const TemperatureStateView fields{writable(temperature[0]),writable(temperature[1]),writable(temperature[2])};
    const auto prescribed=input.solve_b?ArrayView<const double>{}:view(run.initial[1]);
    if(true_h) {
        if(std::any_of(input.sources.begin(),input.sources.end(),[](auto source){
            return source.size && std::any_of(source.data,source.data+source.size,[](double x){return x!=0.;});}))
            throw std::invalid_argument("full 3D true-h energy does not support physical sources");
        for(const auto& t:temperature)if(!finite(t))throw std::domain_error("nonfinite full 3D thermal return");
        ranges.temperature(temperature,"main","real-cell(x,y,z)-return");
        // The next checkpoint must own an active EOS solve, not completed preparation.
        start_enthalpy();
        return;
    }
    auto ba=bc[0],bb=bc[1];ba.capacity_flux={};bb.capacity_flux={};
    auto* audit=&e.physical_audit.emplace();
    if(g.nz==1 && mode!=Full3DThermalMode::model_h) {
        for(std::size_t s=0;s<2;++s)
            if(active(s)&&std::any_of(e.mass[s][2].begin(),e.mass[s][2].end(),[](double value){return value!=0.;}))
                throw std::invalid_argument("Nz=1 model enthalpy requires zero mass on both z boundaries");
        const double depth=sum(g.dz);
        const GridView planar{g.nx,g.ny,1,g.dx,g.dy,{&unit_depth,1}};
        for(std::size_t s=0;s<2;++s)for(std::size_t axis=0;axis<2;++axis) {
            planar_mass[s][axis]=e.mass[s][axis];
            for(double& value:planar_mass[s][axis])value/=depth;
        }
        ModelHControl2D mc;
        mc.max_iterations=run.budget;
        mc.q_relative_tolerance=2e-8;
        mc.warm_start=true;
        mc.cancel=control.cancel;
        mc.context=control.context;
        mc.second_order_b=false;
        mc.strict_energy_balance=true;
        mc.step_limit=run.startup_alpha_max;
        mc.cpu_threads=control.enthalpy.cpu_threads;
        const auto settings=model_h_common::apply_iteration_tolerances(mc,control.model_h_iterations,total);
        if(!saved)run.record.model_h_iterations.push_back(settings);
        const ModelHFluid2D a{input.a.fluid,view(conductivity[0]),view(hv[0]),view(planar_mass[0][0]),view(planar_mass[0][1]),ba};
        const ModelHFluid2D b{input.b.fluid,view(conductivity[1]),view(hv[1]),view(planar_mass[1][0]),view(planar_mass[1][1]),bb};
        if(saved) {
            auto state=*saved->model_h_2d;state.iteration.temperature=temperature;
            model_h_2d=std::make_unique<ModelHRun2D>(planar,a,b,geo.solid_conductivity,fields,mc,state,prescribed,audit);
        } else model_h_2d=std::make_unique<ModelHRun2D>(planar,a,b,geo.solid_conductivity,fields,mc,prescribed,audit);
    } else {
        // Unified 3D Coupled Newton-GMRES + Block-GMG thermal solver for both variable-cp and constant-cp routes.
        ModelHControl3D mc;
        mc.max_iterations=run.budget;
        mc.q_relative_tolerance=1e-4;
        mc.warm_start=true;
        mc.cancel=control.cancel;
        mc.context=control.context;
        mc.cpu_threads=control.enthalpy.cpu_threads;
        mc.strict_energy_balance=(mode==Full3DThermalMode::model_h) ? strict_model_h(input) : true;
        mc.step_limit=run.startup_alpha_max;
        const auto settings=model_h_common::apply_iteration_tolerances(mc,control.model_h_iterations,total);
        if(!saved)run.record.model_h_iterations.push_back(settings);
        double prev_dt=0.;
        const bool relaxed=!saved && use_relaxed_intermediate_thermal(run.record.outer_index, prev_dt);
        last_thermal_was_strict=!relaxed;
        if (relaxed) {
            if (run.record.outer_index == 0) {
                mc.temperature_tolerance = 5e-2;
                mc.q_relative_tolerance = 2e-3;
                mc.energy_ratio_tolerance = 5e-4;
            } else {
                mc.temperature_tolerance = std::clamp(5e-3 * prev_dt, 1e-3, 2e-2);
                mc.q_relative_tolerance = 5e-4;
                mc.energy_ratio_tolerance = 1e-4;
            }
        }
        const double cp_a=(mode==Full3DThermalMode::model_h || control.variable_rho_cp) ? 0. : properties.inlet[0].cp;
        const double cp_b=(mode==Full3DThermalMode::model_h || control.variable_rho_cp) ? 0. : properties.inlet[1].cp;
        const ModelHFluid3D a{input.a.fluid,view(conductivity[0]),view(hv[0]),view(e.mass[0][0]),view(e.mass[0][1]),view(e.mass[0][2]),ba,input.sources[0],cp_a};
        const ModelHFluid3D b{input.b.fluid,view(conductivity[1]),view(hv[1]),view(e.mass[1][0]),view(e.mass[1][1]),view(e.mass[1][2]),bb,input.sources[1],cp_b};
        if(saved) {
            auto state=*saved->model_h_3d;state.iteration.temperature=temperature;
            model_h_3d=std::make_unique<ModelHRun3D>(g,a,b,geo.solid_conductivity,input.sources[2],fields,mc,state,prescribed,audit);
        } else model_h_3d=std::make_unique<ModelHRun3D>(g,a,b,geo.solid_conductivity,input.sources[2],fields,mc,prescribed,audit);
    }
    if((model_h_3d && model_h_3d->phase()==ModelHPhase::cancelled)
       || (model_h_2d && model_h_2d->phase()==ModelHPhase::cancelled))throw Cancelled{};
}

void ThermalRun::start_enthalpy(const EnthalpyRunState* saved) {
    auto& run=*pending;auto& e=run.evidence;const auto& g=input.geometry.grid;
    if(!saved) {
        for(std::size_t s=0;s<2;++s) {
            auto faces=e.face_velocity[s];
            balance_outflow(g,side(s).direction,faces,multiply(epsilon(s),view(result.flow[s].density_real)));
            const auto projected=staggered.project_capacity_faces(g,epsilon(s),view(result.flow[s].density_real),views(faces),control.enthalpy.cpu_threads);
            e.mass[s]=mass_faces(g,projected.velocity,epsilon(s),result.flow[s].density_real);
            if(const auto* error=port_check::energy_error(g,side(s),e.mass[s]))throw std::invalid_argument(error);
            e.enthalpy[s].resize(temperature[s].size());
        }
        if(run.record.outer_index==0 && !control.initial_solid_temperature.has_value()) {
            warm_start_true_h_coarse(input,control,physics,e,hv,temperature);
        }
        for(std::size_t s=0;s<2;++s) {
            record_property_samples(e.property_sampling,s,static_cast<std::int64_t>(run.record.outer_index),"thermal",
                physics[s].eos_energy()?"HEOS":"model_resource","current_thermal_iterate",
                physics[s].eos_energy()?"last_thermal_input_absolute":nullptr,
                physics[s].eos_energy()?"local_evaluation":"integral_cp_T",{"energy_relation"});
            if(physics[s].conductivity==ConductivitySource::local_eos)
                record_property_samples(e.property_sampling,s,static_cast<std::int64_t>(run.record.outer_index),"thermal","HEOS",
                    "current_thermal_iterate","last_thermal_input_absolute","local_evaluation",{"conductivity"});
            else record_property_samples(e.property_sampling,s,static_cast<std::int64_t>(run.record.outer_index),"thermal",
                "outer_property_state",run.record.outer_index?"previous_thermal_return":"inlet","inlet","copy",{"conductivity"});
        }
    }
    auto c=control.enthalpy;c.cancel=control.cancel;c.context=control.context;
    c.reference_independent_update=true;
    double prev_dt=0.;
    const bool relaxed=!saved && use_relaxed_intermediate_thermal(run.record.outer_index, prev_dt);
    last_thermal_was_strict=!relaxed;
    if (relaxed) {
        c.skip_final_heos_refresh = true;
        if (run.record.outer_index == 0) {
            c.temperature_update_tolerance = std::max(c.temperature_update_tolerance, 5e-2);
            c.update_tolerance = std::max(c.update_tolerance, 1e-3);
            c.coupled_energy_tolerance = 2e-3;
            c.equation_energy_tolerance = 5e-4;
        } else {
            c.temperature_update_tolerance = std::max(c.temperature_update_tolerance,
                                                      std::clamp(5e-3 * prev_dt, 5e-4, 2e-2));
            c.update_tolerance = std::max(c.update_tolerance,
                                          std::clamp(1e-4 * prev_dt, 1e-5, 5e-4));
            c.coupled_energy_tolerance = 5e-4;
            c.equation_energy_tolerance = 1e-4;
        }
    }
    const EnthalpySideView a{input.a.fluid,input.a.inlet_temperature,input.a.inlet_pressure,view(e.pressure[0]),epsilon(0),view(hv[0]),view(e.mass[0][0]),view(e.mass[0][1]),view(e.mass[0][2]),input.a.direction,
        physics[0].energy,physics[0].conductivity,
        physics[0].conductivity==ConductivitySource::local_eos?ArrayView<const double>{}:view(e.conductivity[0])};
    const EnthalpySideView b{input.b.fluid,input.b.inlet_temperature,input.b.inlet_pressure,view(e.pressure[1]),epsilon(1),view(hv[1]),view(e.mass[1][0]),view(e.mass[1][1]),view(e.mass[1][2]),input.b.direction,
        physics[1].energy,physics[1].conductivity,
        physics[1].conductivity==ConductivitySource::local_eos?ArrayView<const double>{}:view(e.conductivity[1])};
    const EnthalpyStateView fields{writable(e.enthalpy[0]),writable(e.enthalpy[1]),writable(temperature[0]),writable(temperature[1]),writable(temperature[2]),true,true,true};
    auto* audit=&e.physical_audit.emplace();
    if(saved) {
        auto state=*saved;state.fields={e.enthalpy[0],e.enthalpy[1],temperature[0],temperature[1],temperature[2]};
        enthalpy=std::make_unique<EnthalpyRun>(g,a,b,input.geometry.solid_conductivity,fields,c,state,audit);
    } else enthalpy=std::make_unique<EnthalpyRun>(g,a,b,input.geometry.solid_conductivity,fields,c,audit);
    if(enthalpy->phase()==EnthalpyPhase::cancelled)throw Cancelled{};
}

bool ThermalRun::advance() {
    auto& run=*pending;auto& e=run.evidence;auto& record=run.record;const auto& g=input.geometry.grid;
    if(enthalpy) {
        if(enthalpy->phase()==EnthalpyPhase::active && enthalpy->advance()==EnthalpyPhase::active)return false;
        e.true_h=enthalpy->take_result(&e.actual_conductivity);enthalpy.reset();
        const auto& r=*e.true_h;if(r.stop==EnthalpyStop::cancelled)throw Cancelled{};
        if(!r.final_audit || !r.final_audit->fluid_equations_computed)e.physical_audit.reset();
        if(e.physical_audit)for(std::size_t s=0;s<2;++s)
            e.physical_audit->boundary_complete=e.physical_audit->boundary_complete && !port_check::energy_error(g,side(s),e.mass[s]);
        record.thermal_converged=r.stop==EnthalpyStop::converged;record.thermal_iterations=r.iterations;record.thermal_residual=r.residual;
        properties.check_water(temperature,e.pressure);
        for(const auto& t:temperature)if(!finite(t))throw std::domain_error("nonfinite full 3D true-h return");
        ranges.temperature(temperature,"main","real-cell(x,y,z)-return");
        for(std::size_t s=0;s<2;++s) {
            e.enthalpy_boundary_power[s]=enthalpy_boundary_power(g,view(e.enthalpy[s]),views(e.mass[s]),
                r.inlet_enthalpy[s],true);
        }
        finish();return true;
    }
    TemperatureResult solved{};
    if(model_h_3d) {
        if(model_h_3d->phase()==ModelHPhase::active && model_h_3d->advance()==ModelHPhase::active)return false;
        auto value=model_h_3d->take_result();model_h_3d.reset();
        solved={value.stop,value.iterations,value.residual,value.q_b};
        if(value.stop!=TemperatureStop::cancelled) {
            const bool call_boundary_complete=e.physical_audit
                ? e.physical_audit->boundary_complete
                : (!value.audit_available || value.audit.boundary_complete);
            record.model_h_coupled_calls.push_back({
                value.total_krylov_steps, value.max_step_krylov_steps, value.factorizations,
                value.max_step_true_residual, call_boundary_complete, value.linear_steps
            });
        }
        if(!value.physical_audit_available)e.physical_audit.reset();
        if(mode==Full3DThermalMode::model_h) {
            if(strict_model_h(input))e.temperature_algorithm="model_h_tface_sou_sou_strict_newton_gmres_ilut_v1";
            e.model_h=std::move(value);
        } else e.temperature_algorithm="model_h_tface_sou_sou_strict_newton_gmres_ilut_v1";
    } else if(model_h_2d) {
        if(model_h_2d->phase()==ModelHPhase::active && model_h_2d->advance()==ModelHPhase::active)return false;
        const auto value=model_h_2d->take_result();model_h_2d.reset();
        solved={value.stop,value.iterations,value.residual,value.q_b};
        if(value.stop!=TemperatureStop::cancelled) {
            const bool call_boundary_complete=e.physical_audit
                ? e.physical_audit->boundary_complete
                : (!value.audit_available || value.audit.boundary_complete);
            record.model_h_coupled_calls.push_back({
                value.total_krylov_steps, value.max_step_krylov_steps, value.factorizations,
                value.max_step_true_residual, call_boundary_complete, value.linear_steps
            });
        }
        if(!value.physical_audit_available)e.physical_audit.reset();
        e.temperature_algorithm="model_h_tface_sou_fou_strict_newton_gmres_ilut_v1";
        if(e.physical_audit) {
            auto& audit=*e.physical_audit;const double depth=sum(g.dz);
            for(auto& phase:audit.advective_out)for(auto& plane:phase)for(double& v:plane)v*=depth;
            for(auto& phase:audit.diffusive_out)for(auto& plane:phase)for(double& v:plane)v*=depth;
            for(auto& phase:audit.residual)for(double& v:phase)v*=depth;
            for(double& v:audit.source_integral)v*=depth;
            audit.prescribed_b_power*=depth;
        }
    } else {
        throw std::logic_error("full 3D thermal run has no active solver");
    }
    if(solved.stop==TemperatureStop::cancelled)throw Cancelled{};
    record.thermal_converged=solved.stop==TemperatureStop::converged;
    record.thermal_iterations=solved.iterations;record.thermal_residual=solved.residual;
    const bool startup=mode==Full3DThermalMode::model_h
        && (input.a.fluid==Fluid::water || input.b.fluid==Fluid::water) && record.outer_index==0;
    try {
        properties.check_water(temperature,e.pressure);
        for(const auto& t:temperature)if(!finite(t))throw std::domain_error("nonfinite full 3D thermal return");
    } catch(const WaterStateError& error) {
        if(!startup || !std::all_of(temperature.begin(),temperature.end(),finite))throw;
        run.remaining-=std::min(run.remaining,record.thermal_iterations);
        const double next_alpha=0.5*run.startup_alpha_max;
        if(!run.remaining || next_alpha<water_startup_alpha_min*0.999999)throw;
        record.rejected_startup_iterations.push_back(record.thermal_iterations);
        record.rejected_startup_reasons.push_back(error.what());
        ++run.startup_attempt;
        run.startup_alpha_max=next_alpha;
        run.budget=1;
        temperature=run.initial;
        start();return false;
    }
    if(startup) {
        run.remaining-=std::min(run.remaining,record.thermal_iterations);
        const auto total=model_h_3d_budget(control);
        record.startup_total_iterations=total-run.remaining;
    }
    ranges.temperature(temperature,"main","real-cell(x,y,z)-return");
    finish();return true;
}

void ThermalRun::finish() {
    auto& e=pending->evidence;auto& record=pending->record;
    e.temperature=temperature;
    if(e.model_h) {
        record.model_h=e.model_h;auto& audit=record.model_h->audit;
        Values{}.swap(audit.solid_residual);
        for(auto& s:audit.sides) {
            Values{}.swap(s.residual);Values{}.swap(s.inlet_diffusion);
            for(auto& b:s.boundaries)Values{}.swap(b.enthalpy_faces);
        }
    }
    record.true_h=e.true_h;
    for(std::size_t s=0;s<2;++s)if(active(s)) {
        record.pressure_reference[s]=result.flow[s].pressure_reference;
        record.pressure_range[s]={*std::min_element(e.pressure[s].begin(),e.pressure[s].end()),
                                  *std::max_element(e.pressure[s].begin(),e.pressure[s].end())};
    }
}

void ThermalRun::refresh_properties(std::size_t outer,bool defer_a_density) {
    evaluate_properties(outer,defer_a_density,conductivity,rho_cp,result.property_sampling,ranges);
}

void ThermalRun::evaluate_properties(std::size_t outer, bool defer_a_density,
        std::array<Values,2>& next_conductivity, std::array<Values,2>& next_rho_cp,
        std::vector<PropertySample>& sampling, RangeRecorder& observations) {
    const auto& g=input.geometry.grid;
    for(std::size_t s=0;s<2;++s) {
        const auto& a=side(s);
        record_property_samples(sampling,s,static_cast<std::int64_t>(outer),"property_post",
            uses_co2_eos(a.fluid)?"HEOS":"model_resource","current_thermal_return","inlet",
            "side_porosity_times_k_plus_inlet_dispersion",{"conductivity"});
        if(!(control.variable_rho_cp && a.fluid==Fluid::air && active(s)))
            record_property_samples(sampling,s,static_cast<std::int64_t>(outer),"property_post",
                uses_co2_eos(a.fluid)?"HEOS":"model_resource","current_thermal_return","inlet",
                s==0&&control.variable_rho_cp?"current_SIMPLE_density_times_cp":"local_rho_times_cp",{"rho_cp"});
        unsigned mask=4;
        if(s==0 || !(control.variable_rho_cp && a.fluid==Fluid::air && active(s)))mask|=8;
        if((s==0 && !control.variable_rho_cp) || (s==1 && !(control.variable_rho_cp && a.fluid==Fluid::air && active(s))))mask|=1;
        observations.property(s,"property","property-refresh","real-cell(x,y,z)",{g.nx,g.ny,g.nz},view(temperature[s]),mask);
        properties.prefetch_parallel(s,temperature[s],control.enthalpy.cpu_threads);
        for(std::size_t p=0;p<temperature[s].size();++p) {
            const auto property=properties.sample(s,p,temperature[s]);
            next_conductivity[s][p]=epsilon(s)[p]*property.k+dispersion[s];
            // A consumes its freshly completed relaxed SIMPLE density. B's
            // non-air branch samples unrelaxed inlet-pressure properties here,
            // before B's subsequent flow update. Air refreshes before thermal.
            if(s==0 && control.variable_rho_cp && a.fluid!=Fluid::air) {
                next_rho_cp[s][p]=defer_a_density?property.cp:result.flow[s].density_real[p]*property.cp;
            } else if(!(control.variable_rho_cp && a.fluid==Fluid::air && active(s))) {
                next_rho_cp[s][p]=property.rho*property.cp;
            }
        }
    }
}

void ThermalRun::finish_deferred_a_density() {
    if(!control.variable_rho_cp || input.a.fluid==Fluid::air)return;
    // The property refresh stored cp until A returned its new density.
    for(std::size_t p=0;p<rho_cp[0].size();++p)
        rho_cp[0][p]=result.flow[0].density_real[p]*rho_cp[0][p];
}

void ThermalRun::snapshot(Full3DRunState& state) const {
    state.dispersion=dispersion;state.hv_ratio=hv_ratio;
    state.conductivity=conductivity;state.rho_cp=rho_cp;state.hv=hv;
    state.temperature=temperature;
    if(pending) {
        state.thermal=pending;auto& saved=*state.thermal;
        if(enthalpy) {saved.enthalpy=enthalpy->snapshot();saved.enthalpy->fields={};}
        else if(model_h_2d) {saved.model_h_2d=model_h_2d->snapshot();saved.model_h_2d->iteration.temperature={};}
        else if(model_h_3d) {saved.model_h_3d=model_h_3d->snapshot();saved.model_h_3d->iteration.temperature={};}
    }
}

void ThermalRun::restore_fields(const Full3DRunState& state) {
    dispersion=state.dispersion;hv_ratio=state.hv_ratio;
    conductivity=state.conductivity;rho_cp=state.rho_cp;hv=state.hv;
    temperature=state.temperature;
}

void ThermalRun::restore_active(const std::optional<Full3DThermalRunState>& state) {
    if(state) {
        pending=state;start(&*state);
        pending->model_h_2d.reset();pending->model_h_3d.reset();
        pending->enthalpy.reset();
    }
}

void finish_result(const Full3DInput& input,const Full3DControl& control,
                   Full3DResult& result,TransportProperties& properties,ThermalRun& thermal,
                   RangeRecorder& ranges) {
    const auto& temperature=thermal.temperature;const auto& hv=thermal.hv;
    const auto mode=thermal.mode;const auto& physics=thermal.physics;auto& eos=thermal.eos;
    const auto side=[&](std::size_t s)->const Full3DSide& {return s?input.b:input.a;};
    const auto active=[&](std::size_t s) {return !s || input.solve_b;};
    const auto epsilon=[&](std::size_t s) {return s?input.geometry.epsilon_b:input.geometry.epsilon_a;};
    const auto& g=input.geometry.grid;
    const bool true_h_pair=uses_co2_eos(input.a.fluid) || uses_co2_eos(input.b.fluid);
    const bool candidate=result.thermal.true_h.has_value();
    if(!true_h_pair || mode==Full3DThermalMode::true_h)
        ranges.temperature(temperature,"final","real-cell(x,y,z)");
    result.finite_fields=std::all_of(temperature.begin(),temperature.end(),finite);
    result.simple_ok=true;result.envelope_ok=true;
    const auto n=shape(g);
    for(std::size_t i=0;i<g.nx;++i) for(std::size_t j=0;j<g.ny;++j) for(std::size_t k=0;k<g.nz;++k) {
        const std::array<std::size_t,3> cell{i,j,k};const auto p=index(n,cell);const double vol=g.dx[i]*g.dy[j]*g.dz[k];
        for(std::size_t s=0;s<2;++s) {
            const double exchange=((candidate?result.thermal.hv[s][p]:hv[s][p])
                *(temperature[2][p]-temperature[s][p]))*vol;
            result.solid_exchange[s]+=exchange;
            if(active(s) && cell[side(s).direction/2]>0 && cell[side(s).direction/2]+1<n[side(s).direction/2])
                result.interior_exchange[s]+=exchange;
        }
    }
    result.energy_imbalance=std::abs(result.solid_exchange[0]+result.solid_exchange[1])
        /(std::abs(result.solid_exchange[0])+std::abs(result.solid_exchange[1])+1e-30);
    result.interior_duty=result.interior_exchange[1]!=0.? .5*(std::abs(result.interior_exchange[0])+std::abs(result.interior_exchange[1]))
        :std::abs(result.interior_exchange[0]);
    result.interior_imbalance=std::abs(std::abs(result.interior_exchange[0])-std::abs(result.interior_exchange[1]))
        /std::max({std::abs(result.interior_exchange[0]),std::abs(result.interior_exchange[1]),1e-30});
    for(std::size_t s=0;s<2;++s) {
        if(!active(s)) {
            result.outlet_temperature[s]=std::numeric_limits<double>::quiet_NaN();
            result.inlet_mass[s]=std::numeric_limits<double>::quiet_NaN();continue;
        }
        const auto& a=side(s);auto& f=result.flow[s];const auto sg=grid(f);
        // Kept capacity routes report EOS duty separately from their thermal update.
        const auto reporting_energy=mode==Full3DThermalMode::true_h
            ?physics[s].energy:EnergyRelation::eos_h_TP;
        if(uses_co2_eos(a.fluid) && temperature[s].size()>=8192 && control.enthalpy.cpu_threads>1) {
            const std::size_t lanes=std::min<std::size_t>(control.enthalpy.cpu_threads,16);
            std::vector<std::exception_ptr> errors(lanes);
            ThreadPool pool(lanes);
            pool.parallel_for_chunks(0,temperature[s].size(),1024,[&](std::size_t lo,std::size_t hi,std::size_t lane) {
                try {
                    EnthalpyEOS local_eos;
                    for(std::size_t p=lo;p<hi;++p)
                        local_eos.validate(a.fluid,temperature[s][p],f.pressure_real[p],"3D final report state");
                } catch(...) {
                    if(!errors[lane])errors[lane]=std::current_exception();
                }
            });
            for(auto& err:errors)if(err)std::rethrow_exception(err);
        } else for(std::size_t p=0;p<temperature[s].size();++p) {
            if(a.fluid==Fluid::water) properties.evaluator.check_water(temperature[s][p],f.pressure_real[p]);
            else if(uses_co2_eos(a.fluid)) eos.validate(a.fluid,temperature[s][p],f.pressure_real[p],"3D final report state");
        }
        f.inlet_pressure=inlet_state(a,f);
        const auto port=inlet_pressure_state(sg,view(f.pressure),view(f.inlet_opening),view(f.outlet_opening),f.pressure_reference,a.inlet_pressure);
        result.pressure_drop[s]=port.realized_Pa-port.outlet_Pa;
        const auto local_temperature=to_solver(g,a,view(temperature[s]));
        const auto eps=to_solver(g,a,epsilon(s));
        double mass_in=0.,mass_out=0.,signed_in=0.,signed_out=0.,weighted_t=0.,weighted_h=0.,plain_t=0.,plain_h=0.;
        for(std::size_t i=0;i<sg.nx;++i) for(std::size_t k=0;k<sg.nz;++k) {
            const auto in=(i*sg.ny)*sg.nz+k,out=(i*sg.ny+sg.ny-1)*sg.nz+k;
            const auto vin=i*(sg.ny+1)*sg.nz+k,vout=(i*(sg.ny+1)+sg.ny)*sg.nz+k;
            const double area=sg.dx[i]*sg.dz[k];
            const double m_in=f.density[in]*f.v[vin]*area,m_out=f.density[out]*f.v[vout]*area;
            signed_in+=m_in*eps[in];signed_out+=m_out*eps[out];
            result.physical_mass_in[s]+=std::abs(m_in);result.physical_mass_out[s]+=std::abs(m_out);
            mass_in+=((f.density[in]*std::abs(f.v[vin]))*area)*eps[in];
            const double weight=((f.density[out]*std::abs(f.v[vout]))*area)*eps[out];
            mass_out+=weight;weighted_t+=local_temperature[out]*weight;plain_t+=local_temperature[out];
            if(true_h_pair && !candidate) {
                const double pressure=f.pressure_reference+f.pressure[out];
                eos.validate(a.fluid,local_temperature[out],pressure,"3D final outlet enthalpy");
                const double h=eos.bracket_enthalpy(a.fluid,local_temperature[out],pressure,reporting_energy);
                weighted_h+=h*weight;plain_h+=h;
            }
        }
        result.inlet_mass[s]=mass_in;
        result.mass_imbalance[s]=std::abs(signed_in-signed_out)/(std::abs(signed_in)+1e-30);
        result.outlet_temperature[s]=mass_out<1e-30?plain_t/(sg.nx*sg.nz):weighted_t/mass_out;
        if(!true_h_pair) {
            Values outlet(sg.nx*sg.nz);
            for(std::size_t i=0;i<sg.nx;++i) for(std::size_t k=0;k<sg.nz;++k)
                outlet[i*sg.nz+k]=local_temperature[(i*sg.ny+sg.ny-1)*sg.nz+k];
            ranges.property(s,"property_state","final","outlet-cell-face(real-transverse-axes)",
                {sg.nx,sg.nz},view(outlet),15);
        }
        if(candidate || (result.thermal.temperature_algorithm && result.thermal.physical_audit)) {
            const auto& evidence=result.thermal;
            const int axis=a.direction/2;const bool reverse=a.direction%2;
            double thermal_in=0.,thermal_out=0.,thermal_temperature=0.;
            boundary(g,axis,reverse,[&](std::size_t,std::size_t,std::size_t f,double) {
                thermal_in+=std::max((reverse?-1.:1.)*evidence.mass[s][axis][f],0.);
            });
            boundary(g,axis,!reverse,[&](std::size_t,std::size_t p,std::size_t f,double) {
                const double weight=std::max((reverse?-1.:1.)*evidence.mass[s][axis][f],0.);
                thermal_out+=weight;thermal_temperature+=weight*evidence.temperature[s][p];
            });
            result.inlet_mass[s]=thermal_in;
            result.outlet_temperature[s]=thermal_out>0.?thermal_temperature/thermal_out
                :std::numeric_limits<double>::quiet_NaN();
            if(evidence.temperature_algorithm && evidence.physical_audit) {
                double q=0.;
                for(const auto& plane:evidence.physical_audit->advective_out[s])
                    for(double value:plane) q-=value;
                result.duty[s]=evidence.physical_audit->boundary_complete?std::abs(q)
                    :std::numeric_limits<double>::quiet_NaN();
            } else result.duty[s]=std::abs(s==0?evidence.true_h->q_a:evidence.true_h->q_b);
        } else if(true_h_pair) {
            eos.validate(a.fluid,a.inlet_temperature,a.inlet_pressure,"3D final inlet enthalpy");
            const double hin=eos.bracket_enthalpy(a.fluid,a.inlet_temperature,a.inlet_pressure,reporting_energy);
            const double hout=mass_out<1e-30?plain_h/(sg.nx*sg.nz):weighted_h/mass_out;
            result.duty[s]=std::abs(mass_in*(hin-hout));
        } else result.duty[s]=std::abs(mass_in*properties.inlet[s].cp*(a.inlet_temperature-result.outlet_temperature[s]));
        if(result.thermal.model_h) {
            const auto& audit=result.thermal.model_h->audit.sides[s];
            result.duty[s]=audit.boundary_complete && std::isfinite(audit.advective_in)?std::abs(audit.advective_in):std::numeric_limits<double>::quiet_NaN();
        }
        auto& speed=f.speed_real;speed.resize(f.density.size());
        for(std::size_t p=0;p<speed.size();++p)
            speed[p]=std::sqrt(f.velocity_real[0][p]*f.velocity_real[0][p]+f.velocity_real[1][p]*f.velocity_real[1][p]
                              +f.velocity_real[2][p]*f.velocity_real[2][p]);
        result.finite_fields=result.finite_fields && finite(speed);
        result.simple_ok=result.simple_ok && f.last.stop==SimpleStop::tol;
        result.minimum_pressure[s]=*std::min_element(f.pressure_real.begin(),f.pressure_real.end());
        if(a.fluid==Fluid::air) {
            result.maximum_mach[s]=mach_field_max(view(speed),view(temperature[s]));
            const auto envelope=gate_solution(result.minimum_pressure[s],*std::max_element(speed.begin(),speed.end()),
                a.inlet_temperature,control.envelope_mode==0?"raise":(control.envelope_mode==1?"warn":"off"),
                s?"3D-B":"3D-A",1.,result.maximum_mach[s]);
            result.envelope_ok=result.envelope_ok && envelope.valid;
            for(const auto& why:envelope.reasons) result.envelope_reasons.push_back(std::string(s?"[B] ":"[A] ")+why);
        }
    }
    if(input.solve_b && true_h_pair && result.duty[0]>1. && result.duty[1]>1.)
        result.enthalpy_imbalance=std::abs(result.duty[0]-result.duty[1])/std::max(result.duty[0],result.duty[1]);
    result.thermal_ok=!result.outer.empty() && result.outer.back().thermal_converged;
    result.converged=result.simple_ok && result.thermal_ok && result.outer_ok && result.finite_fields && result.envelope_ok;
    result.final_conductivity=std::move(thermal.conductivity);result.final_rho_cp=std::move(thermal.rho_cp);
    for(std::size_t s=0;s<2;++s)result.inlet_cp[s]=properties.inlet[s].cp;
}

struct Runtime {
    const Full3DInput& input; const Full3DControl& control;
    Full3DResult result;
    TransportProperties properties;
    RangeRecorder ranges;
    FlowRun flow;
    ThermalRun thermal;
    std::array<Values,3> previous;
    Runtime(const Full3DInput& i,const Full3DControl& c)
        :input(i),control(c),properties(i),ranges{i,result.range_observations},
         flow(i,c,result,properties,ranges),thermal(i,c,result,properties,ranges) {}

    void initialize() {
        for(std::size_t s=0;s<2;++s) {
            const auto& a=s?input.b:input.a;
            properties.inlet[s]=properties.evaluator.evaluate(a.fluid,a.inlet_temperature,a.inlet_pressure);
            if(s==0 || input.solve_b)flow.initialize(s);
            thermal.initialize_side(s);
        }
        thermal.initialize_temperature();
    }
};

// Only the driver publishes a property update. An A checkpoint still owns the
// original thermal arrays, flow B and closure records.
struct PostFlowDraft {
    std::array<Values,2> conductivity, rho_cp;
    std::vector<PropertySample> sampling;
    std::vector<RangeObservation> observations;
    Full3DFlowState side;

    explicit PostFlowDraft(Runtime& r)
        :conductivity(r.thermal.conductivity),rho_cp(r.thermal.rho_cp),
         sampling(r.result.property_sampling),observations(r.result.range_observations) {
        RangeRecorder ranges{r.input,observations};
        const auto outer=r.result.outer.size()-1;
        r.thermal.evaluate_properties(outer,true,conductivity,rho_cp,sampling,ranges);
        const auto& b=r.result.flow[1];
        side.density=b.density;
        side.viscosity=b.viscosity;
        side.effective_viscosity.resize(b.effective_viscosity.size());
        side.inlet_velocity=b.inlet_velocity;
        side.pressure_reference=b.pressure_reference;
        side.pressure_iterations=b.pressure_iterations;
        r.flow.prepare(1,outer,r.result.outer.back().inlet_pressure[1],r.thermal.temperature[1],side,ranges);
    }

    void publish(Runtime& r) {
        r.thermal.conductivity=std::move(conductivity);
        r.thermal.rho_cp=std::move(rho_cp);
        r.thermal.finish_deferred_a_density();
        r.result.property_sampling=std::move(sampling);
        r.result.range_observations=std::move(observations);
        auto& b=r.result.flow[1];
        b.temperature=std::move(side.temperature);
        b.density=std::move(side.density);
        b.viscosity=std::move(side.viscosity);
        b.effective_viscosity=std::move(side.effective_viscosity);
        b.inlet_velocity=std::move(side.inlet_velocity);
        b.pressure_reference=side.pressure_reference;
        b.pressure_iterations=std::move(side.pressure_iterations);
        b.property_sampling=std::move(side.property_sampling);
    }
};

constexpr std::array<Values Full3DFlowState::*,10> writable_flow_fields{
    &Full3DFlowState::u,&Full3DFlowState::v,&Full3DFlowState::w,&Full3DFlowState::pressure,
    &Full3DFlowState::pressure_correction,&Full3DFlowState::d_u,&Full3DFlowState::d_v,
    &Full3DFlowState::d_w,&Full3DFlowState::density,&Full3DFlowState::inlet_velocity
};

using FlowEvent=detail::CheckpointFlowProbe::Event;
void observe_flow(detail::CheckpointFlowProbe* probe, FlowEvent event, std::size_t step=0) {
    if(probe)probe->observe(probe->context,event,step);
}

struct PrivateFlowB {
    detail::CheckpointFlowProbe* probe;
    Full3DFlowState state;
    std::unique_ptr<Simple3DSolver> simple;
    std::atomic<bool> discard{false},handoff{false};
    bool polled=false;
    std::vector<unsigned char> polls;
    std::exception_ptr error;
    bool started=false;
    std::future<void> worker;

    explicit PrivateFlowB(detail::CheckpointFlowProbe* p):probe(p) {}
    static bool cancelled(void* context) {
        auto& b=*static_cast<PrivateFlowB*>(context);
        b.polled=true;
        return b.discard.load();
    }
    ~PrivateFlowB() {
        discard.store(true);
        if(worker.valid()) {
            observe_flow(probe,FlowEvent::discard);
            worker.wait();
        }
    }

    void start(Runtime& r, std::size_t cap, const Full3DFlowState& prepared) {
        worker=std::async(std::launch::async,[this,&r,cap,&prepared] {
            try {
                observe_flow(probe,FlowEvent::setup);
                const auto& published=r.result.flow[1];
                if(discard.load() || handoff.load())return;
                simple=r.flow.simple[1]->fork_idle();
                observe_flow(probe,FlowEvent::forked);
                for(auto member:writable_flow_fields) {
                    const auto& source=(member==&Full3DFlowState::density || member==&Full3DFlowState::inlet_velocity)
                        ?prepared:published;
                    state.*member=source.*member;
                }
                state.viscosity=prepared.viscosity;
                state.effective_viscosity=prepared.effective_viscosity;
                state.temperature=prepared.temperature;
                state.pressure_reference=prepared.pressure_reference;
                state.bootstrap=published.bootstrap;
                state.bootstrap_trace=published.bootstrap_trace;
                if(discard.load() || handoff.load())return;
                auto c=r.flow.call_control(1,cap,state);
                c.cancel=cancelled;
                c.progress=nullptr;
                c.context=this;
                r.flow.seed(1,published,state,*simple,c);
                simple->start(material(published,state),ports(published),flow_view(state),c);
                started=true;
                while(!handoff.load() && !discard.load() && simple->phase()==SimplePhase::active) {
                    polled=false;
                    observe_flow(probe,FlowEvent::before_b,polls.size()+1);
                    simple->advance();
                    polls.push_back(polled);
                    observe_flow(probe,FlowEvent::after_b,polls.size());
                }
            } catch(...) {
                error=std::current_exception();
                observe_flow(probe,FlowEvent::failed,polls.size());
            }
        });
    }

    void join() {
        observe_flow(probe,FlowEvent::before_join);
        handoff.store(true);
        observe_flow(probe,FlowEvent::handoff);
        worker.get();
        observe_flow(probe,FlowEvent::joined);
    }
};

// The public B owner stays at B0 while the driver delivers earlier boundaries.
// At the last private step it adopts the live owner and runs the tail directly.
class CheckpointFlow {
public:
    CheckpointFlow(Runtime& runtime, bool initial, detail::CheckpointFlowProbe* observer)
        :r(runtime),cap(initial?r.control.initial_simple_iterations:r.control.warm_simple_iterations),probe(observer) {
        if(!initial) {
            try {
                observe_flow(probe,FlowEvent::draft);
                draft=std::make_unique<PostFlowDraft>(r);
            } catch(...) {
                // Only the serial A-to-B transition can publish this error.
                return;
            }
        }
        work=std::make_unique<PrivateFlowB>(probe);
        observe_flow(probe,FlowEvent::launch);
        work->start(r,cap,draft?draft->side:r.result.flow[1]);
    }

    bool prepare_public_b() {
        if(!work)return false;
        work->join();
        if(!draft)return false;
        draft->publish(r);
        draft.reset();
        return true;
    }

    void public_b_started() {
        if(!work)return;
        if(work->error && !work->started)std::rethrow_exception(work->error);
        if(!work->error && work->polls.empty())work.reset();
    }

    bool advance_b(const std::string& stage) {
        if(!work)return r.flow.advance(1,stage);
        if(work->error) {
            // A failed private call can contain half-written fields. Run its
            // clean prefix on B0, then deliver the error at the real step.
            if(position<work->polls.size()) {
                ++position;
                return r.flow.advance(1,stage);
            }
            if(work->polled && host_cancelled())return finish_cancel(stage);
            std::rethrow_exception(work->error);
        }
        if(work->polls[position] && host_cancelled()) {
            materialize();
            return finish_cancel(stage);
        }
        ++position;
        if(position<work->polls.size())return false;
        auto& b=r.result.flow[1];
        for(auto member:writable_flow_fields)b.*member=std::move(work->state.*member);
        r.flow.simple[1]=std::move(work->simple);
        bind(r.flow.call_control(1,cap,b));
        observe_flow(probe,FlowEvent::adopt,position);
        work.reset();
        if(r.flow.simple[1]->phase()==SimplePhase::active)return false;
        r.flow.finish(1,stage);
        return true;
    }

    void materialize() {
        if(!work || work->error || !position)return;
        auto c=r.flow.call_control(1,cap,r.result.flow[1]);
        auto silent=c;
        silent.cancel=nullptr;
        silent.progress=nullptr;
        silent.context=nullptr;
        bind(silent);
        observe_flow(probe,FlowEvent::replay_begin,position);
        for(std::size_t i=0;i<position;++i)r.flow.simple[1]->advance();
        bind(c);
        observe_flow(probe,FlowEvent::replay,position);
        work.reset();
    }
private:
    Runtime& r;
    std::size_t cap,position=0;
    detail::CheckpointFlowProbe* probe;
    // Destroy the worker before its draft, including on an A save or exception.
    std::unique_ptr<PostFlowDraft> draft;
    std::unique_ptr<PrivateFlowB> work;

    bool host_cancelled() const {
        return r.control.cancel && r.control.cancel(r.control.context);
    }
    void bind(const Simple3DControl& c) {
        auto& b=r.result.flow[1];
        r.flow.simple[1]->rebind_call(material(b),ports(b),flow_view(b),c);
    }
    bool finish_cancel(const std::string& stage) {
        auto c=r.flow.call_control(1,cap,r.result.flow[1]);
        c.cancel=[](void*) {return true;};
        bind(c);
        return r.flow.advance(1,stage);
    }
};

}  // namespace

std::array<SidePhysics,2> resolve_full_3d_physics(const Full3DInput& input,const Full3DControl& control) {
    if(!input.solve_b && input.a.fluid==Fluid::sco2)
        throw std::invalid_argument("single-A sCO2 execution is retired");
    const auto mode=thermal_mode(input,control);
    const auto relation=mode==Full3DThermalMode::true_h?EnergyRelation::eos_h_TP:EnergyRelation::integral_cp_T;
    std::array<SidePhysics,2> selected;
    for(std::size_t side=0;side<2;++side) {
        const auto fluid=side?input.b.fluid:input.a.fluid;
        if(side && !input.solve_b) {
            selected[side]={fluid,EnergyRelation::prescribed_temperature,
                ConductivitySource::prescribed,HeatTransferSampling::prescribed};
            continue;
        }
        const auto energy=relation==EnergyRelation::eos_h_TP && !uses_co2_eos(fluid)
            ?EnergyRelation::integral_cp_T:relation;
        selected[side]={fluid,energy,
            energy==EnergyRelation::eos_h_TP?ConductivitySource::local_eos:ConductivitySource::outer_transport,
            uses_co2_eos(fluid)?HeatTransferSampling::inlet_then_thermal_local_at_inlet_pressure:
                fluid==Fluid::air?HeatTransferSampling::thermal_local_at_current_flow_pressure:
                HeatTransferSampling::thermal_local_at_inlet_pressure};
    }
    return selected;
}

struct Full3DRun::Impl {
    Full3DInput input;
    Full3DControl control;
    Runtime runtime;
    std::unique_ptr<CheckpointFlow> checkpoint_flow;
    Full3DPhase phase=Full3DPhase::created;
    bool result_taken=false,boundary=true;
    Impl(const Full3DInput& i,const Full3DControl& c):input(i),control(c),runtime(input,control) {}
};

Full3DRun::Full3DRun(const Full3DInput& input,const Full3DControl& control) {
    validate(input,control);impl_=std::make_unique<Impl>(input,control);
}
Full3DRun::~Full3DRun()=default;
Full3DPhase Full3DRun::phase() const {return impl_->phase;}

namespace {
std::optional<std::size_t> active_flow(Full3DPhase phase) {
    if(phase==Full3DPhase::initial_flow_a || phase==Full3DPhase::post_flow_a)return 0;
    if(phase==Full3DPhase::initial_flow_b || phase==Full3DPhase::post_flow_b)return 1;
    return std::nullopt;
}
bool initial_flow(Full3DPhase phase) {
    return phase==Full3DPhase::initial_flow_a || phase==Full3DPhase::initial_flow_b;
}
bool saved_boundary(Full3DPhase phase) {
    return phase==Full3DPhase::outer_boundary || phase==Full3DPhase::ready_to_finish
        || phase==Full3DPhase::thermal_boundary || active_flow(phase).has_value();
}
} // namespace

Full3DPhase Full3DRun::advance() {
    do {advance_step(true);}while(impl_->phase>=Full3DPhase::initial_flow_a);
    return impl_->phase;
}

Full3DPhase Full3DRun::advance_step() {
    return advance_step(false);
}

void Full3DRun::publish_checkpoint() {
    auto flow=std::move(impl_->checkpoint_flow);
    if(flow && active_flow(impl_->phase)==1)flow->materialize();
}

Full3DPhase Full3DRun::advance_step(bool drain_flow, bool allow_checkpoint_pair, detail::CheckpointFlowProbe* probe) {
    auto& runtime=impl_->runtime;const auto& input=impl_->input;const auto& control=impl_->control;
    if(!impl_->boundary)throw std::logic_error("unfinished full 3D step cannot advance");
    if(impl_->phase==Full3DPhase::completed || impl_->phase==Full3DPhase::cancelled)return impl_->phase;
    if(impl_->phase==Full3DPhase::failed)throw std::logic_error("full 3D failed run cannot advance");
    impl_->boundary=false;
    try {
        const auto step=[&] {
            if(impl_->phase==Full3DPhase::created) {
                cancel(control);runtime.initialize();runtime.flow.start(0,control.initial_simple_iterations);
                impl_->phase=Full3DPhase::initial_flow_a;return;
            }
            if(impl_->phase==Full3DPhase::ready_to_finish) {
                runtime.result.post_after_last_thermal=!runtime.result.outer_ok;
                finish_result(input,control,runtime.result,runtime.properties,runtime.thermal,runtime.ranges);cancel(control);
                if(control.progress)control.progress(control.context,100.);
                impl_->phase=Full3DPhase::completed;return;
            }
            if(const auto side=active_flow(impl_->phase)) {
                const bool initial=initial_flow(impl_->phase);
                const auto outer=runtime.result.outer.size();
                const std::string stage=initial?"init":"outer"+std::to_string(outer-1);
                const bool eligible=*side==0 && input.solve_b && control.enthalpy.cpu_threads>1
                    && !control.simple.progress && !runtime.flow.sequential_large_flow();
                auto& saved=impl_->checkpoint_flow;
                if(allow_checkpoint_pair && eligible && !saved)
                    saved=std::make_unique<CheckpointFlow>(runtime,initial,probe);
                if(drain_flow && eligible) {
                    if(initial)runtime.flow.start(1,control.initial_simple_iterations,nullptr,true);
                    else {
                        runtime.thermal.refresh_properties(outer-1,true);
                        runtime.flow.refresh(1,outer-1,runtime.result.outer.back().inlet_pressure[1],runtime.thermal.temperature[1],true);
                    }
                    runtime.flow.advance_pair(stage);
                    if(!initial)runtime.thermal.finish_deferred_a_density();
                } else if(*side==1 && saved) {
                    if(!saved->advance_b(stage))return;
                    saved.reset();
                } else if(*side==0) {
                    observe_flow(probe,FlowEvent::before_a);
                    const bool finished=runtime.flow.advance(0,stage);
                    observe_flow(probe,FlowEvent::after_a);
                    if(!finished)return;
                    const bool prepared=saved && saved->prepare_public_b();
                    if(initial) {
                        if(input.solve_b) {
                            runtime.flow.start(1,control.initial_simple_iterations);
                            if(saved)saved->public_b_started();
                            impl_->phase=Full3DPhase::initial_flow_b;return;
                        }
                    } else {
                        if(!prepared)runtime.thermal.refresh_properties(outer-1);
                        if(input.solve_b) {
                            if(prepared)runtime.flow.start(1,control.warm_simple_iterations);
                            else runtime.flow.refresh(1,outer-1,runtime.result.outer.back().inlet_pressure[1],runtime.thermal.temperature[1]);
                            if(saved)saved->public_b_started();
                            impl_->phase=Full3DPhase::post_flow_b;return;
                        }
                    }
                } else if(!runtime.flow.advance(1,stage)) return;
                if(initial)runtime.ranges.bulk(runtime.properties.inlet);
                impl_->phase=!initial && outer==control.max_outer?Full3DPhase::ready_to_finish:Full3DPhase::outer_boundary;
                return;
            }
            const auto outer=runtime.result.outer.size();
            if(impl_->phase==Full3DPhase::outer_boundary) {
                cancel(control);
                if(control.outer_iteration)control.outer_iteration(control.context,outer+1,control.max_outer);
                if(control.progress)control.progress(control.context,10.+80.*static_cast<double>(outer)/control.max_outer);
                runtime.thermal.begin(outer);impl_->phase=Full3DPhase::thermal_boundary;return;
            }
            if(!runtime.thermal.advance())return;
            auto record=std::move(runtime.thermal.pending->record);
            runtime.result.thermal=std::move(runtime.thermal.pending->evidence);runtime.thermal.pending.reset();
            cancel(control);
            bool temperature_ok=outer>0;
            for(std::size_t field=0;field<3;++field) {
                double delta=outer?0.:std::numeric_limits<double>::infinity();
                if(outer) for(std::size_t p=0;p<runtime.thermal.temperature[field].size();++p)
                    delta=std::max(delta,std::abs(runtime.thermal.temperature[field][p]-runtime.previous[field][p]));
                record.temperature_change[field]=delta;
                temperature_ok=temperature_ok && delta<control.outer_temperature_tolerance;
                runtime.previous[field]=runtime.thermal.temperature[field];
            }
            record.inlet_pressure={inlet_state(input.a,runtime.result.flow[0]),
                input.solve_b?inlet_state(input.b,runtime.result.flow[1]):std::nullopt};
            const bool pressure_ok=std::all_of(record.inlet_pressure.begin(),record.inlet_pressure.end(),
                [](const auto& p){return !p || p->passed;});
            record.coupling_converged=temperature_ok && pressure_ok && runtime.thermal.last_thermal_was_strict;
            runtime.result.outer.push_back(record);
            if(record.coupling_converged && record.thermal_converged) {
                runtime.result.outer_ok=true;runtime.result.stop=Full3DStop::converged;
                impl_->phase=Full3DPhase::ready_to_finish;return;
            }
            const std::array<Values,2> absolute{runtime.result.flow[0].pressure_real,runtime.result.flow[1].pressure_real};
            runtime.properties.check_water(runtime.thermal.temperature,absolute);
            runtime.flow.refresh(0,outer,record.inlet_pressure[0],runtime.thermal.temperature[0]);
            impl_->phase=Full3DPhase::post_flow_a;
        };
        step();impl_->boundary=true;
    } catch(const Cancelled&) {
        impl_->checkpoint_flow.reset();
        runtime.result.stop=Full3DStop::cancelled;runtime.result.converged=false;
        for(auto& flow:runtime.result.flow)
            if(flow.bootstrap_trace.available && flow.bootstrap_trace.decision=="not-started")flow.bootstrap_trace.decision="cancelled";
        impl_->phase=Full3DPhase::cancelled;impl_->boundary=true;
    } catch(...) {impl_->checkpoint_flow.reset();impl_->phase=Full3DPhase::failed;throw;}
    return impl_->phase;
}

namespace {
void validate_continuation(const Full3DInput& input,const Full3DControl& control,const Full3DRunState& state) {
    const auto outer=state.result.outer.size();const auto& g=input.geometry.grid;
    const auto n=g.nx*g.ny*g.nz;
    const auto flow_side=active_flow(state.phase);
    const bool initial=initial_flow(state.phase),thermal_active=state.phase==Full3DPhase::thermal_boundary;
    const bool post=flow_side.has_value() && !initial;
    if(!saved_boundary(state.phase) || outer>control.max_outer
       || ((state.phase==Full3DPhase::outer_boundary || thermal_active) && outer==control.max_outer)
       || (initial && outer) || (post && !outer) || (flow_side==1 && !input.solve_b)
       || (state.phase==Full3DPhase::ready_to_finish && !state.result.outer_ok && outer!=control.max_outer)
       || (state.result.outer_ok && state.phase!=Full3DPhase::ready_to_finish)
       || state.flow_convergence.has_value()!=flow_side.has_value()
       || state.flow_iteration.has_value()!=flow_side.has_value() || state.thermal.has_value()!=thermal_active)
        throw std::invalid_argument("invalid full 3D continuation position");
    const bool completed=outer && state.result.outer.back().coupling_converged
        && state.result.outer.back().thermal_converged;
    if(state.result.outer_ok!=completed
       || state.result.stop!=(completed?Full3DStop::converged:Full3DStop::iteration_limit))
        throw std::invalid_argument("full 3D continuation exit differs from its history");
    const bool expect_coupled=uses_coupled_model_h_route(input,control);
    const auto& gmres_limits=g.nz==1?model_h_common::coupled_gmres_limits_2d:model_h_common::coupled_gmres_limits_3d;
    const auto route_mode=thermal_mode(input,control);
    const auto coupled_total=model_h_3d_budget(control);
    const double coupled_tol=control.model_h_iterations.temperature_tolerance
        ?control.model_h_iterations.temperature_tolerance:.01;
    const double coupled_q_tol=control.model_h_iterations.q_relative_tolerance
        ?control.model_h_iterations.q_relative_tolerance:(g.nz==1?2e-8:1e-4);
    const auto equal_step=[](const ModelHLinearStepRecord& a,const ModelHLinearStepRecord& b) {
        return a.newton_step==b.newton_step && a.krylov_steps==b.krylov_steps
            && a.rebuilt==b.rebuilt && a.rebuild_reason==b.rebuild_reason
            && a.row_scale_min==b.row_scale_min && a.row_scale_max==b.row_scale_max
            && a.true_residual==b.true_residual && a.alpha==b.alpha
            && a.factor_nnz==b.factor_nnz;
    };
    const auto same_model_h_history=[&](const ModelHResult3D& mh,const Full3DOuterRecord& rec,
            const ModelHCoupledCallRecord& last_call) {
        const auto expected_stop=rec.thermal_converged
            ? TemperatureStop::converged : TemperatureStop::budget_exhausted;
        return mh.iterations==rec.thermal_iterations
            && mh.stop==expected_stop
            && mh.residual==rec.thermal_residual
            && (!mh.audit_available || mh.audit.boundary_complete==last_call.boundary_complete)
            && mh.total_krylov_steps==last_call.total_krylov_steps
            && mh.max_step_krylov_steps==last_call.max_step_krylov_steps
            && mh.factorizations==last_call.factorizations
            && mh.max_step_true_residual==last_call.max_step_true_residual
            && mh.linear_steps.size()==last_call.linear_steps.size()
            && std::equal(mh.linear_steps.begin(),mh.linear_steps.end(),last_call.linear_steps.begin(),equal_step);
    };
    const auto validate_coupled_call=[&](const ModelHCoupledCallRecord& call,
            std::size_t call_iters,std::size_t call_budget,double step_limit,bool allow_empty_handback) {
        if((call_budget>0 && call_iters==0) || call_iters>call_budget)
            throw std::invalid_argument("invalid full 3D continuation coupled call iterations");
        if(call.linear_steps.empty()) {
            if(!(call_budget==0 && call_iters==0)
               && !(allow_empty_handback && call_iters==1 && !call.boundary_complete))
                throw std::invalid_argument("invalid full 3D continuation empty coupled step history");
        } else {
            if(call.linear_steps.size()!=call_iters || !call.boundary_complete)
                throw std::invalid_argument("invalid full 3D continuation coupled call steps");
        }
        (void)model_h_common::validate_coupled_linear_steps(
            call.linear_steps,call.total_krylov_steps,call.max_step_krylov_steps,
            call.factorizations,call.max_step_true_residual,step_limit,gmres_limits);
    };
    for(std::size_t i=0;i<outer;++i) {
        const auto& rec=state.result.outer[i];
        if(rec.outer_index!=i
           || rec.rejected_startup_iterations.size()!=rec.rejected_startup_reasons.size()
           || rec.model_h_coupled_calls.size()!=(expect_coupled?rec.model_h_iterations.size():std::size_t{0}))
            throw std::invalid_argument("invalid full 3D continuation history");
        if(expect_coupled) {
            const bool allow_startup=route_mode==Full3DThermalMode::model_h
                && (input.a.fluid==Fluid::water || input.b.fluid==Fluid::water) && i==0;
            if(rec.model_h_iterations.size()!=rec.rejected_startup_iterations.size()+1
               || (route_mode==Full3DThermalMode::model_h)!=rec.model_h.has_value())
                throw std::invalid_argument("invalid full 3D continuation coupled history count");
            if(!allow_startup && (!rec.rejected_startup_iterations.empty() || rec.startup_total_iterations!=0))
                throw std::invalid_argument("invalid full 3D continuation startup total");
            auto rem=coupled_total,bgt=coupled_total;
            std::size_t sum_rejected=0;
            double alpha=1.;
            for(std::size_t attempt=0;attempt<rec.model_h_iterations.size();++attempt) {
                const auto& settings=rec.model_h_iterations[attempt];
                if(settings.max_iterations!=bgt || settings.temperature_tolerance!=coupled_tol
                   || settings.q_relative_tolerance!=coupled_q_tol || settings.total_iteration_budget!=coupled_total)
                    throw std::invalid_argument("invalid full 3D continuation coupled history settings");
                const bool is_rejected=attempt<rec.rejected_startup_iterations.size();
                const auto call_iters=is_rejected?rec.rejected_startup_iterations[attempt]:rec.thermal_iterations;
                if(is_rejected) {
                    const double next_alpha=0.5*alpha;
                    if(!allow_startup || !call_iters || call_iters>bgt || call_iters>=rem
                       || next_alpha<water_startup_alpha_min*0.999999)
                        throw std::invalid_argument("invalid full 3D continuation coupled startup history");
                }
                const auto& call=rec.model_h_coupled_calls[attempt];
                const bool no_temp_update=i==0
                    ? (std::isinf(rec.temperature_change[0]) && rec.temperature_change[0]>0.
                       && std::isinf(rec.temperature_change[1]) && rec.temperature_change[1]>0.
                       && std::isinf(rec.temperature_change[2]) && rec.temperature_change[2]>0.)
                    : (rec.temperature_change[0]==0. && rec.temperature_change[1]==0. && rec.temperature_change[2]==0.);
                const bool legal_incomp=(!is_rejected) && !rec.thermal_converged && rec.thermal_residual==0.
                    && !call.boundary_complete && no_temp_update
                    && (!rec.model_h.has_value()
                        || (rec.model_h->stop==TemperatureStop::budget_exhausted
                            && rec.model_h->audit_available && !rec.model_h->audit.boundary_complete))
                    && (i+1!=outer
                        || (state.result.thermal.physical_audit.has_value()
                            && !state.result.thermal.physical_audit->boundary_complete));
                validate_coupled_call(call,call_iters,bgt,alpha,legal_incomp);
                if(is_rejected) {
                    sum_rejected+=call_iters;
                    rem-=call_iters;
                    bgt=1;
                    alpha*=0.5;
                } else if(allow_startup) {
                    if(call_iters>rem || rec.startup_total_iterations!=sum_rejected+call_iters)
                        throw std::invalid_argument("invalid full 3D continuation startup total");
                }
            }
            const auto& last_call=rec.model_h_coupled_calls.back();
            if(i+1==outer && (!state.result.thermal.physical_audit.has_value()
               || state.result.thermal.physical_audit->boundary_complete!=last_call.boundary_complete))
                throw std::invalid_argument("invalid full 3D continuation physical ledger boundary state");
            if(rec.model_h.has_value()) {
                if(!same_model_h_history(*rec.model_h,rec,last_call))
                    throw std::invalid_argument("invalid full 3D continuation model_h history mismatch");
                if(i+1==outer && (!state.result.thermal.model_h.has_value()
                   || state.result.thermal.model_h->stop!=rec.model_h->stop
                   || !same_model_h_history(*state.result.thermal.model_h,rec,last_call)
                   || state.result.thermal.model_h->audit_available!=rec.model_h->audit_available
                   || (rec.model_h->audit_available
                       && state.result.thermal.model_h->audit.boundary_complete!=rec.model_h->audit.boundary_complete)))
                    throw std::invalid_argument("invalid full 3D continuation thermal model_h mismatch");
            }
        }
    }
    auto check=[&](const Values& values,std::size_t size,bool positive=false) {
        if(values.size()!=size || !finite(values) || (positive && !std::all_of(values.begin(),values.end(),[](double v){return v>0.;})))
            throw std::invalid_argument("invalid full 3D continuation field");
    };
    for(std::size_t field=0;field<3;++field) {
        check(state.temperature[field],n,true);check(state.previous[field],outer?n:0,true);
    }
    for(std::size_t side=0;side<2;++side) {
        check(state.conductivity[side],n,true);check(state.rho_cp[side],n,true);check(state.hv[side],n);
        const auto& inlet=state.inlet[side];
        for(double value:{inlet.rho,inlet.mu,inlet.k,inlet.cp,inlet.pr,state.hv_ratio[side]})
            if(!(value>0.) || !std::isfinite(value))throw std::invalid_argument("invalid full 3D continuation property");
        for(double value:{state.drag_k[side],state.drag_cf[side],state.mass_flux[side],state.dispersion[side]})
            if(value<0. || !std::isfinite(value))throw std::invalid_argument("invalid full 3D continuation coefficient");
        const bool active=side==0||input.solve_b;
        if(state.simple[side].has_value()!=active)
            throw std::invalid_argument("invalid full 3D continuation owner");
        if(!active)continue;
        const auto& flow=state.result.flow[side];const auto& a=side?input.b:input.a;
        const std::array<ArrayView<const double>,3> widths{g.dx,g.dy,g.dz};
        for(std::size_t d=0;d<3;++d) {
            const auto expected=widths[a.solver_axes[d]];
            check(flow.widths[d],expected.size,true);
            for(std::size_t j=0;j<expected.size;++j)
                if(flow.widths[d][j]!=expected[d==1 && a.direction%2?expected.size-1-j:j])
                    throw std::invalid_argument("full 3D continuation grid differs from input");
        }
        const auto sg=grid(flow);
        const auto& geo=input.geometry;
        auto expected_k=to_solver(g,a,geo.permeability),expected_cf=to_solver(g,a,geo.forchheimer);
        for(auto& value:expected_k)value*=a.permeability_scale;
        if(a.forchheimer_scale_field.size) {
            const auto scale_f=to_solver(g,a,a.forchheimer_scale_field);
            for(std::size_t p=0;p<n;++p) expected_cf[p]*=scale_f[p];
        } else {
            for(auto& value:expected_cf)value*=a.forchheimer_scale;
        }
        if(flow.epsilon!=to_solver(g,a,geo.epsilon) || flow.permeability!=expected_k || flow.forchheimer!=expected_cf
           || flow.inlet_opening!=Values(a.inlet_opening.data,a.inlet_opening.data+a.inlet_opening.size)
           || flow.outlet_opening!=Values(a.outlet_opening.data,a.outlet_opening.data+a.outlet_opening.size))
            throw std::invalid_argument("full 3D continuation geometry differs from input");
        if(!(flow.pressure_reference>0.) || !std::isfinite(flow.pressure_reference))
            throw std::invalid_argument("invalid full 3D continuation pressure reference");
        for(const auto* v:{&flow.epsilon,&flow.permeability,&flow.temperature,&flow.viscosity,&flow.effective_viscosity,&flow.density})check(*v,n,true);
        for(const auto* v:{&flow.forchheimer,&flow.pressure,&flow.pressure_correction})check(*v,n);
        const bool have_real=!initial || (state.phase==Full3DPhase::initial_flow_b && side==0);
        check(flow.pressure_real,have_real?n:0);check(flow.density_real,have_real?n:0);
        const std::array<std::size_t,3> faces{(sg.nx+1)*sg.ny*sg.nz,sg.nx*(sg.ny+1)*sg.nz,sg.nx*sg.ny*(sg.nz+1)};
        for(std::size_t d=0;d<3;++d) {
            const Values* velocity[]{&flow.u,&flow.v,&flow.w};const Values* diagonal[]{&flow.d_u,&flow.d_v,&flow.d_w};
            check(*velocity[d],faces[d]);check(*diagonal[d],faces[d]);
            check(flow.velocity_real[d],have_real?n:0);
            const std::array<std::size_t,3> physical_faces{(g.nx+1)*g.ny*g.nz,g.nx*(g.ny+1)*g.nz,g.nx*g.ny*(g.nz+1)};
            check(flow.face_velocity_real[d],have_real?physical_faces[d]:0);
        }
        for(const auto* v:{&flow.inlet_velocity,&flow.inlet_opening,&flow.outlet_opening,&flow.fixed_inlet_massflux})check(*v,sg.nx*sg.nz);
        check(flow.outlet_u_fraction,(sg.nx+1)*sg.nz);check(flow.outlet_w_fraction,sg.nx*(sg.nz+1));
    }
    if(state.thermal) {
        const auto& run=*state.thermal;const auto& e=run.evidence;const auto& record=run.record;
        const auto mode=thermal_mode(input,control);const bool eos=mode==Full3DThermalMode::true_h;
        const bool model=mode==Full3DThermalMode::model_h;
        const auto owners=run.model_h_2d.has_value()+run.model_h_3d.has_value()
            +run.enthalpy.has_value();
        if(owners!=1 || e.outer_index!=outer || record.outer_index!=outer || e.mode!=mode
           || (run.enthalpy.has_value()!=eos)
           || (run.model_h_2d && (eos || g.nz!=1))
           || (run.model_h_3d && (eos || g.nz<=1))
           || record.rejected_startup_iterations.size()!=record.rejected_startup_reasons.size())
            throw std::invalid_argument("invalid full 3D continuation thermal owner");
        const bool integral=run.model_h_2d.has_value() || run.model_h_3d.has_value();
        const auto total=integral ? model_h_3d_budget(control)
            : (control.model_h_iterations.max_iterations
                ?control.model_h_iterations.max_iterations:control.thermal_iterations);
        const bool startup=model && (input.a.fluid==Fluid::water || input.b.fluid==Fluid::water) && outer==0;
        auto remaining=total,budget=eos?std::size_t{0}:total;
        double expected_alpha=1.;
        if(record.model_h_iterations.size()!=(integral?record.rejected_startup_iterations.size()+1:0))
            throw std::invalid_argument("invalid full 3D continuation thermal call history");
        for(std::size_t attempt=0;attempt<record.model_h_iterations.size();++attempt) {
            const auto& settings=record.model_h_iterations[attempt];
            const double tolerance=control.model_h_iterations.temperature_tolerance
                ?control.model_h_iterations.temperature_tolerance:.01;
            const double q_tolerance=control.model_h_iterations.q_relative_tolerance
                ?control.model_h_iterations.q_relative_tolerance:g.nz==1?2e-8:1e-4;
            if(settings.max_iterations!=budget || settings.temperature_tolerance!=tolerance
               || settings.q_relative_tolerance!=q_tolerance || settings.total_iteration_budget!=total)
                throw std::invalid_argument("full 3D continuation thermal settings differ from input");
            if(attempt==record.rejected_startup_iterations.size())break;
            const auto charged=record.rejected_startup_iterations[attempt];
            const double next_alpha=0.5*expected_alpha;
            if(!startup || !run.model_h_3d.has_value() || !charged || charged>budget || charged>=remaining
               || next_alpha<water_startup_alpha_min*0.999999
               || attempt>=record.model_h_coupled_calls.size())
                throw std::invalid_argument("invalid full 3D continuation startup history");
            validate_coupled_call(record.model_h_coupled_calls[attempt],charged,budget,expected_alpha,false);
            remaining-=charged;
            budget=1;
            expected_alpha=next_alpha;
        }
        if(!integral && !record.rejected_startup_iterations.empty())
            throw std::invalid_argument("invalid full 3D continuation startup history");
        if(record.startup_total_iterations!=0
           || run.remaining!=remaining || run.budget!=budget
           || run.startup_attempt!=record.rejected_startup_iterations.size()
           || run.startup_alpha_max!=expected_alpha
           || record.model_h_coupled_calls.size()!=(integral?record.rejected_startup_iterations.size():std::size_t{0}))
            throw std::invalid_argument("invalid full 3D continuation thermal budget");
        for(std::size_t field=0;field<3;++field) {
            check(run.initial[field],n,true);check(e.temperature[field],0);
            if(outer && run.initial[field]!=state.previous[field])
                throw std::invalid_argument("full 3D continuation thermal start differs from the previous state");
            if(!outer) {
                const double expected=field==0?input.a.inlet_temperature:field==1?input.b.inlet_temperature
                    :control.initial_solid_temperature.value_or(.5*(input.a.inlet_temperature+input.b.inlet_temperature));
                if(!std::all_of(run.initial[field].begin(),run.initial[field].end(),[&](double value){return value==expected;}))
                    throw std::invalid_argument("full 3D continuation initial temperature differs from input");
            }
        }
        const std::array<std::size_t,3> faces{(g.nx+1)*g.ny*g.nz,g.nx*(g.ny+1)*g.nz,g.nx*g.ny*(g.nz+1)};
        for(std::size_t side=0;side<2;++side) {
            if(e.pressure[side]!=state.result.flow[side].pressure_real || e.hv[side]!=state.hv[side]
               || e.conductivity[side]!=state.conductivity[side] || e.rho_cp[side]!=state.rho_cp[side])
                throw std::invalid_argument("full 3D continuation thermal input differs from the current state");
            for(std::size_t d=0;d<3;++d) {
                check(e.face_velocity[side][d],faces[d]);
                check(e.mass[side][d],faces[d]);
            }
            check(e.enthalpy[side],run.enthalpy?n:0);
            const auto direction=side?input.b.direction:input.a.direction;
            const auto patch=direction<2?g.ny*g.nz:direction<4?g.nx*g.nz:g.nx*g.ny;
            check(e.inlet_capacity[side],side==0 || input.solve_b?patch:0);
        }
        const auto empty=[&](const auto& fields) {for(const auto& field:fields)check(field,0);};
        if(run.model_h_2d)empty(run.model_h_2d->iteration.temperature);
        if(run.model_h_3d)empty(run.model_h_3d->iteration.temperature);
        if(run.enthalpy)empty(run.enthalpy->fields);
    }

    if(outer) {
        const auto& thermal=state.result.thermal;
        if(thermal.outer_index!=outer-1)throw std::invalid_argument("full 3D thermal evidence has a different continuation position");
        if((thermal.mode==Full3DThermalMode::true_h)!=thermal.true_h.has_value()
           || (thermal.mode==Full3DThermalMode::model_h)!=thermal.model_h.has_value())
            throw std::invalid_argument("full 3D continuation thermal mode differs from its evidence");
        for(const auto& temperature:thermal.temperature)check(temperature,n,true);
        const std::array<std::size_t,3> faces{(g.nx+1)*g.ny*g.nz,g.nx*(g.ny+1)*g.nz,g.nx*g.ny*(g.nz+1)};
        const bool actual_mass=thermal.mode!=Full3DThermalMode::temperature || thermal.temperature_algorithm.has_value();
        for(std::size_t side=0;side<2;++side) {
            check(thermal.hv[side],n);check(thermal.conductivity[side],n,true);check(thermal.rho_cp[side],n,true);
            const bool active=side==0||input.solve_b;check(thermal.pressure[side],active?n:0,true);
            for(std::size_t d=0;d<3;++d) {
                check(thermal.face_velocity[side][d],faces[d]);
                check(thermal.mass[side][d],actual_mass?faces[d]:0);
            }
            check(thermal.enthalpy[side],thermal.true_h?n:0);
            if(!thermal.actual_conductivity[side].empty())check(thermal.actual_conductivity[side],n,true);
        }
    }
}
} // namespace

Full3DRunState Full3DRun::snapshot() const {
    if(!impl_->boundary || !saved_boundary(impl_->phase))
        throw std::logic_error("full 3D snapshot requires a completed iteration boundary");
    const auto& r=impl_->runtime;Full3DRunState state;
    state.phase=impl_->phase;state.result=r.result;state.inlet=r.properties.inlet;
    state.previous=r.previous;
    r.flow.snapshot(state);r.thermal.snapshot(state);
    validate_continuation(impl_->input,impl_->control,state);
    return state;
}

Full3DRun::Full3DRun(const Full3DInput& input,const Full3DControl& control,const Full3DRunState& state)
    :Full3DRun(input,control) {
    validate_continuation(input,control,state);
    auto& r=impl_->runtime;r.result=state.result;r.properties.inlet=state.inlet;
    r.previous=state.previous;impl_->phase=state.phase;
    r.thermal.restore_fields(state);r.flow.restore(state);r.thermal.restore_active(state.thermal);
}

Full3DResult Full3DRun::take_result() {
    if(!impl_->boundary || (impl_->phase!=Full3DPhase::completed && impl_->phase!=Full3DPhase::cancelled) || impl_->result_taken)
        throw std::logic_error("full 3D result is not available");
    impl_->result_taken=true;return std::move(impl_->runtime.result);
}

Full3DResult solve_full_3d(const Full3DInput& input,const Full3DControl& control) {
    Full3DRun run(input,control);
    while(run.phase()!=Full3DPhase::completed && run.phase()!=Full3DPhase::cancelled)run.advance();
    return run.take_result();
}

}  // namespace tpmshx
