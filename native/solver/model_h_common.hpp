#pragma once
// Shared by the actual 2D and 3D model-h thermal drivers.
#include "tpmshx/model_h_iteration.hpp"
#include "tpmshx/temperature_driver.hpp"
#include "tpmshx/model_coefficients.hpp"
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace tpmshx::model_h_common {
inline void validate_iteration_overrides(const ModelHIterationOverrides& options) {
    for(double value:{options.temperature_tolerance,options.q_relative_tolerance})
        if(!std::isfinite(value) || value<0.)throw std::invalid_argument("invalid model-h iteration override");
}
inline ModelHIterationSettings apply_iteration_tolerances(
        ModelHControl2D& control,const ModelHIterationOverrides& options,std::size_t total_budget=0) {
    if(options.temperature_tolerance)control.temperature_tolerance=options.temperature_tolerance;
    if(options.q_relative_tolerance)control.q_relative_tolerance=options.q_relative_tolerance;
    return {control.max_iterations,control.temperature_tolerance,control.q_relative_tolerance,
            total_budget?total_budget:control.max_iterations};
}
inline ModelHIterationSettings apply_iteration_tolerances(
        ModelHControl3D& control,const ModelHIterationOverrides& options,std::size_t total_budget=0) {
    if(options.temperature_tolerance)control.temperature_tolerance=options.temperature_tolerance;
    if(options.q_relative_tolerance)control.q_relative_tolerance=options.q_relative_tolerance;
    return {control.max_iterations,control.temperature_tolerance,control.q_relative_tolerance,
            total_budget?total_budget:control.max_iterations};
}
template <typename T> ArrayView<const double> view(const T& x) { return {x.data(), x.size()}; }
inline ArrayView<const double> view(ArrayView<double> x) { return {x.data, x.size}; }

inline std::size_t product(std::size_t a, std::size_t b) {
    if (!a || !b || a > std::numeric_limits<std::size_t>::max()/b)
        throw std::invalid_argument("invalid model-h grid extent");
    return a*b;
}
template <typename T> void check(ArrayView<T> x, std::size_t n, bool finite = true) {
    if (!x.data || x.size != n) throw std::invalid_argument("model-h array extent mismatch");
    if (finite)
        for (std::size_t p=0; p<n; ++p)
            if (!std::isfinite(x[p])) throw std::invalid_argument("nonfinite model-h input");
}
inline void coefficient(ArrayView<const double> x, std::size_t n, bool positive = false) {
    check(x,n);
    for (std::size_t p=0; p<n; ++p)
        if (positive ? x[p]<=0 : x[p]<0) throw std::invalid_argument("invalid model-h coefficient");
}
inline void disjoint(ArrayView<const double> a, ArrayView<const double> b) {
    if (!a.size || !b.size) return;
    const auto ap=reinterpret_cast<std::uintptr_t>(a.data), bp=reinterpret_cast<std::uintptr_t>(b.data);
    const auto maximum=std::numeric_limits<std::uintptr_t>::max();
    if (a.size>(maximum-ap)/sizeof(double) || b.size>(maximum-bp)/sizeof(double)
        || (ap<bp+b.size*sizeof(double) && bp<ap+a.size*sizeof(double)))
        throw std::invalid_argument("model-h input/output arrays overlap");
}
inline double optional(ArrayView<const double> x, std::size_t p, double fallback) {
    return x.size ? x[p] : fallback;
}
inline double increment(double tm, double t, double tp, double dm, double dp, double offset) {
    const double a=(t-tm)/dm, b=(tp-t)/dp;
    if (a*b<=0) return 0;
    return (a<0 ? -std::min(std::abs(a),std::abs(b)) : std::min(std::abs(a),std::abs(b)))*offset;
}
// Endpoint geometry matches the existing high-order enthalpy transport:
// a defined incoming state lies at the boundary face, half a cell away;
// an outgoing end uses its available interior slope. This reconstructs T,
// leaving the model-h caller responsible for evaluating the existing h(T).
inline double boundary_increment(double t, double neighbor, double distance,
        double inlet, double half_width, bool known_inflow, bool low_end,
        double offset) {
    if (known_inflow)
        return low_end ? increment(inlet,t,neighbor,half_width,distance,offset)
                       : increment(neighbor,t,inlet,distance,half_width,offset);
    return (low_end ? neighbor-t : t-neighbor)/distance*offset;
}
inline Eigen::VectorXd pack(TemperatureStateView t, bool solve_b=true) {
    const std::size_t count=solve_b ? 3 : 2;
    Eigen::VectorXd values(static_cast<Eigen::Index>(count*t.a.size));
    const ArrayView<double> fields[]{t.a,solve_b ? t.b : t.solid,t.solid};
    for (std::size_t side=0; side<count; ++side)
        std::copy(fields[side].data,fields[side].data+fields[side].size,values.data()+side*t.a.size);
    return values;
}
inline void restore(TemperatureStateView t, const Eigen::VectorXd& values, bool solve_b=true) {
    const ArrayView<double> fields[]{t.a,solve_b ? t.b : t.solid,t.solid};
    for (std::size_t side=0; side<(solve_b ? 3U : 2U); ++side)
        std::copy(values.data()+side*t.a.size,values.data()+(side+1)*t.a.size,fields[side].data);
}

inline double energy_scale(const GridView& g, ArrayView<const double> hv_a,
                           ArrayView<const double> hv_b, TemperatureStateView t) {
    double qa=0.,qb=0.;
    for(std::size_t i=0;i<g.nx;++i) for(std::size_t j=0;j<g.ny;++j)
        for(std::size_t k=0;k<g.nz;++k) {
            const auto p=(i*g.ny+j)*g.nz+k;
            const double volume=g.dx[i]*g.dy[j]*g.dz[k];
            qa+=hv_a[p]*(t.a[p]-t.solid[p])*volume;
            qb+=hv_b[p]*(t.solid[p]-t.b[p])*volume;
        }
    return std::max({std::abs(qa),std::abs(qb),1.});
}

struct CoupledGmresLimits {
    std::size_t max_krylov;
    std::size_t mid_rebuild_krylov;
    std::size_t slow_invalidate_krylov;
    double residual_limit;
};

constexpr double coupled_gmres_true_residual_limit = 1e-8;
constexpr double coupled_gmres_inexact_residual_limit = 5e-3;
constexpr CoupledGmresLimits coupled_gmres_limits_3d{500, 48, 60, coupled_gmres_inexact_residual_limit};
constexpr CoupledGmresLimits coupled_gmres_limits_2d{1200, 120, 260, coupled_gmres_true_residual_limit};
constexpr std::size_t coupled_gmres_max_krylov = coupled_gmres_limits_3d.max_krylov;
constexpr std::size_t coupled_gmres_mid_rebuild_krylov = coupled_gmres_limits_3d.mid_rebuild_krylov;
constexpr std::size_t coupled_gmres_slow_invalidate_krylov = coupled_gmres_limits_3d.slow_invalidate_krylov;
constexpr double coupled_line_search_min_alpha = 1. / 65536.;

// Replace the generic 2D solver level tag with the caller's full-2D stage and outer index.
inline std::string rewrite_coupled_model_h_level(
        std::string msg, std::string_view level, std::size_t outer_index) {
    if(level.empty()) return msg;
    const std::string_view tag="level=model_h_2d";
    const auto pos=msg.find(tag);
    if(pos==std::string::npos) return msg;
    msg.replace(pos,tag.size(),
        "level="+std::string(level)+", outer_index="+std::to_string(outer_index));
    return msg;
}

inline bool is_allowed_line_search_alpha(double alpha,double step_limit) {
    if(!std::isfinite(alpha) || !std::isfinite(step_limit) || step_limit<=0.)return false;
    if(alpha==step_limit)return true;
    double trial=step_limit;
    while(trial>=coupled_line_search_min_alpha*0.999999) {
        if(alpha==trial)return true;
        trial*=0.5;
    }
    return false;
}

inline ModelHIlutState validate_coupled_linear_steps(
        const std::vector<ModelHLinearStepRecord>& steps,
        std::size_t total_krylov_steps,std::size_t max_step_krylov_steps,
        std::size_t factorizations,double max_step_true_residual,double step_limit,
        const CoupledGmresLimits& limits=coupled_gmres_limits_3d) {
    if(!std::isfinite(max_step_true_residual) || max_step_true_residual<0.
        || max_step_true_residual>limits.residual_limit
        || max_step_krylov_steps>total_krylov_steps
        || max_step_krylov_steps>limits.max_krylov)
        throw std::invalid_argument("inconsistent saved model-h linear telemetry");
    std::size_t sum_krylov=0,max_krylov=0,rebuilt_steps=0,prev_factor_nnz=0;
    double max_true_res=0.;
    ModelHIlutState factor_state=ModelHIlutState::unfactorized;
    for(std::size_t k=0;k<steps.size();++k) {
        const auto& st=steps[k];
        if(st.newton_step!=k+1 || st.rebuild_reason>4
            || st.rebuilt!=(st.rebuild_reason!=0)
            || st.krylov_steps>limits.max_krylov
            || !std::isfinite(st.row_scale_min) || st.row_scale_min<=0.
            || !std::isfinite(st.row_scale_max) || st.row_scale_max<st.row_scale_min
            || !std::isfinite(st.true_residual) || st.true_residual<0.
            || st.true_residual>limits.residual_limit
            || !is_allowed_line_search_alpha(st.alpha,step_limit)
            || st.krylov_steps>std::numeric_limits<std::size_t>::max()-sum_krylov)
            throw std::invalid_argument("invalid saved model-h linear step record");
        if(st.krylov_steps==0) {
            if(st.true_residual!=0. || st.rebuilt || st.rebuild_reason!=0
                || st.factor_nnz!=prev_factor_nnz)
                throw std::invalid_argument("invalid saved model-h zero-krylov step record");
        } else {
            if(st.factor_nnz==0)
                throw std::invalid_argument("invalid saved model-h linear step factor nnz");
            if(factor_state==ModelHIlutState::unfactorized) {
                if(!st.rebuilt || st.rebuild_reason!=1)
                    throw std::invalid_argument("invalid saved model-h initial factor transition");
            } else if(factor_state==ModelHIlutState::needs_rebuild) {
                if(!st.rebuilt || st.rebuild_reason!=2)
                    throw std::invalid_argument("invalid saved model-h slow-step rebuild transition");
            } else {
                if(!st.rebuilt) {
                    if(st.rebuild_reason!=0 || st.krylov_steps>limits.mid_rebuild_krylov
                        || st.factor_nnz!=prev_factor_nnz)
                        throw std::invalid_argument("invalid saved model-h reused factor step");
                } else if(!((st.rebuild_reason==3 && st.krylov_steps>=limits.mid_rebuild_krylov)
                    || st.rebuild_reason==4)) {
                    throw std::invalid_argument("invalid saved model-h rebuild reason");
                }
            }
            if(st.krylov_steps>limits.slow_invalidate_krylov) {
                factor_state=ModelHIlutState::needs_rebuild;
                prev_factor_nnz=0;
            } else {
                factor_state=ModelHIlutState::valid;
                prev_factor_nnz=st.factor_nnz;
            }
        }
        sum_krylov+=st.krylov_steps;
        max_krylov=std::max(max_krylov,st.krylov_steps);
        max_true_res=std::max(max_true_res,st.true_residual);
        if(st.rebuilt)++rebuilt_steps;
    }
    if(sum_krylov!=total_krylov_steps || max_krylov!=max_step_krylov_steps
        || max_true_res!=max_step_true_residual || rebuilt_steps!=factorizations)
        throw std::invalid_argument("saved model-h linear steps disagree with totals");
    return factor_state;
}

template<class Result,class Control>
void validate_coupled_iteration_state(const ModelHIterationState& state,const Result& result,
        const Control& control,std::size_t cells,ArrayView<const double> prescribed_b,
        const CoupledGmresLimits& limits=coupled_gmres_limits_3d) {
    for(const auto& field:state.temperature)check(view(field),cells);
    check(view(state.previous),cells*(prescribed_b.size?2:3));
    if(result.stop!=TemperatureStop::budget_exhausted
        || (control.max_iterations?result.iterations>=control.max_iterations:result.iterations!=0)
        || state.have_q!=(result.iterations!=0)
        || !std::isfinite(state.previous_q) || (!state.have_q && state.previous_q!=0.)
        || !std::isfinite(result.residual) || result.residual<0.
        || (state.have_q?!std::isfinite(result.q_b):!std::isnan(result.q_b)))
        throw std::invalid_argument("invalid saved model-h iteration");
    if(prescribed_b.size && !std::equal(state.temperature[1].begin(),state.temperature[1].end(),prescribed_b.data))
        throw std::invalid_argument("saved model-h prescribed field differs");
    if(static_cast<std::uint8_t>(state.ilut_state)>2)
        throw std::invalid_argument("invalid saved model-h ILUT state");
    const bool expect_anchor=state.ilut_state==ModelHIlutState::valid;
    for(std::size_t s=0;s<3;++s) {
        if(expect_anchor) check(view(state.ilut_anchor_temperature[s]),cells);
        else if(!state.ilut_anchor_temperature[s].empty())
            throw std::invalid_argument("unexpected saved model-h ILUT anchor");
    }
    if(expect_anchor && prescribed_b.size
        && !std::equal(state.ilut_anchor_temperature[1].begin(),state.ilut_anchor_temperature[1].end(),prescribed_b.data))
        throw std::invalid_argument("saved model-h ILUT anchor prescribed field differs");
    if(result.iterations==0 && (state.ilut_state!=ModelHIlutState::unfactorized
        || state.total_krylov_steps!=0 || state.max_step_krylov_steps!=0
        || state.factorizations!=0 || state.max_step_true_residual!=0.))
        throw std::invalid_argument("invalid initial saved model-h linear state");
    if(result.total_krylov_steps!=state.total_krylov_steps
        || result.max_step_krylov_steps!=state.max_step_krylov_steps
        || result.factorizations!=state.factorizations
        || result.max_step_true_residual!=state.max_step_true_residual
        || result.linear_steps.size()!=result.iterations)
        throw std::invalid_argument("inconsistent saved model-h linear telemetry");
    const auto expected_ilut_state=validate_coupled_linear_steps(
        result.linear_steps,state.total_krylov_steps,state.max_step_krylov_steps,
        state.factorizations,state.max_step_true_residual,control.step_limit,limits);
    if(state.ilut_state!=expected_ilut_state)
        throw std::invalid_argument("saved model-h ILUT state disagrees with step history");
    std::size_t last=0;
    for(const auto& check:result.finishing_checks) {
        if(check.iterations<=last || check.iterations>result.iterations
            || !std::isfinite(check.energy_error_ratio) || check.energy_error_ratio<0.)
            throw std::invalid_argument("invalid saved model-h finishing history");
        last=check.iterations;
    }
}

inline void restore_iteration(TemperatureStateView fields,const ModelHIterationState& state) {
    const ArrayView<double> values[]{fields.a,fields.b,fields.solid};
    for(std::size_t i=0;i<3;++i)
        std::copy(state.temperature[i].begin(),state.temperature[i].end(),values[i].data);
}

}  // namespace tpmshx::model_h_common
