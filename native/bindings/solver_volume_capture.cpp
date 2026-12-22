#include "solver_plane_arrays.hpp"
#include "../solver/stage/stage_capture_3d.hpp"

namespace tpmshx::bindings {
namespace {
using namespace nb::literals;
using namespace stages;

nb::object pressure_state(const VolumePressureState& p) {
    if (!p.available) return nb::none();
    return fields_dict("specified_Pa"_a=p.specified, "realized_Pa"_a=p.realized, "outlet_Pa"_a=p.outlet,
        "outlet_gauge_Pa"_a=p.outlet_gauge, "minimum_Pa"_a=p.minimum,
        "relative_error"_a=p.relative_error, "relative_tolerance"_a=p.relative_tolerance,
        "passed"_a=bool(p.passed), "definition"_a=p.definition);
}

nb::dict bootstrap_traces(const VolumeRaw& r) {
    nb::dict traces;
    for (size_t side = 0; side < 2; ++side) {
        const auto& view = r.bootstrap_traces[side];
        const char* label = side ? "B" : "A";
        if (!view.available) {
            traces[label] = nb::none();
            continue;
        }
        auto levels = items(view.level_count, [&](size_t i) {
            const auto& row = view.levels[i];
            return fields_dict("depth"_a=row.depth, "fine_shape"_a=sequence(row.fine_shape),
                "coarse_shape"_a=sequence(row.coarse_shape), "iteration_cap"_a=row.iteration_cap,
                "charged_iterations"_a=row.charged_iterations, "stop"_a=row.stop,
                "solve_started"_a=bool(row.solve_started), "applied"_a=bool(row.applied),
                "converged"_a=bool(row.converged), "child_selected"_a=bool(row.child_selected));
        });
        traces[label] = fields_dict("policy"_a=view.policy, "decision"_a=view.decision,
            "selected"_a=bool(view.selected), "fine_shape"_a=sequence(view.fine_shape),
            "coarse_iteration_cap"_a=view.coarse_iteration_cap,
            "recursive_iteration_cap"_a=view.recursive_iteration_cap,
            "auto_cell_threshold"_a=view.auto_cell_threshold,
            "min_coarse_axis"_a=view.min_coarse_axis, "actual_levels"_a=view.actual_levels,
            "started_cap_sum"_a=view.started_cap_sum,
            "total_charged_iterations"_a=view.total_charged_iterations, "levels"_a=levels);
    }
    return traces;
}

nb::object flow_view(PlaneArrays& a, const VolumeFlow& f, const char* stop, bool emit_audit) {
    if (!f.widths[0].size) return nb::none();
    auto widths = nb::make_tuple(a.flat(f.widths[0]), a.flat(f.widths[1]), a.flat(f.widths[2]));
    auto history = items(f.pressure_iteration_count, [&](size_t i) {
        const auto& p = f.pressure_iterations[i];
        auto row = fields_dict("stage"_a=p.stage, "anchor_Pa"_a=p.anchor);
        if (p.has_estimate) row["estimate_Pa2"] = p.estimate;
        if (p.has_relative_error) row["relative_error"] = p.relative_error;
        if (p.has_target) row["target_Pa2"] = p.target;
        if (p.has_step_fraction) row["step_fraction"] = p.step_fraction;
        if (p.method) row["method"] = p.method;
        return row;
    });
    auto inlet = pressure_state(f.inlet_pressure);
    if (!inlet.is_none()) nb::cast<nb::dict>(inlet)["iterations"] = history;
    const auto& last = f.last;
    const auto& pr = last.pressure;
    auto pressure = fields_dict("success"_a=pr.success, "iterations"_a=pr.iterations,
        "rebuild_count"_a=pr.rebuild_count, "hierarchy_bytes"_a=pr.hierarchy_bytes,
        "superlu_info"_a=pr.superlu_info, "rhs_scale"_a=pr.rhs_scale,
        "relative_residual"_a=pr.relative_residual, "absolute_residual"_a=pr.absolute_residual,
        "iterative_relative_residual"_a=pr.iterative_relative_residual,
        "pin_max_abs"_a=pr.pin_max_abs, "diagonal_drift"_a=pr.diagonal_drift,
        "build_seconds"_a=pr.build_seconds, "solve_seconds"_a=pr.solve_seconds,
        "method"_a=static_cast<const char*>(pr.method), "exit"_a=static_cast<const char*>(pr.exit),
        "amg_exit"_a=static_cast<const char*>(pr.amg_exit),
        "rebuild_reason"_a=static_cast<const char*>(pr.rebuild_reason),
        "detail"_a=static_cast<const char*>(pr.detail));
    auto last_dict = fields_dict("exit_reason"_a=stop, "converged"_a=bool(last.converged),
        "post_closure_measured"_a=bool(last.post_closure_measured),
        "post_closure_certified"_a=bool(last.post_closure_certified),
        "iterations"_a=last.iterations, "pressure_clip_hits"_a=last.pressure_clip_hits,
        "post_closure_rejections"_a=last.post_closure_rejections, "final_res"_a=last.legacy_residual,
        "res_norm_ref"_a=last.legacy_reference, "final_res_mom"_a=last.momentum.maximum,
        "final_res_mass_local"_a=last.mass.local_residual, "final_res_mass_global"_a=last.mass.global_residual,
        "outlet_backflow_frac"_a=last.mass.backflow_fraction, "pressure"_a=pressure);
    nb::object boot = nb::none();
    if (f.bootstrap.available) {
        const auto& b = f.bootstrap;
        boot = fields_dict("applied"_a=bool(b.applied), "coarse_converged"_a=bool(b.converged),
            "coarse_iters"_a=b.iterations, "coarse_shape"_a=sequence(b.shape),
            "coarse_residual"_a=b.residual, "reason"_a=b.reason);
    }
    auto out = fields_dict("widths"_a=widths, "pressure_reference"_a=f.pressure_reference,
        "pressure"_a=a.flat(f.pressure), "inlet_opening"_a=a.flat(f.inlet_opening),
        "outlet_opening"_a=a.flat(f.outlet_opening), "density_real"_a=a.flat(f.density_real),
        "legacy"_a=a.flat(f.legacy), "last"_a=last_dict, "pressure_iterations"_a=history,
        "inlet_pressure"_a=inlet, "bootstrap"_a=boot);
    if (emit_audit) {
        out["u"] = a.flat(f.u);
        out["v"] = a.flat(f.v);
        out["w"] = a.flat(f.w);
        out["density"] = a.flat(f.density);
        out["epsilon"] = a.flat(f.epsilon);
    }
    return out;
}

nb::list finishing_checks(const tpmshx_model_h_result_v1& h) {
    return items(h.finishing_count, [&](size_t i) {
        const auto& c = h.finishing_checks[i];
        return nb::make_tuple(c.iterations, items(6, [&](size_t k) { return bool(c.gates[k]); }));
    });
}

nb::dict model_h_faces(PlaneArrays& a, const tpmshx_model_h_result_v1& h) {
    constexpr const char* names[]{"x-", "x+", "y-", "y+", "z-", "z+"};
    nb::dict out;
    for (size_t s = 0; s < 2; ++s) {
        nb::dict faces;
        for (size_t f = 0; f < 6; ++f) faces[names[f]] = a.flat(h.volume.sides[s].boundaries[f].enthalpy_faces);
        out[s ? "B" : "A"] = faces;
    }
    return out;
}

nb::dict drag_summary(const tpmshx_preparation_df_summary_v1& d) {
    return fields_dict("scalar"_a=bool(d.scalar), "minimum"_a=d.minimum, "maximum"_a=d.maximum);
}
}  // namespace

nb::dict detach_volume(stages::Capture3D& capture, bool emit_audit) {
    using namespace nb::literals;
    const auto view = stages::stage_view(capture);
    const auto& r = view.raw;
    auto traces = bootstrap_traces(r);
    if (r.stop == 2) {
        return fields_dict("stop"_a=r.stop, "bootstrap"_a=traces);
    }
    VolumeSummary sum{};
    std::string report;
    {
        nb::gil_scoped_release release;
        sum = stages::volume_summary(capture, emit_audit);
        report = stages::volume_report(capture);
    }
    const auto& exec = stages::volume_execution(capture);
    const auto& records = *exec.execution.records;
    PlaneArrays a;
    auto evidence = plane_evidence(a, view.evidence);
    auto summary = fields_dict("model_h_cell_count"_a=sum.model_h_cell_count, "q_net"_a=sum.q_net,
        "pressure_clip_hits"_a=sum.pressure_clip_hits,
        "nu"_a=items(2, [&](size_t i) -> nb::object {
            if (!sum.nu_available[i]) return nb::none();
            return fields_dict("floor"_a=sum.nu_floor[i], "floor_fraction"_a=sum.nu_floor_fraction[i]);
        }),
        "audit_outlet"_a=items(2, [&](size_t i) -> nb::object {
            return sum.audit_outlet[i].size ? a.flat(sum.audit_outlet[i]) : nb::object(nb::none());
        }));
    auto out = fields_dict("stop"_a=r.stop, "bootstrap"_a=traces, "report"_a=report, "evidence"_a=evidence,
        "summary"_a=summary, "thermal_mode"_a=r.thermal_mode, "thermal_outer_index"_a=r.thermal_outer_index,
        "energy_imbalance"_a=r.energy_imbalance, "interior_duty"_a=r.interior_duty,
        "interior_imbalance"_a=r.interior_imbalance, "enthalpy_imbalance"_a=r.enthalpy_imbalance,
        "algorithm"_a=exec.execution.algorithm, "red_black"_a=bool(exec.execution.red_black));
    out["converged"] = bool(r.converged);
    out["simple_ok"] = bool(r.simple_ok);
    out["thermal_ok"] = bool(r.thermal_ok);
    out["outer_ok"] = bool(r.outer_ok);
    out["finite_fields"] = bool(r.finite_fields);
    out["envelope_ok"] = bool(r.envelope_ok);
    out["post_after_last_thermal"] = bool(r.post_after_last_thermal);
    out["pressure_drop"] = items(2, [&](size_t i) { return r.pressure_drop[i]; });
    out["outlet_temperature"] = items(2, [&](size_t i) { return r.outlet_temperature[i]; });
    out["inlet_mass"] = items(2, [&](size_t i) { return r.inlet_mass[i]; });
    out["duty"] = items(2, [&](size_t i) { return r.duty[i]; });
    out["solid_exchange"] = items(2, [&](size_t i) { return r.solid_exchange[i]; });
    out["interior_exchange"] = items(2, [&](size_t i) { return r.interior_exchange[i]; });
    out["physical_mass_in"] = items(2, [&](size_t i) { return r.physical_mass_in[i]; });
    out["physical_mass_out"] = items(2, [&](size_t i) { return r.physical_mass_out[i]; });
    out["mass_imbalance"] = items(2, [&](size_t i) { return r.mass_imbalance[i]; });
    out["inlet_cp"] = items(2, [&](size_t i) { return r.inlet_cp[i]; });
    out["enthalpy"] = a.flats(r.enthalpy);
    out["conductivity"] = a.flats(r.conductivity);
    out["mass"] = items(2, [&](size_t s) { return a.flats(r.mass[s]); });
    out["face_velocity"] = items(2, [&](size_t s) { return a.flats(r.face_velocity[s]); });
    out["flow"] = items(2, [&](size_t i) { return flow_view(a, r.flow[i], records.simple_stop[i], emit_audit); });
    out["has_model_h"] = bool(r.has_model_h);
    if (r.has_model_h) {
        out["model_h_faces"] = model_h_faces(a, r.model_h);
        out["model_h_finishing"] = finishing_checks(r.model_h);
    }
    out["has_true_h"] = bool(r.has_true_h);
    if (r.has_true_h) out["true_h"] = enthalpy_view(r.true_h);
    out["staggered"] = items(2, [&](size_t i) -> nb::object {
        const auto& p = r.staggered[i];
        if (!p.available) return nb::none();
        return fields_dict("skipped"_a=bool(p.skipped), "used_bordered_lu"_a=bool(p.used_bordered_lu),
            "cg_iterations"_a=p.cg_iterations, "rhs_mean"_a=p.rhs_mean, "residual_relative"_a=p.residual_relative,
            "residual_available"_a=bool(p.residual_available), "residual_cells"_a=a.flat(p.residual_cells),
            "residual_sum"_a=p.residual_sum, "residual_max"_a=p.residual_max, "exchange"_a=p.exchange,
            "global_ratio"_a=p.global_ratio, "cell_ratio"_a=p.cell_ratio);
    });
    out["outer"] = items(r.outer_count, [&](size_t i) {
        const auto& h = r.outer[i];
        auto row = fields_dict("outer"_a=h.outer_index, "iters"_a=h.thermal_iterations,
            "residual"_a=h.thermal_residual, "converged"_a=bool(h.thermal_converged),
            "coupling_converged"_a=bool(h.coupling_converged),
            "temperature_change"_a=fields_dict("Ta"_a=h.temperature_change[0], "Tb"_a=h.temperature_change[1], "Ts"_a=h.temperature_change[2]),
            "inlet_pressure"_a=nb::make_tuple(pressure_state(h.inlet_pressure[0]), pressure_state(h.inlet_pressure[1])),
            "pressure_reference"_a=items(2, [&](size_t s) { return h.pressure_reference[s]; }),
            "pressure_range"_a=items(2, [&](size_t s) { return items(2, [&](size_t k) { return h.pressure_range[s][k]; }); }),
            "has_model_h"_a=bool(h.has_model_h), "has_true_h"_a=bool(h.has_true_h));
        if (h.startup_total_iterations) {
            row["coupling_startup"] = fields_dict(
                "rejected_attempts"_a=items(h.rejected_startup_count, [&](size_t k) {
                    return fields_dict("iterations"_a=h.rejected_startup_iterations[k], "reason"_a=h.rejected_startup_reasons[k]);
                }),
                "total_iterations"_a=h.startup_total_iterations,
                "iteration_budget"_a=view.resolved.thermal_iterations);
        }
        if (h.has_model_h) row["model_h_finishing"] = finishing_checks(h.model_h);
        if (h.has_true_h) row["true_h"] = enthalpy_view(h.true_h);
        return row;
    });
    out["simple_failures"] = items(r.simple_failure_count, [&](size_t i) { return r.simple_failures[i]; });
    out["warnings"] = items(r.warning_count, [&](size_t i) { return r.warnings[i]; });
    out["envelope_reasons"] = items(r.envelope_reason_count, [&](size_t i) { return r.envelope_reasons[i]; });
    out["nu_observations"] = items(2, [&](size_t i) {
        const auto& v = r.nu_observations[i];
        return fields_dict("available"_a=v.available, "cells"_a=v.cells, "floor_cells"_a=v.floor_cells,
            "raw_min"_a=v.raw_min, "raw_max"_a=v.raw_max, "re_min"_a=v.re_min, "re_max"_a=v.re_max,
            "pr_min"_a=v.pr_min, "pr_max"_a=v.pr_max, "temperature_min"_a=v.temperature_min,
            "temperature_max"_a=v.temperature_max, "pressure"_a=v.pressure);
    });
    out["final_conductivity"] = emit_audit ? a.flats(r.final_conductivity) : items(2, [](size_t) { return nb::none(); });
    out["final_rho_cp"] = emit_audit ? a.flats(r.final_rho_cp) : items(2, [](size_t) { return nb::none(); });
    out["resolved"] = fields_dict("simple_velocity_relaxation"_a=view.resolved.simple.alpha_velocity,
        "max_outer"_a=view.resolved.max_outer, "thermal_iterations"_a=view.resolved.thermal_iterations,
        "conservative"_a=bool(view.resolved.conservative), "variable_rho_cp"_a=bool(view.resolved.variable_rho_cp),
        "red_black_energy"_a=bool(view.resolved.red_black_energy));
    out["last_settings"] = energy_settings(exec.settings.last);
    out["outer_settings"] = items(exec.settings.outer_count, [&](size_t i) { return energy_settings(exec.settings.outer[i]); });
    if (exec.settings.last.available) {
        out["energy_available"] = exec.energy.available;
        out["energy_result"] = energy_result(exec.energy.energy);
        out["energy_outer"] = items(exec.energy.outer_count, [&](size_t i) { return energy_result(exec.energy.outer[i]); });
        out["actual_conductivity"] = a.flats(exec.energy.actual_conductivity);
    }
    if (records.temperature[0]) {
        const auto& t = *records.temperature[0];
        auto cp = items(2, [&](size_t side) -> nb::object {
            return t.solved[side] ? sequence(t.cp_coefficients[side]) : nb::object(nb::none());
        });
        out["temperature_record"] = fields_dict("algorithm"_a=t.algorithm, "cp"_a=cp);
    } else {
        out["temperature_record"] = nb::none();
    }
    out["observations"] = closure_list(records.observations, records.observation_count);
    out["last_ranges"] = closure_list(records.last, records.last_count);
    out["sco2_notices"] = items(2, [&](size_t i) -> nb::object {
        const auto* message = exec.execution.sco2_notices[i];
        return message ? nb::bytes(message) : nb::object(nb::none());
    });
    auto executed_sides = items(2, [&](size_t i) { return bool(view.evidence.executed_sides[i].solved); });
    out["diagnostics"] = fields_dict(
        "base_drag"_a=items(2, [&](size_t i) { return drag_summary(records.base_drag[i]); }),
        "applied_drag"_a=items(2, [&](size_t i) -> nb::object {
            if (!view.evidence.executed_sides[i].solved) return nb::none();
            return items(2, [&](size_t k) { return drag_summary(records.applied_drag[i][k]); });
        }),
        "executed_sides"_a=executed_sides,
        "strict_ratios"_a=items(4, [&](size_t i) { return scalar(view.evidence.strict_ratios[i]); }),
        "history_converged"_a=bool(records.thermal_history_converged),
        "transient"_a=items(records.transient_count, [&](size_t i) { return records.transient_failures[i]; }),
        "final"_a=items(records.final_count, [&](size_t i) { return records.final_failures[i]; }));
    return out;
}
}  // namespace tpmshx::bindings
