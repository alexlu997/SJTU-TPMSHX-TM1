#include "solver_plane_arrays.hpp"

namespace tpmshx::bindings {
namespace {
using namespace nb::literals;
using namespace stages;

nb::dict flow(PlaneArrays& a, const PlaneFlow& f, const char* stop) {
    const auto& r = f.result;
    auto result = fields_dict("exit_reason"_a=stop, "converged"_a=bool(r.converged), "iterations"_a=r.iterations,
        "momentum"_a=fields_dict("maximum"_a=r.momentum.maximum),
        "mass"_a=fields_dict("local_residual"_a=r.mass.local_residual, "global_residual"_a=r.mass.global_residual));
    auto steps = items(f.pressure_iteration_count, [&](size_t i) {
        const auto& p = f.pressure_iterations[i];
        auto row = fields_dict("stage"_a=p.stage, "anchor_Pa"_a=p.anchor_Pa);
        if (p.have_estimate) row["estimate_Pa2"] = p.estimate_Pa2;
        if (p.have_relative_error) row["relative_error"] = p.relative_error;
        if (p.have_target) row["target_Pa2"] = p.target_Pa2;
        if (p.have_step) row["step_fraction"] = p.step_fraction;
        if (p.method) row["method"] = p.method;
        return row;
    });
    const auto& p = f.inlet_pressure;
    nb::object inlet = nb::none();
    if (p.available) inlet = fields_dict("passed"_a=bool(p.passed), "definition"_a=p.definition, "iterations"_a=steps,
        "specified_Pa"_a=p.specified_Pa, "realized_Pa"_a=p.realized_Pa, "outlet_Pa"_a=p.outlet_Pa, "outlet_gauge_Pa"_a=p.outlet_gauge_Pa, "minimum_Pa"_a=p.minimum_Pa,
        "relative_error"_a=p.relative_error, "relative_tolerance"_a=p.relative_tolerance);
    return fields_dict("pressure"_a=a.flat(f.pressure), "shape"_a=nb::make_tuple(f.dx.size, f.dy.size),
        "result"_a=result, "reference_pressure"_a=f.reference_pressure, "taper_flux_scale"_a=f.taper_flux_scale,
        "history"_a=fields_dict("legacy"_a=a.flat(f.history[0])), "envelope_valid"_a=bool(f.envelope_valid),
        "envelope_reasons"_a=items(f.envelope_reason_count, [&](size_t i) { return f.envelope_reasons[i]; }),
        "pressure_iterations"_a=steps, "inlet_pressure"_a=inlet);
}

}  // namespace

nb::dict energy_settings(const tpmshx_energy_effective_settings_v1& s) {
    using namespace nb::literals;
    return fields_dict("available"_a=s.available, "algorithm"_a=s.algorithm, "require_enthalpy_update_on_temperature"_a=s.require_enthalpy_update_on_temperature,
        "max_iterations"_a=s.max_iterations, "sweeps"_a=s.sweeps, "omega"_a=s.omega, "update_tolerance"_a=s.update_tolerance,
        "temperature_update_tolerance"_a=s.temperature_update_tolerance, "coupled_energy_tolerance"_a=s.coupled_energy_tolerance, "equation_energy_tolerance"_a=s.equation_energy_tolerance);
}

nb::dict energy_result(const tpmshx_energy_result_v1& e) {
    using namespace nb::literals;
    return fields_dict("algorithm"_a=e.algorithm, "has_temperature_update"_a=e.has_temperature_update, "temperature_update"_a=e.temperature_update, "picard_relaxation"_a=e.picard_relaxation);
}

nb::dict enthalpy_view(const tpmshx_enthalpy_result_v1& h) {
    using namespace nb::literals;
    const auto& a = h.audit;
    auto audit = fields_dict("net"_a=a.net, "solid_abs_sum"_a=a.solid_abs_sum, "denominator"_a=a.denominator, "coupled_ratio"_a=a.coupled_ratio, "equation_ratio"_a=a.equation_ratio,
        "fluid_equations_computed"_a=bool(a.fluid_equations_computed),
        "fluid_abs_sum"_a=sequence(a.fluid_abs_sum), "fluid_cell_max"_a=sequence(a.fluid_cell_max));
    return fields_dict("stop"_a=h.stop, "iterations"_a=h.iterations, "residual"_a=h.residual, "q_a"_a=h.q_a, "q_b"_a=h.q_b, "energy_imbalance"_a=h.energy_imbalance,
        "last_clips"_a=sequence(h.last_clips), "total_clips"_a=sequence(h.total_clips), "inlet_enthalpy"_a=sequence(h.inlet_enthalpy), "used_bicubic"_a=sequence(h.used_bicubic),
        "heos_polish"_a=bool(h.heos_polish), "coolprop_version"_a=static_cast<const char*>(h.coolprop_version),
        "audit_available"_a=bool(h.audit_available), "audit"_a=audit);
}

nb::list closure_list(const tpmshx_stage_range_record_v1* rows, size_t count) {
    using namespace nb::literals;
    return items(count, [&](size_t i) {
        const auto& r = rows[i];
        const auto& v = *r.sample;
        const auto extremum = [&](double value, const size_t* index) -> nb::object {
            return v.have_finite ? nb::make_tuple(value, sequence(index, v.ndim)) : nb::object(nb::none());
        };
        auto row = fields_dict("view"_a=v.view, "model"_a=v.model, "topology"_a=v.topology, "stage"_a=v.stage, "layout"_a=v.layout,
            "side"_a=(v.side ? "B" : "A"), "shape"_a=sequence(v.shape, v.ndim), "bounds"_a=nb::make_tuple(v.lower, v.upper),
            "low"_a=v.low, "high"_a=v.high, "size"_a=v.size, "nonfinite"_a=v.nonfinite,
            "minimum"_a=extremum(v.minimum, r.minimum_index), "maximum"_a=extremum(v.maximum, r.maximum_index));
        return nb::make_tuple(row, r.source_count, r.label, r.quantity, r.unit);
    });
}

namespace {
using namespace nb::literals;
using namespace stages;

nb::dict thermal(PlaneArrays& a, const PlaneThermal& t) {
    auto out = fields_dict("shape"_a=nb::make_tuple(t.nx, t.ny), "mode"_a=t.mode, "stop"_a=t.stop, "iterations"_a=t.iterations, "residual"_a=t.residual, "q_b"_a=t.q_b,
        "dx"_a=a.flat(t.dx), "dy"_a=a.flat(t.dy), "epsilon"_a=a.flat(t.epsilon), "solid_conductivity"_a=a.flat(t.solid_conductivity));
    out["temperature"] = a.flats(t.temperature);
    out["hv"] = a.flats(t.hv);
    out["pressure"] = a.flats(t.pressure);
    out["conductivity"] = a.flats(t.conductivity);
    out["rho_cp"] = a.flats(t.rho_cp);
    out["enthalpy"] = a.flats(t.enthalpy);
    out["uc"] = a.flats(t.uc);
    out["vc"] = a.flats(t.vc);
    out["mass_x"] = a.flats(t.mass_x);
    out["mass_y"] = a.flats(t.mass_y);
    out["inlet_capacity"] = a.flats(t.inlet_capacity);
    out["inlet_profile"] = a.flats(t.inlet_profile);
    out["outlet_profile"] = a.flats(t.outlet_profile);
    if (t.mode == 1) {
        const auto& h = t.model_h;
        out["model_faces"] = items(2, [&](size_t i) {
            const auto& s = h.plane.sides[i];
            return fields_dict("boundary_mass"_a=a.flats(s.boundary_mass_out), "boundary_h"_a=a.flats(s.boundary_h_out),
                "h_faces"_a=a.flats(s.h_faces), "inlet_conduction"_a=a.flat(s.inlet_conduction_faces));
        });
        out["finishing"] = items(h.finishing_count, [&](size_t i) {
            const auto& c = h.finishing_checks[i];
            return fields_dict("iterations"_a=c.iterations, "passed"_a=bool(c.gates[0]), "equations_ok"_a=bool(c.gates[1]));
        });
    }
    if (t.mode == 2) out["enthalpy_info"] = enthalpy_view(t.true_h);
    return out;
}

nb::dict summary(const PlaneSummary& s) {
    auto model = items(2, [&](size_t i) -> nb::object {
        if (!s.model_h_available[i]) return nb::none();
        return fields_dict("cell_count"_a=s.model_h_cell_count[i], "area_m2"_a=s.model_h_area_m2[i]);
    });
    auto nu = items(2, [&](size_t i) -> nb::object {
        if (!s.nu_available[i]) return nb::none();
        return fields_dict("floor"_a=s.nu_floor[i], "floor_fraction"_a=s.nu_floor_fraction[i]);
    });
    nb::object pressure = nb::none();
    if (s.pressure_available) pressure = items(2, [&](size_t i) { return nb::make_tuple(s.pressure_min_Pa[i], s.pressure_max_Pa[i]); });
    return fields_dict("model_h"_a=model, "nu"_a=nu, "pressure_ranges"_a=pressure, "q_net"_a=s.q_net,
        "absolute_duty"_a=items(2, [&](size_t i) { return s.absolute_duty[i]; }), "pressure_clip_hits"_a=s.pressure_clip_hits,
        "red_black"_a=items(2, [&](size_t i) { return s.red_black[i] != 0; }));
}
}  // namespace

nb::dict detach_plane(stages::Capture2D& capture) {
    using namespace nb::literals;
    const auto view = stages::stage_view(capture);
    const auto& r = view.raw;
    const auto& exec = stages::plane_execution(capture);
    const auto& records = *exec.execution.records;
    PlaneArrays a;
    auto evidence = plane_evidence(a, view.evidence);
    std::string report;
    {
        nb::gil_scoped_release release;
        report = stages::plane_report(capture);
    }
    auto out = fields_dict("report"_a=report, "evidence"_a=evidence, "capture_scalars"_a=summary(stages::plane_summary(capture)),
        "flow"_a=items(2, [&](size_t i) { return flow(a, r.flow[i], records.simple_stop[i]); }),
        "main"_a=thermal(a, r.main), "fine"_a=(r.have_fine ? nb::object(thermal(a, r.fine)) : nb::object(nb::none())),
        "algorithm"_a=exec.execution.algorithm, "simple_velocity_relaxation"_a=view.resolved.alpha_velocity,
        "iterations"_a=r.iterations, "q_total"_a=r.q_total, "q_solid"_a=r.q_solid, "energy_imbalance"_a=r.energy_imbalance);
    out["cancelled"] = bool(r.cancelled);
    out["converged"] = bool(r.converged);
    out["outer_converged"] = bool(r.outer_converged);
    out["post_after_last_thermal"] = bool(r.post_after_last_thermal);
    out["simple_ok"] = bool(r.simple_ok);
    out["thermal_ok"] = bool(r.thermal_ok);
    out["envelope_ok"] = bool(r.envelope_ok);
    out["pair_balance_ok"] = bool(r.pair_balance_ok);
    out["model_balance_ok"] = bool(r.model_balance_ok);
    out["have_fine"] = bool(r.have_fine);
    out["fine_accepted"] = bool(r.fine_accepted);
    out["fine_extrapolated"] = bool(r.fine_extrapolated);
    out["fine_warning"] = bool(r.fine_warning);
    out["fine_duty"] = items(2, [&](size_t i) { return r.fine_duty[i]; });
    out["extrapolated_duty"] = items(2, [&](size_t i) { return r.extrapolated_duty[i]; });
    out["pressure_drop"] = items(2, [&](size_t i) { return r.pressure_drop[i]; });
    out["outlet_temperature"] = items(2, [&](size_t i) { return r.outlet_temperature[i]; });
    out["inlet_mass"] = items(2, [&](size_t i) { return r.inlet_mass[i]; });
    out["duty"] = items(2, [&](size_t i) { return r.duty[i]; });
    out["have_finite_duty"] = bool(stages::plane_summary(capture).have_finite_duty);
    out["sco2_notices"] = items(2, [&](size_t i) -> nb::object {
        const auto* message = exec.execution.sco2_notices[i];
        return message ? nb::bytes(message) : nb::object(nb::none());
    });
    out["nu_observations"] = items(2, [&](size_t i) {
        const auto& v = r.nu_observations[i];
        return fields_dict("available"_a=v.available, "cells"_a=v.cells, "floor_cells"_a=v.floor_cells, "raw_min"_a=v.raw_min, "raw_max"_a=v.raw_max,
            "re_min"_a=v.re_min, "re_max"_a=v.re_max, "pr_min"_a=v.pr_min, "pr_max"_a=v.pr_max, "temperature_min"_a=v.temperature_min, "temperature_max"_a=v.temperature_max, "pressure"_a=v.pressure);
    });
    out["simple_flow"] = items(2, [&](size_t i) {
        const auto& m = r.methods[i];
        return fields_dict("algorithm"_a=m.algorithm, "iterations"_a=m.iterations, "proposal_steps"_a=m.proposal_steps, "accepted_proposals"_a=m.accepted_proposals);
    });
    out["outer_history"] = items(r.outer_history_count, [&](size_t i) {
        const auto& h = r.outer_history[i];
        return fields_dict("iteration"_a=h.iteration, "thermal_iterations"_a=h.thermal_iterations, "thermal_converged"_a=bool(h.thermal_converged),
            "outer_converged"_a=bool(h.outer_converged), "relative_density_change"_a=items(2, [&](size_t j) { return h.relative_density_change[j]; }),
            "temperature_change"_a=items(3, [&](size_t j) { return h.temperature_change[j]; }));
    });
    out["last_settings"] = energy_settings(exec.settings.last);
    if (exec.settings.last.available) {
        out["settings"] = items(exec.settings.outer_count, [&](size_t i) { return energy_settings(exec.settings.outer[i]); });
        out["energy_results"] = items(exec.energy.outer_count, [&](size_t i) { return energy_result(exec.energy.outer[i]); });
        out["energy_result"] = energy_result(exec.energy.main.energy);
        out["energy_available"] = exec.energy.main.available;
        out["actual_conductivity"] = a.flats(exec.energy.main.actual_conductivity);
    }
    out["temperature_records"] = items(2, [&](size_t i) -> nb::object {
        if (!records.temperature[i]) return nb::none();
        const auto& t = *records.temperature[i];
        auto cp = items(2, [&](size_t side) -> nb::object {
            return t.solved[side] ? sequence(t.cp_coefficients[side]) : nb::object(nb::none());
        });
        return fields_dict("algorithm"_a=t.algorithm, "cp"_a=cp);
    });
    out["observations"] = closure_list(records.observations, records.observation_count);
    out["last_ranges"] = closure_list(records.last, records.last_count);
    out["mass_matches"] = items(2, [&](size_t i) {
        const auto* faces = view.evidence.thermal.mass[i];
        return nb::make_tuple(faces[0].data == r.main.mass_x[i].data, faces[1].data == r.main.mass_y[i].data);
    });
    return out;
}
}  // namespace tpmshx::bindings
