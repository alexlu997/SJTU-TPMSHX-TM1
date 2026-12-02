#include "solver_plane_arrays.hpp"

namespace tpmshx::bindings {
namespace {
using namespace nb::literals;

nb::list grid(PlaneArrays& a, const tpmshx_stage_grid_v1& v) {
    return items(3, [&](size_t i) { return a.get(v.widths[i]); });
}

nb::dict pressure(PlaneArrays& a, const tpmshx_stage_pressure_v1& p) {
    return fields_dict("pressure"_a=a.get(p.pressure), "grid"_a=grid(a, p.grid), "unit"_a=p.unit,
        "inlet_fraction"_a=a.get(p.inlet_fraction), "outlet_fraction"_a=a.get(p.outlet_fraction),
        "outlet_geom_fraction"_a=a.get(p.outlet_geom_fraction), "reference"_a=scalar(p.reference),
        "inlet_absolute"_a=scalar(p.inlet_absolute), "outlet_absolute"_a=scalar(p.outlet_absolute));
}

nb::dict ledger(PlaneArrays& a, const tpmshx_stage_energy_v1& v) {
    nb::dict phases;
    for (size_t i = 0; i < v.phase_count; ++i) {
        const auto& p = v.phases[i];
        phases[p.name] = fields_dict("solved"_a=p.solved, "residual"_a=a.get(p.residual),
            "advective_out"_a=a.named(p.advective_out, p.advective_count),
            "diffusive_out"_a=a.named(p.diffusive_out, p.diffusive_count),
            "source_integral"_a=a.get(p.source_integral));
    }
    return fields_dict("definition"_a=v.definition, "power_units"_a=v.power_units,
        "physical_dimension"_a=v.physical_dimension, "physical_boundary_complete"_a=v.physical_boundary_complete,
        "phases"_a=phases, "prescribed_b_power"_a=a.get(v.prescribed_b_power));
}

nb::dict model(PlaneArrays& a, const tpmshx_stage_model_certificate_v1& v) {
    auto sides = items(2, [&](size_t i) {
        const auto& s = v.sides[i];
        return fields_dict("physical_boundary_complete"_a=s.physical_boundary_complete,
            "staggered_power"_a=a.group(s.staggered_power, s.staggered_count),
            "boundary_power"_a=a.named(s.boundary_power, s.boundary_count));
    });
    return fields_dict("passed"_a=v.passed, "physical_boundary_complete"_a=v.physical_boundary_complete, "sides"_a=sides);
}

nb::dict thermal(PlaneArrays& a, const tpmshx_stage_thermal_v1& t, bool explicit_missing_mass) {
    nb::dict out;
    out["sides"] = items(2, [&](size_t i) {
        const bool present = t.mass_count[i] != 0;
        return fields_dict("mass"_a=a.group(t.mass[i], t.mass_count[i]),
                           "mass_recorded"_a=present || explicit_missing_mass,
                           "mass_none"_a=!present, "direction"_a=scalar(t.report_direction[i]));
    });
    if (t.energy) out["energy"] = ledger(a, *t.energy);
    if (t.temperature) out["temperature"] = ledger(a, *t.temperature);
    if (t.model_h) out["model_h"] = model(a, *t.model_h);
    if (t.true_h) {
        const auto& h = *t.true_h;
        auto sides = items(2, [&](size_t i) {
            return fields_dict("enthalpy"_a=a.get(h.enthalpy[i]), "inlet_enthalpy"_a=scalar(h.inlet_enthalpy[i]),
                "mass"_a=a.group(h.mass[i], h.mass_count[i]), "boundary_power"_a=a.named(h.boundary_power[i], h.boundary_count[i]));
        });
        out["true_h"] = fields_dict("energy_algorithm"_a=h.energy_algorithm, "boundary_power_units"_a=h.boundary_power_units,
            "version_is_int"_a=!h.invalid_version_type, "energy_algorithm_version"_a=scalar(h.energy_algorithm_version),
            "physical_boundary_complete"_a=h.physical_boundary_complete, "sides"_a=sides);
    }
    return out;
}

nb::dict range(const tpmshx_stage_range_sample_v1& r) {
    auto out = fields_dict("captured"_a=bool(r.captured), "side"_a=r.side, "quantity"_a=r.quantity, "stage"_a=r.stage,
        "layout"_a=r.layout, "unit"_a=r.unit, "source"_a=sequence(r.source, r.source_count),
        "bounds"_a=sequence(r.bounds), "shape"_a=sequence(r.shape, r.rank), "size"_a=r.size,
        "low"_a=r.low, "high"_a=r.high, "nonfinite"_a=r.nonfinite);
    if (r.constraint) out["constraint"] = r.constraint;
    if (r.reason) out["reason"] = r.reason;
    const auto extremum = [&](const double* value, const size_t* index) -> nb::object {
        return value ? nb::make_tuple(*value, sequence(index, r.rank)) : nb::object(nb::none());
    };
    if (r.captured) {
        out["minimum"] = extremum(r.minimum, r.minimum_index);
        out["maximum"] = extremum(r.maximum, r.maximum_index);
    }
    return out;
}

nb::dict applicability(const tpmshx_stage_applicability_v1& v) {
    return fields_dict("version"_a=v.version, "inlet_recorded"_a=bool(v.inlet_recorded),
        "inlet"_a=items(v.inlet_count, [&](size_t i) { return range(v.inlet[i]); }),
        "final"_a=items(v.final_count, [&](size_t i) { return range(v.final_state[i]); }),
        "scope_notes"_a=sequence(v.scope_notes, v.scope_note_count),
        "required"_a=items(v.required_count, [&](size_t i) {
            const auto& r = v.required[i];
            return nb::make_tuple(r.group, r.side, sequence(r.source, r.source_count));
        }));
}
}  // namespace

nb::dict plane_evidence(PlaneArrays& a, const tpmshx_result_evidence_v1& e) {
    using namespace nb::literals;
    auto out = fields_dict("result_id"_a=e.result_id, "dimension"_a=e.dimension, "metadata_dimension"_a=scalar(e.metadata_dimension),
        "quantity_basis"_a=e.quantity_basis, "mass_unit"_a=e.mass_unit, "mode"_a=e.mode, "thermal_mode"_a=e.thermal_mode,
        "temperature_transport"_a=e.temperature_transport, "grid"_a=grid(a, e.grid), "fields"_a=a.named(e.fields, e.field_count),
        "thermal"_a=thermal(a, e.thermal, e.dimension == 3), "thermal_state"_a=e.thermal_state, "execution"_a=e.execution,
        "outer_index"_a=scalar(e.outer_index), "execution_version"_a=e.execution_version,
        "converged"_a=nb::make_tuple(e.converged, nb::none()), "model_active_b"_a=e.model_active_b,
        "richardson"_a=e.richardson_extrapolated, "absent_records"_a=sequence(e.absent_records, e.absent_record_count),
        "parameter_epsilon"_a=a.get(e.parameter_epsilon), "design_epsilon"_a=a.get(e.design_epsilon),
        "split_a"_a=a.scalar_array(e.split_a), "solid_density"_a=a.scalar_array(e.solid_density));
    nb::dict declarations, gates, executed, models;
    for (size_t i = 0; i < e.field_metadata_count; ++i) {
        const auto& f = e.field_metadata[i];
        declarations[f.name] = nb::make_tuple(f.unit, f.state);
    }
    for (size_t i = 0; i < e.convergence_gate_count; ++i) {
        const auto& g = e.convergence_gates[i];
        gates[g.name] = nb::make_tuple(g.value, nb::none(), nb::none());
    }
    for (size_t i = 0; i < e.executed_side_count; ++i) {
        const auto& s = e.executed_sides[i];
        executed[s.side] = nb::make_tuple(s.fluid, s.solved);
    }
    for (size_t i = 0; i < e.model_certificate_count; ++i) {
        const auto& m = e.model_certificates[i];
        models[m.level] = model(a, m.value);
    }
    out["field_metadata"] = declarations;
    out["gates"] = gates;
    out["executed_sides"] = executed;
    out["model_certificates"] = models;
    out["strict_ratios"] = items(4, [&](size_t i) { return scalar(e.strict_ratios[i]); });
    out["source_power"] = items(2, [&](size_t i) { return scalar(e.source_power[i]); });
    out["sides"] = items(2, [&](size_t i) {
        return fields_dict("pressure"_a=(e.pressure[i] ? nb::object(pressure(a, *e.pressure[i])) : nb::object(nb::none())),
            "active"_a=bool(e.active_fluids[i]),
            "direction"_a=scalar(e.direction[i]), "inlet_temperature"_a=a.scalar_array(e.inlet_temperature[i]),
            "inlet_geom_fraction"_a=a.get(e.inlet_geom_fraction[i]), "outlet_geom_fraction"_a=a.get(e.outlet_geom_fraction[i]),
            "rho_cp"_a=a.get(e.rho_cp[i]));
    });
    if (e.true_h_certificate) {
        const auto& h = *e.true_h_certificate;
        out["true_h_certificate"] = fields_dict("converged"_a=h.converged, "clip_counts"_a=a.get(h.clip_counts),
            "sides"_a=items(2, [&](size_t i) { return nb::make_tuple(scalar(h.ratios[i]), scalar(h.tolerances[i])); }));
    }
    if (e.fine) {
        const auto& f = *e.fine;
        out["fine"] = fields_dict("empty_record"_a=bool(f.empty_record), "grid"_a=grid(a, f.grid),
            "thermal"_a=thermal(a, f.thermal, false), "fields"_a=a.named(f.fields, f.field_count), "epsilon"_a=a.get(f.epsilon),
            "sides"_a=items(2, [&](size_t i) {
                return fields_dict("rho_cp"_a=a.get(f.rho_cp[i]), "inlet_fraction"_a=a.get(f.inlet_fraction[i]),
                    "outlet_fraction"_a=a.get(f.outlet_fraction[i]));
            }));
    }
    out["applicability"] = applicability(*e.applicability);
    return out;
}
}  // namespace tpmshx::bindings
