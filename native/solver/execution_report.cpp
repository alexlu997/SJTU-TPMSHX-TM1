#include "execution_report.hpp"
#include "quick_design_stage.hpp"
#include "full_3d_thermal_controls.hpp"
#include "tpmshx/model_coefficients.hpp"
#include <cmath>

namespace tpmshx::stages {
namespace {
using Object = Report::Object;
using List = Report::List;
constexpr const char* sides[]{"A", "B"};
Report text(const char* value) { return value ? Report(value) : Report(); }
Report samples(const tpmshx_property_sampling_v1& values) {
    List rows;
    for (size_t i = 0; i < values.count; ++i) {
        const auto& r = values.records[i];
        rows.emplace_back(Object{{"side", sides[r.side]}, {"outer_index", r.outer_index},
            {"stage", text(r.stage)}, {"quantity", text(r.quantity)}, {"provider", text(r.provider)},
            {"temperature", text(r.temperature)}, {"pressure", text(r.pressure)}, {"operation", text(r.operation)}});
    }
    return rows;
}
Object model_h_settings(const tpmshx_stage_execution_v1& run, size_t i) {
    const auto& r = run.model_h.records[i];
    if (r.coupled_newton) {
        if (r.refined > 1 || !r.max_iterations || r.chunk_iterations || r.total_iteration_budget < r.max_iterations
            || !std::isfinite(r.temperature_tolerance) || r.temperature_tolerance <= 0
            || !std::isfinite(r.q_relative_tolerance) || r.q_relative_tolerance < 0)
            throw std::invalid_argument("invalid native model-h iteration record");
        return Object{{"iteration_unit", "coupled_field_step"}, {"max_iterations", r.max_iterations},
            {"temperature_update_tolerance_K", r.temperature_tolerance}, {"q_relative_tolerance", r.q_relative_tolerance},
            {"total_iteration_budget", r.total_iteration_budget}};
    }
    if (r.refined > 1 || !r.max_iterations || !r.chunk_iterations || r.total_iteration_budget < r.max_iterations
        || !std::isfinite(r.temperature_tolerance) || r.temperature_tolerance <= 0
        || !std::isfinite(r.q_relative_tolerance) || r.q_relative_tolerance < 0)
        throw std::invalid_argument("invalid native model-h iteration record");
    Object settings{{"max_iterations", r.max_iterations}, {"chunk_iterations", r.chunk_iterations},
        {"temperature_update_tolerance_K", r.temperature_tolerance}, {"q_relative_tolerance", r.q_relative_tolerance},
        {"total_iteration_budget", r.total_iteration_budget}};
    if (run.acceleration) {
        const auto& policy = run.acceleration[i];
        if (policy.enabled > 1 || !policy.sweeps_per_block || policy.history_limit < 2)
            throw std::invalid_argument("invalid native model-h acceleration record");
        settings.emplace("acceleration", Object{{"enabled", bool(policy.enabled)},
            {"sweeps_per_block", policy.sweeps_per_block}, {"history_limit", policy.history_limit}});
    }
    return settings;
}
List linear_steps_list(const tpmshx_model_h_linear_step_v1* records, size_t count) {
    List steps;
    constexpr const char* reasons[]{"none", "initial", "slow_prev", "mid_budget", "stagnation"};
    for (size_t k = 0; k < count; ++k) {
        const auto& st = records[k];
        const char* reason = st.rebuild_reason < 5 ? reasons[st.rebuild_reason] : "unknown";
        steps.emplace_back(Object{
            {"newton_step", st.newton_step}, {"krylov_steps", st.krylov_steps},
            {"rebuilt", bool(st.rebuilt)}, {"rebuild_reason", reason},
            {"row_scale_min", st.row_scale_min}, {"row_scale_max", st.row_scale_max},
            {"true_residual", st.true_residual}, {"alpha", st.alpha},
            {"factor_nnz", st.factor_nnz}
        });
    }
    return steps;
}
Report iterations(const tpmshx_stage_execution_v1& run) {
    List rows;
    for (size_t i=0; i<run.model_h.count; ++i) {
        const auto& r=run.model_h.records[i];
        Object row{{"outer_index", r.outer_index}, {"attempt", r.attempt},
            {"stage", r.refined ? "refined_thermal" : "outer_thermal"}, {"settings", model_h_settings(run,i)}};
        if (r.coupled_newton) {
            row.emplace("total_krylov_steps", r.total_krylov_steps);
            row.emplace("max_step_krylov_steps", r.max_step_krylov_steps);
            row.emplace("factorizations", r.factorizations);
            row.emplace("max_step_true_residual", r.max_step_true_residual);
            row.emplace("linear_steps", linear_steps_list(r.linear_steps, r.linear_step_count));
        }
        rows.emplace_back(std::move(row));
    }
    return Object{{"version", "model_h_iterations_v1"}, {"records", std::move(rows)}};
}
Report unavailable(const char* reason) {
    return Object{{"value", nullptr}, {"status", "unavailable"}, {"reason", reason}};
}
std::string label(tpmshx_preparation_text_v1 value) {
    return value.size ? std::string(value.data, value.size) : std::string{};
}
Report full_models(const tpmshx_preparation_model_ref_v1 (&refs)[4]) {
    List models;
    for (const auto& ref : refs)
        models.emplace_back(Object{{"name", label(ref.name)}, {"version", label(ref.version)}, {"side", label(ref.side)}});
    return models;
}
Report f2(const tpmshx_simple_f2_v1& f) {
    return Object{{"mode", "f2"}, {"mom_tol", f.momentum_tolerance}, {"mass_local_tol", f.local_mass_tolerance},
        {"mass_global_tol", f.global_mass_tolerance}, {"backflow_maximum", f.backflow_maximum},
        {"velocity_check_tolerance", f.velocity_check_tolerance}, {"confirmations", f.confirmations},
        {"momentum_interval", f.momentum_interval}, {"stall_ratio", f.stall_ratio}, {"stall_window", f.stall_window}};
}
template<class Coefficients> List values(const Coefficients& coefficients) {
    return List(std::begin(coefficients), std::end(coefficients));
}
Report nusselt(uint32_t fluid, uint32_t topology, double multiplier, const tpmshx_preparation_sco2_nu_v2& selection) {
    namespace m = model_coefficients;
    Object nu{{"topology", topology ? "Gyroid" : "Diamond"}};
    switch (fluid) {
    case 0:
        nu.emplace("model", "air"); nu.emplace("coefficients", values(m::nu_air[topology]));
        nu.emplace("multiplier", m::nu_roughness_factor); break;
    case 1:
        nu.emplace("model", "water"); nu.emplace("coefficients", values(m::nu_water[topology]));
        nu.emplace("multiplier", 1.); break;
    case 2:
        nu.emplace("model", "sco2"); nu.emplace("coefficients", values(m::nu_sco2[topology]));
        nu.emplace("selection", selection.mode ? "experimental" : "cfd_smooth");
        nu.emplace("parameter_version", label(selection.parameter_version)); nu.emplace("multiplier", multiplier); break;
    case 3:
        nu.emplace("model", "co2"); nu.emplace("coefficients", values(m::nu_co2[topology]));
        nu.emplace("parameter_version", m::co2_model_version); nu.emplace("multiplier", m::co2_nu_multiplier); break;
    default: throw std::logic_error("unknown completed Nu model");
    }
    return nu;
}
Report thermal_recipe(const tpmshx_stage_execution_v1& run, const tpmshx_energy_effective_settings_v1& eos,
                      bool fine) {
    if (!fine && eos.available) {
        constexpr const char* algorithms[]{"legacy_h_fou", "temperature_fou", "temperature_sou"};
        Object settings{{"energy_algorithm", algorithms[eos.algorithm]}, {"max_iterations", eos.max_iterations},
            {"sweeps", eos.sweeps}, {"omega", eos.omega}, {"update_tol", eos.update_tolerance},
            {"coupled_energy_tol", eos.coupled_energy_tolerance}, {"equation_energy_tol", eos.equation_energy_tolerance},
            {"require_enthalpy_update_on_temperature", bool(eos.require_enthalpy_update_on_temperature)}};
        if (eos.algorithm) settings.emplace("temperature_update_tol_K", eos.temperature_update_tolerance);
        return settings;
    }
    for (size_t i=run.model_h.count; i>0; --i)
        if (bool(run.model_h.records[i-1].refined)==fine) return model_h_settings(run,i-1);
    const auto* temperature = run.records->temperature[fine ? 1 : 0];
    if (temperature && temperature->algorithm) return Object{{"algorithm", temperature->algorithm}};
    return unavailable("no_completed_thermal_call");
}
Report side_settings(bool solved, const char* fluid, double scale_k, double scale_f, Report nu) {
    return Object{{"solved", solved}, {"fluid", fluid}, {"scale_K", scale_k}, {"scale_F", scale_f},
        {"nusselt", solved ? std::move(nu) : unavailable("prescribed_side")}};
}
void encode_measurements(Report& measurement) {
    if (auto* number=std::get_if<double>(&measurement.value)) {
        if (!std::isfinite(*number))
            measurement=std::isnan(*number) ? "NaN" : *number>0 ? "Infinity" : "-Infinity";
    } else if (auto* rows=std::get_if<List>(&measurement.value)) {
        for (auto& row : *rows) encode_measurements(row);
    } else if (auto* fields=std::get_if<Object>(&measurement.value)) {
        for (auto& field : *fields) encode_measurements(field.second);
    }
}
Object numerical(const char* route, Report models, Object flow, Object thermal) {
    Object snapshot{{"version", "effective_settings_v1"}, {"route", route}, {"models", std::move(models)},
        {"flow", std::move(flow)}, {"thermal", std::move(thermal)}};
    for (auto& field : snapshot) encode_measurements(field.second);
    return snapshot;
}
Report normalization(const tpmshx_energy_update_scale_v1& value) {
    if (!value.available) return {};
    if (value.available != 1 || value.reference_independent > 1)
        throw std::invalid_argument("native energy update scale has invalid flags");
    for (double scale : value.scale)
        if (!std::isfinite(scale) || scale < 1)
            throw std::invalid_argument("native energy update scale must be finite and at least 1 J/kg");
    return Object{{"definition", value.reference_independent ? "inlet_cp_times_temperature_difference_v1" : "inlet_enthalpy_difference_v1"},
        {"unit", "J/kg"}, {"sides", Object{{"A", value.scale[0]}, {"B", value.scale[1]}}},
        {"source", "native_completed_thermal_call"}};
}
const char* field_state(const tpmshx_result_evidence_v1& evidence, const std::string& name) {
    for (size_t i = 0; i < evidence.field_metadata_count; ++i)
        if (name == evidence.field_metadata[i].name) return evidence.field_metadata[i].state;
    throw std::logic_error("completed result lacks a field declaration for " + name);
}
}
Report::Object execution_report(const tpmshx_stage_execution_v1& run, const tpmshx_result_evidence_v1& e) {
    Object fluids, directions, pressure, executed;
    List shape;
    for (int i = 0; i < e.dimension; ++i) shape.emplace_back(e.grid.widths[i]->shape[0]);
    for (size_t i = 0; i < 2; ++i) {
        const std::string side = sides[i];
        const auto& relation = run.records->energy[i];
        fluids.emplace(side, e.executed_sides[i].fluid);
        if (e.active_fluids[i])
            directions.emplace(side, *(e.dimension == 2 ? e.direction[i] : e.thermal.report_direction[i]));
        if (e.pressure[i]) pressure.emplace(side, field_state(e, "P_report_" + side));
        Object energy{{"relation", relation.relation}, {"property_provider", text(relation.provider)},
            {"temperature_field", i ? "Tb" : "Ta"}};
        Object evaluation{{"state_update", text(relation.state_update)}};
        if (relation.eos_fluid) {
            energy.emplace("fluid", relation.eos_fluid);
            energy.emplace("pressure_field", "P_thermal_" + side);
            energy.emplace("pressure_state", field_state(e, "P_thermal_" + side));
            evaluation.emplace("final_property_backend", "HEOS");
        }
        executed.emplace(side, Object{{"fluid", e.executed_sides[i].fluid}, {"solved", bool(relation.solved)},
            {"energy", std::move(energy)}, {"property_evaluation", std::move(evaluation)}});
    }
    return {{"property_sampling", samples(run.records->sampling)}, {"model_h_iterations", iterations(run)},
        {"enthalpy_update_normalization", normalization(run.update_scale)}, {"last_main_model_h", run.last_main_model_h},
        {"input", Object{{"shape", std::move(shape)}, {"fluids", std::move(fluids)}, {"directions", std::move(directions)}}},
        {"facts", Object{{"version", e.execution_version}, {"dimension", e.dimension}, {"sides", std::move(executed)},
            {"thermal", Object{{"thermal_mode", e.thermal_mode}, {"unknown", run.unknown}, {"temperature_transport", text(e.temperature_transport)}}},
            {"evidence", Object{{"thermal_state", field_state(e, "Ta")}, {"mass_state", e.thermal_state},
                {"pressure_report_states", std::move(pressure)}, {"outer_index", *e.outer_index}}}}}};
}

Report effective_settings(const tpmshx_preparation_case_2d_v1& p, const PlaneResultView& result,
                          const PlaneExecution& view, const PlaneFlowMethod (&methods)[2]) {
    const auto& c=result.resolved;
    const auto& raw=result.raw;
    const auto& run=view.execution;
    Object active, algorithms;
    for (size_t i=0; i<2; ++i) {
        const auto& drag=p.sides[i].drag_evidence;
        active.emplace(sides[i], side_settings(true, result.evidence.executed_sides[i].fluid, drag.scale_permeability,
            drag.scale_forchheimer, nusselt(c.sides[i].fluid, c.topology, c.sco2_nu_multiplier, p.sco2_nu)));
        algorithms.emplace(sides[i], text(methods[i].algorithm));
    }
    return numerical("full_2d", full_models(p.models),
        {{"sides", std::move(active)}, {"df_mode", p.input.df_mode ? "experimental" : "cfd_smooth"},
         {"simple_flow", std::move(algorithms)}, {"f2", f2(c.f2)}, {"iterations", c.simple_iterations},
         {"sweeps", c.simple_sweeps}, {"simple_velocity_relaxation", c.alpha_velocity},
         {"pressure_relaxation", c.alpha_pressure}, {"density_relaxation", c.alpha_density},
         {"pressure_shooting", bool(c.pressure_shooting)}, {"envelope_mode", text(c.envelope_mode)}},
        {{"method", result.evidence.thermal_mode}, {"algorithm", text(run.algorithm)}, {"outer_iterations", c.outer_iterations},
         {"outer_temperature_tolerance_K", c.outer_temperature_tolerance}, {"outer_relaxation", c.outer_relaxation},
         {"main", thermal_recipe(run, view.settings.last, false)},
         {"fine", thermal_recipe(run, view.settings.last, true)}, {"refinement_eligible", bool(raw.have_fine)},
         {"extrapolated_duty", bool(raw.fine_extrapolated)}, {"duty_unit", "W/m"}});
}
Report effective_settings(const SavedVolume& saved, const VolumeResultView& result,
                          const VolumeExecution& view) {
    const auto& p=*saved.input;
    const auto& c=result.resolved;
    const auto& run=view.execution;
    Object active;
    for (size_t i=0; i<2; ++i) {
        const auto& side=p.sides[i];
        active.emplace(sides[i], side_settings(result.evidence.active_fluids[i], result.evidence.executed_sides[i].fluid,
            side.permeability_scale, side.forchheimer_scale,
            nusselt(side.fluid,p.topology,side.sco2_nusselt_multiplier,saved.sco2_nu)));
    }
    const auto& raw=result.raw;
    auto main=thermal_recipe(run, view.settings.last, false);
    const bool coupled_3d = run.model_h.count && run.model_h.records[run.model_h.count-1].coupled_newton;
    if (raw.outer_count && p.shape[2]>1 && (raw.thermal_mode==0 || run.model_h.count)) {
        if (coupled_3d) {
            auto& settings=std::get<Object>(main.value);
            const auto& last_call = run.model_h.records[run.model_h.count - 1];
            settings.emplace("total_krylov_steps", last_call.total_krylov_steps);
            settings.emplace("max_step_krylov_steps", last_call.max_step_krylov_steps);
            settings.emplace("factorizations", last_call.factorizations);
            settings.emplace("max_step_true_residual", last_call.max_step_true_residual);
            settings.emplace("linear_steps", linear_steps_list(last_call.linear_steps, last_call.linear_step_count));
        } else {
            const auto recorded=run.model_h.count ? run.model_h.records[run.model_h.count-1].total_iteration_budget : 0;
            const auto controls=tpmshx::detail::volume_thermal_controls(c.thermal_iterations,recorded,c.thermal_relaxation);
            if (!run.model_h.count) {
                // Staggered temperature has no model-h iteration record.
                main=Object{{"algorithm", text(run.algorithm)}, {"max_iterations", controls.max_iterations},
                    {"chunk_iterations", controls.chunk_iterations}, {"q_relative_tolerance", controls.q_relative_tolerance}};
            }
            auto& settings=std::get<Object>(main.value);
            settings.emplace("relaxation", controls.alpha_a);
            if (controls.alpha_solid!=controls.alpha_a) settings.emplace("solid_relaxation", controls.alpha_solid);
        }
    }
    constexpr const char* envelopes[]{"raise", "warn", "off"};
    Object startup{{"used", bool(raw.outer_count && raw.outer[0].startup_total_iterations)}};
    if (raw.outer_count && raw.outer[0].startup_total_iterations && run.model_h.count) {
        startup.emplace("first_call_iteration_cap", run.model_h.records[0].max_iterations);
        if (coupled_3d) startup.emplace("step_limit_min", 1. / 4096.);
    }
    return numerical("full_3d", full_models(saved.models),
        {{"sides", std::move(active)}, {"df_mode", saved.df_mode ? "experimental" : "cfd_smooth"},
         {"solve_B", bool(p.solve_b)}, {"f2", f2(c.simple.convergence)}, {"initial_iterations", c.initial_simple_iterations},
         {"warm_iterations", c.warm_simple_iterations}, {"simple_velocity_relaxation", c.simple.alpha_velocity},
         {"pressure_relaxation", c.simple.alpha_pressure}, {"density_relaxation", c.simple.alpha_density},
         {"pressure_shooting", bool(c.pressure_shooting)}, {"adaptive_pressure_tolerance", bool(c.simple.adaptive_pressure_tolerance)},
         {"envelope_mode", envelopes[c.envelope_mode]},
         {"sco2_local_pressure_A", bool(c.sco2_local_pressure_a)}, {"coarse_bootstrap", bool(c.coarse_bootstrap)},
         {"coarse_iterations", c.coarse_iterations}, {"strict_mass_balance", bool(c.strict_mass_balance)}},
        {{"method", result.evidence.thermal_mode}, {"algorithm", text(run.algorithm)}, {"variable_rho_cp", bool(c.variable_rho_cp)},
         {"conservative", bool(c.conservative)}, {"force_cell_centered", bool(c.force_cell_centered)},
         {"refined_port_energy", bool(c.refined_port_energy)}, {"red_black", bool(run.red_black)},
         {"outer_iterations", c.max_outer}, {"outer_temperature_tolerance_K", c.outer_temperature_tolerance},
         {"main", std::move(main)}, {"water_startup", std::move(startup)},
         {"post_flow_after_last_thermal", bool(raw.post_after_last_thermal)}, {"duty_unit", "W"}});
}

Report quick_models(const SavedQuickCase& input) {
    constexpr const char* fluid_names[]{"air", "water", "sco2"};
    if (input.models.size() != 3)
        throw std::invalid_argument("quick-design model resources are incomplete");
    List refs;
    for (size_t i=0; i<3; ++i) {
        const std::string name=i ? "fluid" : "quick_design";
        const std::string version=i ? model_coefficients::fluid_version : model_coefficients::quick_design_version;
        const std::string fluid=i ? fluid_names[static_cast<unsigned>(input.sides[i-1].fluid)] : "";
        const auto& ref=input.models[i];
        if (!i && ref.name!=name) throw std::invalid_argument("quick-design model resources are incomplete");
        if (!i && ref.parameter_count) throw std::invalid_argument("quick-design closure takes no fixed parameters");
        if (i && (ref.name!=name || ref.parameter_count!=1 || ref.fluid!=fluid))
            throw std::invalid_argument("quick-design fluid resource disagrees with operating point");
        if (ref.version!=version) throw std::invalid_argument("unknown model resource: "+name+"@"+ref.version);
        Object row{{"name", name}, {"version", version}};
        if (i) {row.emplace("side", sides[i-1]); row.emplace("fluid", fluid);}
        refs.emplace_back(std::move(row));
    }
    return refs;
}
Report effective_settings(const SavedQuickCase& input, const QuickRun& result, Report models) {
    const auto& c=input.control;
    const size_t shape[]{input.grid.nx,input.grid.ny,input.grid.nz};
    const auto& raw=result.raw;
    List passes;
    for (size_t i = 0; i < raw.completed_passes; ++i) {
        const auto& pass = raw.passes[i].thermal;
        Object record{{"pass", i ? "mean" : "inlet"}, {"stop", static_cast<unsigned>(pass.stop)},
                      {"iterations", pass.iterations}};
        if (raw.used_coupled_temperature) {
            record.emplace("numeric_factorizations", pass.numeric_factorizations);
            record.emplace("krylov_iterations", pass.linear_iterations);
        }
        passes.emplace_back(std::move(record));
    }
    Object thermal{{"algorithm", result.algorithm}, {"shape", values(shape)},
         {"delegated_to_2d", shape[2]==1}, {"prop_model", input.property_mode},
         {"tol", input.tolerance}, {"chunk_iterations", raw.used_coupled_temperature ? size_t{1} : c.chunk_iterations},
         {"q_relative_tolerance", c.q_relative_tolerance}, {"max_iterations", c.max_iterations},
         {"warm_start", bool(c.warm_start)}, {"duty_unit", "W"}};
    if (raw.used_coupled_temperature) {
        thermal.emplace("initial_step_fraction", 1.);
        thermal.emplace("step_control", "halve_until_physical_energy_error_decreases");
        thermal.emplace("iteration_unit", "coupled_field_step");
    } else {
        thermal.emplace("relaxation", c.alpha);
    }
    auto report=numerical("quick_design", std::move(models),
        {{"pressure_model", "inlet_state_analytic_df"}, {"arrangement", input.arrangement},
         {"direction_B", input.arrangement=="cross" ? "+y" : "-x"}, {"topology", input.topology}},std::move(thermal));
    report.emplace("execution", Object{{"completed_passes", raw.completed_passes}, {"passes", std::move(passes)}, {"stop", static_cast<unsigned>(raw.stop)}});
    return report;
}

namespace {
Report coefficients(const double (&values)[5]) {
    return List(values, values + 5);
}
}
Report plane_balance(const tpmshx_model_h_result_v1& result, size_t cells, double area) {
    const auto& audit = result.plane;
    Object out{
        {"units", "W/m; kg/(s m)"},
        {"state", "raw final thermal return"},
        {"boundary_order", List{"-x", "+x", "-y", "+y"}},
        {"sou_A", true},
        {"sou_B", true},
        {"cell_count", cells},
        {"area_m2", area},
        {"solid_boundary_W_per_m", 0.0},
        {"solid_source_W_per_m", 0.0},
        {"solid_residual_sum_W_per_m", audit.solid_sum},
        {"solid_residual_max_abs_W_per_m", audit.solid_max},
        {"solid_residual_cellmax_rel", audit.solid_cell_ratio},
        {"equation_tolerance", 0.01},
        {"residual_sum_W_per_m", audit.residual_sum},
        {"telescoping_error_W_per_m", audit.telescoping_error},
        {"net_boundary_in_W_per_m", audit.net_boundary_in},
        {"D2_W_per_m", audit.denominator},
        {"energy_imbalance_rel", audit.energy_imbalance},
        {"solid_imbalance_rel", audit.solid_imbalance},
        {"physical_boundary_complete", bool(audit.boundary_complete)},
        {"finite", bool(audit.finite)},
        {"energy_ok", bool(audit.energy_ok)},
        {"solid_ok", bool(audit.solid_ok)},
        {"equations_ok", bool(audit.equations_ok)},
        {"passed", bool(audit.passed)},
        {"thermal_converged", result.stop == 0},
        {"thermal_iterations", result.iterations},
        {"thermal_residual_K", result.residual}};
    for (size_t i = 0; i < 2; ++i) {
        const auto& side = audit.sides[i];
        out.emplace(sides[i], Object{
            {"Q_advective_W_per_m", side.q_advective},
            {"inlet_conduction_W_per_m", side.inlet_conduction},
            {"exchange_W_per_m", side.exchange},
            {"source_W_per_m", 0.0},
            {"residual_sum_W_per_m", side.residual_sum},
            {"residual_max_abs_W_per_m", side.residual_max},
            {"linearized_residual_sum_W_per_m", side.linearized_sum},
            {"linearized_residual_max_abs_W_per_m", side.linearized_max},
            {"linearization_defect_sum_W_per_m", side.defect_sum},
            {"linearization_defect_max_abs_W_per_m", side.defect_max},
            {"mass_net_out_kg_s_per_m", side.mass_net},
            {"mass_local_max_abs_kg_s_per_m", side.mass_local_max},
            {"mass_in_kg_s_per_m", side.mass_in},
            {"mass_out_kg_s_per_m", side.mass_out},
            {"cp_coefficients", coefficients(side.cp_coefficients)},
            {"unknown_inflow_faces", side.unknown_inflow_faces},
            {"physical_boundary_complete", side.unknown_inflow_faces == 0},
            {"strict_normalization_W_per_m", side.normalization},
            {"residual_cellmax_rel", side.cell_ratio}});
    }
    return out;
}
Report volume_balance(const tpmshx_model_h_result_v1& result, size_t cells) {
    const auto& audit = result.volume;
    constexpr const char* names[]{"x-", "x+", "y-", "y+", "z-", "z+"};
    Object out, side_rows;
    for (size_t i = 0; i < 2; ++i) {
        const std::string label = sides[i];
        const auto& side = audit.sides[i];
        Object faces;
        for (size_t j = 0; j < 6; ++j) {
            const auto& face = side.boundaries[j];
            faces.emplace(names[j], Object{
                {"outward_mass_kg_s", face.mass_out},
                {"outward_model_h_W", face.enthalpy_out},
                {"non_inlet_inward_mass_kg_s", face.unknown_mass_in},
                {"unknown_inflow_count", face.unknown_inflow_count},
                {"inlet_reverse_outward_mass_kg_s", face.inlet_reverse_mass_out}});
        }
        side_rows.emplace(label, Object{
            {"faces", std::move(faces)},
            {"physical_boundary_complete", bool(side.boundary_complete)},
            {"model_cp_coefficients", coefficients(side.cp_coefficients)},
            {"temperature_range_K", List{side.temperature_min, side.temperature_max}},
            {"net_outward_mass_kg_s", side.mass_net},
            {"convective_inward_W", side.advective_in},
            {"inlet_diffusion_inward_W", side.diffusion_in},
            {"numerical_external_inward_W", side.numerical_external_in},
            {"physical_external_inward_W", side.boundary_complete ? Report(side.numerical_external_in) : Report()},
            {"fluid_solid_exchange_to_fluid_W", side.exchange},
            {"explicit_source_W", side.source},
            {"residual_sum_W", side.residual_sum},
            {"residual_max_abs_W", side.residual_max},
            {"strict_normalization_W", side.normalization}});
        out.emplace("eps_" + label + "_strict", side.global_ratio);
        out.emplace("eps_" + label + "_strict_cellmax", side.cell_ratio);
        out.emplace("Q_s" + label, side.exchange);
    }
    out.emplace("delegated_to_2d", false);
    out.emplace("model_h_balance", Object{
            {"reference_K", audit.sides[0].cp_coefficients[4]},
            {"cell_count", cells},
            {"full_volume_m3", audit.volume},
            {"mass_source", "completed SIMPLE raw faces before capacity balance/MAC"},
            {"thermal_state", "last returned temperatures; nonlinear model h and temperature SOU"},
            {"sides", std::move(side_rows)},
            {"physical_boundary_complete", bool(audit.boundary_complete)},
            {"numerical_external_inward_W", audit.numerical_external_in},
            {"physical_external_inward_W", audit.boundary_complete ? Report(audit.numerical_external_in) : Report()},
            {"explicit_source_W", audit.explicit_source},
            {"solid_external_diffusion_W", 0.0},
            {"solid_residual_sum_W", audit.solid_sum},
            {"solid_residual_max_abs_W", audit.solid_max},
            {"full_residual_sum_W", audit.full_residual_sum},
            {"telescoping_error_W", audit.telescoping_error},
            {"qualification", "No physical acceptance inferred. Non-inlet inflow uses numerical self-extrapolation; its external h is unspecified."}});
    return out;
}
}
