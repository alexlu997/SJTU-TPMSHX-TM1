#include "result_stage_internal.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace tpmshx::result::stage {
using namespace detail;

namespace {
std::pair<Truth, Object> assess_range(const RangeSample& sample) {
    if (!sample.captured_is_bool) throw std::invalid_argument("range evidence requires an explicit capture flag");
    auto row = sample.captured_record;
    row.insert_or_assign("source", strings(sample.source));
    row.insert_or_assign("side", sample.side);
    row.insert_or_assign("quantity", sample.quantity);
    row.insert_or_assign("captured", sample.captured);
    if (!sample.captured) {
        row.insert_or_assign("status", "unavailable"); row.insert_or_assign("within_limit", Report());
        return {std::nullopt, std::move(row)};
    }
    row.insert_or_assign("bounds", List{sample.bounds[0], sample.bounds[1]});
    row.insert_or_assign("shape", sizes(sample.shape));
    for (const auto& value : std::array<std::pair<std::string, std::size_t>, 4>{{{"size", sample.size}, {"low", sample.low}, {"high", sample.high}, {"nonfinite", sample.nonfinite}}})
        row.insert_or_assign(value.first, static_cast<std::int64_t>(value.second));
    if (!row.count("minimum")) row.emplace("minimum", sample.minimum ? Report(List{*sample.minimum, List{}}) : Report());
    if (!row.count("maximum")) row.emplace("maximum", sample.maximum ? Report(List{*sample.maximum, List{}}) : Report());
    const auto bounds = checks::source_bounds(sample.bounds[0], sample.bounds[1]);
    std::size_t product = 1;
    for (const auto n : sample.shape) {
        if (n && product > std::numeric_limits<std::size_t>::max() / n)
            throw std::invalid_argument("range evidence has inconsistent sample counts");
        product *= n;
    }
    if (!sample.size || sample.size != product || sample.low > sample.size || sample.high > sample.size || sample.nonfinite > sample.size)
        throw std::invalid_argument("range evidence has inconsistent sample counts");
    if (sample.constraint != "parameter" && sample.constraint != "hard_bounds")
        throw std::invalid_argument("unsupported range constraint");
    const bool hard = sample.constraint == "hard_bounds";
    row.insert_or_assign("allowed_bounds", List{hard ? sample.bounds[0] : bounds.lower, hard ? sample.bounds[1] : bounds.upper});
    row.insert_or_assign("allowance_fraction", hard ? Report(0.0) : bounds.positive ? Report(bounds.allowance_fraction) : Report());
    Truth passed;
    if (sample.nonfinite || !sample.minimum || !sample.maximum) {
        row.insert_or_assign("status", "invalid");
        row.insert_or_assign("reason", "sample contains nonfinite values");
        passed = false;
    } else {
        const auto decision = checks::range_values(sample.bounds[0], sample.bounds[1], *sample.minimum, *sample.maximum, hard);
        if (decision.numerical_case == TPMSHX_RESULT_WITHIN_ORIGINAL) {
            row.insert_or_assign("status", "within_original");
            row.insert_or_assign("relative_extrapolation", decision.relative_extrapolation);
            passed = true;
        } else if (decision.numerical_case == TPMSHX_RESULT_DOMAIN_RULE_REQUIRED) {
            row.insert_or_assign("status", "domain_rule_required");
            row.insert_or_assign("reason", "relative extrapolation is undefined for zero or signed source bounds");
        } else {
            passed = decision.numerical_case == TPMSHX_RESULT_WITHIN_MARGIN;
            row.insert_or_assign("status", *passed ? "within_margin" : "outside_limit");
            row.insert_or_assign("relative_extrapolation", decision.relative_present ? Report(decision.relative_extrapolation) : Report());
        }
    }
    row.insert_or_assign("within_limit", Report(passed));
    return {passed, std::move(row)};
}

using Gates = std::vector<std::pair<std::string, Truth>>;
List gate_report(const Gates& values) {
    List out;
    for (const auto& gate : values) out.emplace_back(List{gate.first, Report(gate.second)});
    return out;
}
Truth gate_passed(const Gates& gates) {
    std::vector<Truth> values;
    for (const auto& gate : gates) values.push_back(gate.second);
    return all_known(values);
}
Gates energy_gates(const ResultEvidence& result) {
    const auto& mode = need(result.thermal_mode, "thermal_mode");
    if (mode == "true_h" || mode == "conservative_energy") {
        record(result, "metadata.diagnostics");
        const auto& certificate = need(result.true_h_certificate, "true_h_balance");
        const auto& clips = need(certificate.clip_counts, "total");
        Gates gates{{"true-h thermal solve converged", certificate.converged.is_true()},
            {"true-h enthalpy remains unclipped", clips.shape == std::vector<std::size_t>{2} && checks::array_checks(clips.array()).all_zero}};
        for (std::size_t i = 0; i < 2; ++i) {
            const std::string name = i ? "equation" : "coupled";
            gates.emplace_back("true-h " + name + " energy balance",
                checks::qualify_true_h_energy_ratio(need(certificate.ratios[i], "ratio"), need(certificate.tolerances[i], name + "_energy_tol")));
        }
        return gates;
    }
    if (mode == "temperature") {
        if (result.temperature_transport != "model_enthalpy_temperature_v1")
            throw Unsupported("capacity-temperature has no common energy certificate");
        record(result, "metadata.diagnostics");
        record(result, "metadata.diagnostics.convergence_detail");
        return {{"native strict integral-enthalpy thermal gate", entry(result.convergence_gates, "ltne_ok").is_true()}};
    }
    if (mode != "model_h") throw Unsupported("thermal route has no common energy certificate");
    if (need(result.metadata_dimension, "dimension") == 2) {
        record(result, "metadata.diagnostics");
        if (result.model_certificate_error) throw Missing(*result.model_certificate_error, false);
        if (result.model_certificates.empty() && !result.model_certificates_recorded) throw Missing("model_h_balance");
        Gates gates;
        auto levels = result.model_certificate_order;
        if (levels.empty()) for (const auto& row : result.model_certificates) levels.push_back(row.first);
        for (const auto& level : levels) {
            const auto found = result.model_certificates.find(level);
            if (found == result.model_certificates.end()) continue;
            const auto& certificate = found->second;
            gates.emplace_back("2D " + level + " native model-h certificate", certificate.passed_is_bool && certificate.passed == true);
            for (std::size_t side = 0; side < 2; ++side)
                gates.emplace_back("2D " + level + " " + side_name(side) + " physical boundary complete",
                                   certificate.sides[side].physical_boundary_complete_is_bool && certificate.sides[side].physical_boundary_complete == true);
        }
        if (result.model_certificates.size() != 2 || !result.model_certificates.count("main") || !result.model_certificates.count("fine"))
            throw std::invalid_argument("2D energy certificate requires main and fine thermal results");
        record(result, "metadata.diagnostics.convergence_detail");
        gates.emplace_back("2D native Richardson check", entry(result.convergence_gates, "richardson_ok").is_true());
        return gates;
    }
    record(result, "metadata.diagnostics");
    record(result, "metadata.parameters");
    const bool active_b = need(result.model_active_b, "fluid_B_cfg");
    const auto& b_coupling = entry(result.fields, "h_vB");
    std::array<std::optional<double>,4> ratios{};
    for (std::size_t i=0; i<ratios.size(); ++i)
        if (result.strict_ratios[i]) ratios[i]=*result.strict_ratios[i];
    const auto qa = need(result.source_power[0], "Q_sA"), qb = need(result.source_power[1], "Q_sB");
    const auto recorded=result.model_certificates.find("main");
    std::function<bool()> complete;
    if (recorded!=result.model_certificates.end()) complete=[&] {
        const auto& ledger=recorded->second;
        return ledger.physical_boundary_complete_is_bool && ledger.physical_boundary_complete==true;
    };
    const auto certificate=checks::phase2a(active_b,ratios,qa,qb,
        [&] { return checks::array_checks(b_coupling.array()).all_zero!=0; },complete);
    Gates gates;
    for (std::size_t i=0; i<certificate.gate_count; ++i)
        gates.emplace_back(certificate.gates[i].label,certificate.gates[i].passed!=0);
    return gates;
}

std::string full_version(const std::string& name) {
    if (starts_with(name, "dP_") || starts_with(name, "P_out_")) return "pressure_face_v1";
    if (name == "Q" || starts_with(name, "Q_") || starts_with(name, "T_out_") || starts_with(name, "mass_flow_") || name == "energy_imbalance_rel")
        return "native_boundary_v1";
    return "three_module_v1";
}
std::string description(const std::string& name) {
    if (name == "Q") return "Absolute A-side heat loss from the native main thermal boundary state; no side selection or extrapolation.";
    if (name == "Q_A" || name == "Q_B") return "Signed " + side_name(name == "Q_B" ? 1 : 0) + "-side heat loss from the native main thermal boundary state; heat loss is positive.";
    if (starts_with(name, "Q_richardson_")) return side_name(ends_with(name, "_B") ? 1 : 0) + "-side Richardson extrapolation of absolute coarse/fine duties; separate from main-grid Q.";
    if (starts_with(name, "T_out_")) return "Raw main thermal outlet temperature weighted by positive outward native mass flux.";
    if (starts_with(name, "mass_flow_")) return "Total inward signed boundary mass from the main thermal input state.";
    if (name == "energy_imbalance_rel") return "Absolute sum of native signed A/B duties divided by their maximum absolute value.";
    if (starts_with(name, "dP_")) return "Geometric-area-weighted inlet minus outlet pressure, extrapolated to physical port faces from the final SIMPLE field.";
    if (starts_with(name, "P_out_")) return "Absolute pressure at the physical outlet face, weighted by geometric opening area.";
    return {};
}
struct Definition {std::string name, kind, unit;};
std::vector<Definition> definitions(const ResultEvidence& result) {
    const bool d3 = result.dimension == 3;
    const std::string power = d3 ? "W" : "W/m", flow = d3 ? "kg/s" : "kg/(s m)";
    std::vector<Definition> out{{"Q", "Q", power}, {"dP_A", "dP", "Pa"}, {"dP_B", "dP", "Pa"},
        {"T_out_A", "T_out", "K"}, {"T_out_B", "T_out", "K"},
        {"mass_flow_A", "mass_flow", flow}, {"mass_flow_B", "mass_flow", flow},
        {"mass_imbalance_rel_A", "mass_imbalance_rel", "1"}, {"mass_imbalance_rel_B", "mass_imbalance_rel", "1"},
        {"energy_imbalance_rel", "energy_imbalance_rel", "1"}, {"mass", "mass", d3 ? "kg" : "kg/m"}};
    if (result.mode == "quick_design") {
        out.push_back({"Q_cold", "Q", "W"}); out.push_back({"Re_A", "Re", "1"}); out.push_back({"Re_B", "Re", "1"});
    } else {
        out.push_back({"Q_A", "Q_A", power}); out.push_back({"Q_B", "Q_B", power});
        out.push_back({"P_out_A", "P_out", "Pa"}); out.push_back({"P_out_B", "P_out", "Pa"});
        if (!d3) {out.push_back({"Q_richardson_A", "Q_richardson_A", power}); out.push_back({"Q_richardson_B", "Q_richardson_B", power});}
    }
    return out;
}
std::string python_repr(const std::string& value) {
    const char quote = value.find('\'') != std::string::npos && value.find('"') == std::string::npos ? '"' : '\'';
    std::string out(1, quote);
    for (char c : value) {
        if (c == quote || c == '\\') out += '\\';
        if (c == '\n') out += "\\n"; else if (c == '\r') out += "\\r"; else if (c == '\t') out += "\\t"; else out += c;
    }
    return out + quote;
}
std::string spec_repr(const MetricSpec& value) {
    return "MetricSpec(name=" + python_repr(value.name) + ", unit=" + python_repr(value.unit) + ", definition_version=" +
        python_repr(value.definition_version) + ", description=" + python_repr(value.description) + ")";
}
}  // namespace

Applicability evaluate_applicability(const ResultEvidence& result, const HostControl* host) {
    HostScope host_scope(host);
    Applicability out;
    if (!result.applicability) {
        out.status = "unavailable";
        out.details.emplace("reason", "original-bound and final-state evidence was not recorded");
        return out;
    }
    const auto& evidence = *result.applicability;
    if (evidence.version != "applicability_evidence_v1") throw std::invalid_argument("unsupported applicability evidence version");
    Object checks_record;
    std::vector<Truth> values;
    for (const auto& group : {"inlet", "final"}) {
        List rows;
        for (const auto& sample : entry(evidence.groups, group)) {
            auto row = assess_range(sample);
            values.push_back(row.first); rows.emplace_back(std::move(row.second));
        }
        checks_record.emplace(group, std::move(rows));
    }
    List missing;
    for (const auto& required : evidence.required) {
        const auto& group = entry(evidence.groups, required.group);
        if (std::none_of(group.begin(), group.end(), [&](const auto& sample) {
            return sample.captured && sample.side == required.side && sample.source == required.source;
        })) missing.emplace_back(Object{{"group", required.group}, {"side", required.side}, {"source", strings(required.source)}});
    }
    if (!evidence.inlet_recorded) missing.emplace_back(Object{{"group", "inlet"}, {"reason", "prepared source evidence was not recorded"}});
    if (!missing.empty()) values.push_back(std::nullopt);
    out.within_limits = all_known(values);
    out.status = out.within_limits == false ? "outside_limits" : out.within_limits == true ? "within_limits" : "unverified";
    out.details = {{"checks", checks_record}, {"missing", missing},
        {"policy", "positive original [L,U] permits [0.9L,1.1U]; hard bounds remain fixed"}, {"scope_notes", evidence.scope_notes}};
    return out;
}

Qualification evaluate_qualification(const ResultEvidence& result, const std::map<std::string, MetricValue>& metrics_values, const HostControl* host) {
    HostScope host_scope(host);
    if (result.qualification_error) (void)*result.qualification_error;
    Qualification out;
    out.source_result_id = result.result_id;
    const Truth completed = result.execution ? Truth(*result.execution == "completed") : Truth{};
    out.execution = verdict(completed, "run_status.execution", {{"state", nullable(result.execution)}});
    Object gates, raw_fields, pressure_states;
    std::vector<Truth> raw_values;
    for (const auto* name : checks::saved_gate_names) {
        const auto found = result.convergence_gates.find(name);
        if (found != result.convergence_gates.end()) {
            gates.emplace(name, found->second.recorded);
        }
    }
    auto field_names = result.field_order;
    if (field_names.empty()) for (const auto& field : result.fields) field_names.push_back(field.first);
    for (const auto& name : field_names)
        if (!ends_with(name, "_display")) raw_fields.emplace(name, checks::array_checks(result.fields.at(name).array()).all_finite != 0);
    for (const auto& name : {"Ta", "Tb", "Ts"}) if (!raw_fields.count(name)) raw_fields.emplace(name, Report());
    if (result.fine && !result.fine->empty_record) {
        for (const auto& name : {"Ta", "Tb", "Ts"}) {
            const auto found = result.fine->fields.find(name);
            raw_fields.emplace(std::string("fine.") + name, found == result.fine->fields.end() ? Report() : Report(checks::array_checks(found->second.array()).all_finite != 0));
        }
    }
    for (const auto& field : raw_fields)
        raw_values.push_back(std::holds_alternative<bool>(field.second.value) ? Truth(std::get<bool>(field.second.value)) : Truth{});
    Truth convergence_passed = true;
    const auto consume = [&](const TruthEvidence& value) {
        if (convergence_passed == false) return;
        const auto checked = value.qualified();
        if (checked != true) convergence_passed = checked;
    };
    consume(result.converged);
    const auto raw_passed = all_known(raw_values);
    consume(raw_passed ? TruthEvidence(*raw_passed) : TruthEvidence{});
    for (const auto& gate : gates) {
        const auto& value = result.convergence_gates.at(gate.first);
        if (value.value) consume(value);
    }
    for (std::size_t side = 0; side < 2; ++side) if (result.pressure[side]) {
        const auto found = result.field_metadata.find("P_report_" + side_name(side));
        pressure_states.emplace(side_name(side), found == result.field_metadata.end() ? Report() : nullable(found->second.state));
    }
    out.convergence = verdict(convergence_passed, "run_status.converged, metadata.diagnostics.convergence_detail and raw fields",
        {{"gates", gates}, {"raw_fields", raw_fields}, {"thermal_state", nullable(result.thermal_state)}, {"pressure_states", pressure_states}});
    const bool full_compute = result.mode == "full";
    const std::map<std::string, ExecutionSide> empty_sides;
    const bool full_execution = result.execution_version == "full_execution_v1";
    const auto& sides = full_execution ? result.executed_sides : empty_sides;
    out.physical = verdict({}, "boundary_fluxes and metadata.diagnostics", {{"checks", List{}}});
    if (full_compute) {
        try {
            const auto physical = evaluate_physical_balance(result, host);
            Gates checks_list;
            std::vector<std::string> stages{"energy"};
            if (physical.physical_dimension == 2 && (result.thermal_mode == "model_h" || result.thermal_mode == "temperature")) stages.push_back("fine_energy");
            for (const auto& stage : stages) {
                const auto found = physical.details.find(stage);
                const Object empty;
                const auto& row = found == physical.details.end() ? empty : std::get<Object>(found->second.value);
                const bool available = row.count("status") && std::get<std::string>(row.at("status").value) == "available";
                checks_list.emplace_back(stage + " ledger available", available ? Truth(true) : Truth{});
                if (available) {
                    const auto& complete = row.at("physical_boundary_complete").value;
                    checks_list.emplace_back(stage + " physical boundary complete", std::holds_alternative<bool>(complete) ? Truth(std::get<bool>(complete)) : Truth{});
                }
            }
            const auto& mass = std::get<Object>(physical.details.at("mass").value);
            for (std::size_t side = 0; side < 2; ++side) {
                const auto found = sides.find(side_name(side));
                if (!result.pressure[side] && full_execution && result.execution_sides_access_error)
                    (void)*result.execution_sides_access_error;
                if (result.pressure[side] || (found != sides.end() && found->second.solved.is_true())) {
                    const auto& row = std::get<Object>(mass.at(side_name(side)).value);
                    checks_list.emplace_back(side_name(side) + " thermal mass faces available",
                        std::get<std::string>(row.at("status").value) == "available" ? Truth(true) : Truth{});
                }
            }
            try {
                const auto route = energy_gates(result);
                checks_list.insert(checks_list.end(), route.begin(), route.end());
            } catch (const NumericError& error) {
                if (error.cause != key_error && error.cause != TPMSHX_RESULT_TYPE_ERROR && error.cause != not_implemented) throw;
                checks_list.emplace_back("route energy certificate unavailable", Truth{});
                out.physical.details.emplace("reason", error.what());
            }
            out.physical.details.insert_or_assign("checks", gate_report(checks_list));
            out.physical.details.emplace("balance", report(physical));
            out.physical.passed = gate_passed(checks_list);
            out.physical.status = verdict(out.physical.passed, "").status;
        } catch (const NumericError& error) {
            if (error.cause == key_error || error.cause == TPMSHX_RESULT_TYPE_ERROR)
                out.physical.details.emplace("reason", error.what());
            else if (error.cause == TPMSHX_RESULT_VALUE_ERROR || error.cause == TPMSHX_RESULT_INDEX_ERROR)
                out.physical = verdict(false, out.physical.source, {{"checks", List{}}, {"reason", error.what()}});
            else throw;
        }
        catch (const std::invalid_argument& error) {out.physical = verdict(false, out.physical.source, {{"checks", List{}}, {"reason", error.what()}});}
        catch (const std::out_of_range& error) {out.physical = verdict(false, out.physical.source, {{"checks", List{}}, {"reason", error.what()}});}
    } else out.physical.details.emplace("reason", "Quick Design does not provide a full physical solve");
    try {
        const auto application = evaluate_applicability(result, host);
        List checks_list;
        const auto found = application.details.find("checks");
        if (found != application.details.end()) {
            const auto& groups = std::get<Object>(found->second.value);
            for (const auto& group : {"inlet", "final"}) {
                for (const auto& input : std::get<List>(groups.at(group).value)) {
                    const auto& row = std::get<Object>(input.value);
                    checks_list.emplace_back(Object{{"group", group}, {"side", row.at("side")}, {"source", row.at("source")},
                        {"quantity", row.at("quantity")}, {"status", row.at("status")}, {"passed", row.at("within_limit")}});
                }
            }
        }
        out.applicability = verdict(application.within_limits, "metadata.applicability_evidence",
            {{"definition", application.definition}, {"state", application.status},
            {"missing", application.details.count("missing") ? application.details.at("missing") : Report(List{})},
            {"scope_notes", application.details.count("scope_notes") ? application.details.at("scope_notes") : Report(List{})},
            {"checks", checks_list}});
    } catch (const NumericError& error) {
        if (error.cause != key_error && error.cause != TPMSHX_RESULT_TYPE_ERROR &&
            error.cause != TPMSHX_RESULT_VALUE_ERROR && error.cause != TPMSHX_RESULT_INDEX_ERROR) throw;
        out.applicability = verdict(false, "metadata.applicability_evidence", {{"reason", error.what()}});
    } catch (const std::invalid_argument& error) {
        out.applicability = verdict(false, "metadata.applicability_evidence", {{"reason", error.what()}});
    } catch (const std::out_of_range& error) {
        out.applicability = verdict(false, "metadata.applicability_evidence", {{"reason", error.what()}});
    }
    Object statuses;
    std::vector<Truth> availability;
    for (const auto& name : {"Q", "Q_B", "dP_A", "dP_B", "T_out_A", "T_out_B"}) {
        const auto found = metrics_values.find(name);
        const auto status = found == metrics_values.end() ? "not_evaluated" : found->second.status;
        statuses.emplace(name, status);
        availability.push_back(status == "not_evaluated" ? Truth{} : Truth(status == "available"));
    }
    const auto available = all_known(availability);
    out.metrics = verdict(available, "PerformanceResult.metrics", {{"required", statuses}});
    if (full_execution && result.execution_sides_error) (void)*result.execution_sides_error;
    const bool recorded = sides.size() == 2 && sides.count("A") && sides.count("B") &&
        std::all_of(sides.begin(), sides.end(), [](const auto& row){return row.second.fluid && !row.second.fluid->empty() && row.second.solved.is_bool;});
    Truth scope = recorded ? Truth(true) : Truth{};
    std::string scope_reason = recorded ? "" : "executed side models were not fully recorded";
    const bool sco2 = std::any_of(sides.begin(), sides.end(), [](const auto& row){return row.second.fluid == "sco2" && row.second.solved.value == true;});
    if (sco2) {scope.reset(); scope_reason = "sCO2 joint P/T/Pr and wall heating or cooling qualification remains unverified";}
    out.model_scope = verdict(scope, "metadata.execution_record.sides", {{"reason", scope_reason}});
    const std::vector<std::pair<std::string, Truth>> requirements{{"execution", completed}, {"convergence", out.convergence.passed},
        {"physical", out.physical.passed}, {"applicability", out.applicability.passed}, {"metrics", available},
        {"model_scope", scope}, {"full_solve", full_compute ? Truth(true) : Truth{}}};
    Object design_requirements, optimization_requirements;
    List reasons, optimization_reasons, deferred;
    std::vector<Truth> design_values, optimization_values;
    for (const auto& requirement : requirements) {
        design_requirements.emplace(requirement.first, Report(requirement.second));
        design_values.push_back(requirement.second);
        if (requirement.second != true) reasons.emplace_back(requirement.first);
        if (recorded && sco2 && requirement.first == "model_scope") {deferred.emplace_back(requirement.first); continue;}
        optimization_requirements.emplace(requirement.first, Report(requirement.second));
        optimization_values.push_back(requirement.second);
        if (requirement.second != true) optimization_reasons.emplace_back(requirement.first);
    }
    const bool has_transfer = !result.transfer_flags.empty();
    const bool has_speed_extrap = !result.speed_extrapolation_flags.empty();
    if (has_transfer) {
        optimization_values.push_back(false);
        optimization_reasons.emplace_back("calibration_transfer");
    }
    if (has_speed_extrap) {
        optimization_values.push_back(false);
        optimization_reasons.emplace_back("speed_extrapolation");
    }
    Object optimization_details{{"requirements", optimization_requirements}, {"reasons", optimization_reasons}, {"deferred", deferred}};
    if (has_transfer) {
        List flags_list;
        for (const auto& flag : result.transfer_flags) flags_list.emplace_back(flag);
        optimization_details.emplace("transfer_flags", std::move(flags_list));
    }
    if (has_speed_extrap) {
        List flags_list;
        for (const auto& flag : result.speed_extrapolation_flags) flags_list.emplace_back(flag);
        optimization_details.emplace("speed_extrapolation_flags", std::move(flags_list));
    }
    out.optimization = verdict(all_known(optimization_values), "result_qualification_v1 required optimization gates",
        std::move(optimization_details));
    out.design_eligible = (has_transfer || has_speed_extrap) ? Truth(false) : all_known(design_values);
    if (has_transfer) {
        reasons.emplace_back("calibration_transfer");
    }
    if (has_speed_extrap) {
        reasons.emplace_back("speed_extrapolation");
    }
    out.design_status = out.design_eligible == true ? "eligible" : out.design_eligible == false ? "rejected" : "unverified";
    out.design_details = {{"requirements", design_requirements}, {"reasons", reasons},
        {"scope", "current recorded numerical and model gates; experimental and desktop acceptance remain separate"}};
    if (has_transfer) {
        List flags_list;
        for (const auto& flag : result.transfer_flags) flags_list.emplace_back(flag);
        out.design_details.emplace("transfer_flags", std::move(flags_list));
    }
    if (has_speed_extrap) {
        List flags_list;
        for (const auto& flag : result.speed_extrapolation_flags) flags_list.emplace_back(flag);
        out.design_details.emplace("speed_extrapolation_flags", std::move(flags_list));
    }
    return out;
}

Evaluation evaluate(const ResultEvidence& result, const std::optional<MetricSpec>& requested, const HostControl* host) {
    HostScope host_scope(host);
    declarations(result);
    if (result.dimension != 2 && result.dimension != 3) throw std::invalid_argument("postprocessing requires physical dimension 2 or 3");
    if (result.invalid_mode_repr) throw std::invalid_argument("unsupported postprocessing mode: " + *result.invalid_mode_repr);
    if (result.mode != "full" && result.mode != "quick_design") throw std::invalid_argument("unsupported postprocessing mode: " + python_repr(result.mode));
    Evaluation out;
    out.source_result_id = result.result_id;
    MetricEvaluation compute(result, out.diagnostics);
    for (const auto& definition : definitions(result)) {
        if (requested && requested->name != definition.kind && requested->name != definition.name) continue;
        const auto version = result.mode == "full" ? full_version(definition.name) : "three_module_v1";
        MetricValue value;
        value.spec = requested.value_or(MetricSpec{definition.kind, definition.unit, version, result.mode == "full" ? description(definition.name) : ""});
        try {
            if (value.spec.unit != definition.unit || value.spec.definition_version != version)
                throw Unsupported("unsupported requested definition: " + spec_repr(value.spec));
            const auto number = compute.get(definition.name);
            if (!std::isfinite(number)) throw std::invalid_argument("native evidence produced a non-finite metric");
            value.value = number;
        } catch (const Missing& error) {value.status = "insufficient_data"; value.reason = "missing or incomplete evidence: " + std::string(error.what());}
        catch (const Unsupported& error) {value.status = "unsupported"; value.reason = error.what();}
        catch (const NumericError& error) {
            if (error.cause == key_error || error.cause == TPMSHX_RESULT_TYPE_ERROR) {
                value.status = "insufficient_data";
                value.reason = "missing or incomplete evidence: " + std::string(error.what());
            } else if (error.cause == not_implemented) {
                value.status = "unsupported"; value.reason = error.what();
            } else if (error.cause == TPMSHX_RESULT_VALUE_ERROR || error.cause == TPMSHX_RESULT_INDEX_ERROR) {
                value.status = "invalid"; value.reason = error.what();
            } else throw;
        } catch (const std::invalid_argument& error) {value.status = "invalid"; value.reason = error.what();}
        catch (const std::out_of_range& error) {value.status = "invalid"; value.reason = error.what();}
        out.metric_order.push_back(definition.name);
        out.metrics.emplace(definition.name, std::move(value));
    }
    if (requested && out.metrics.empty()) {
        out.metric_order.push_back(requested->name);
        out.metrics.emplace(requested->name, MetricValue{{}, *requested, "unsupported", "unknown metric"});
    }
    out.qualification = evaluate_qualification(result, out.metrics, host);
    return out;
}

Report report(const Applicability& value) {
    Object out{{"definition", value.definition}, {"status", value.status}, {"within_limits", Report(value.within_limits)}};
    for (const auto& row : value.details) out.emplace(row.first, row.second);
    return out;
}
Report report(const PhysicalBalance& value) {
    Object out{{"definition", value.definition}, {"physical_dimension", value.physical_dimension}};
    for (const auto& row : value.details) out.emplace(row.first, row.second);
    return out;
}
Report report(const Qualification& value) {
    Object design{{"status", value.design_status}, {"eligible", Report(value.design_eligible)}};
    for (const auto& row : value.design_details) design.emplace(row.first, row.second);
    return Object{{"definition", value.definition}, {"source_result_id", value.source_result_id},
        {"execution", verdict_report(value.execution)}, {"convergence", verdict_report(value.convergence)},
        {"physical", verdict_report(value.physical)}, {"applicability", verdict_report(value.applicability)},
        {"metrics", verdict_report(value.metrics)}, {"model_scope", verdict_report(value.model_scope)},
        {"optimization", verdict_report(value.optimization)}, {"design", design}};
}
Report report(const Evaluation& value) {
    Object metrics_record;
    for (const auto& item : value.metrics) {
        const auto& metric = item.second;
        metrics_record.emplace(item.first, Object{{"value", metric.value ? Report(*metric.value) : Report()},
            {"spec", Object{{"name", metric.spec.name}, {"unit", metric.spec.unit}, {"definition_version", metric.spec.definition_version}, {"description", metric.spec.description}}},
            {"status", metric.status}, {"reason", metric.reason}});
    }
    return Object{{"source_result_id", value.source_result_id}, {"metrics", metrics_record}, {"qualification", report(value.qualification)}};
}
}  // namespace tpmshx::result::stage
