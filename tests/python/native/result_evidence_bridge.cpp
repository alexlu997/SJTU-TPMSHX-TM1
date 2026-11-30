#include "tpmshx/result_stage_c_api.h"
#include "tpmshx/result_stage.hpp"
#include <cstdio>

namespace {
using namespace tpmshx::result;
using namespace tpmshx::result::stage;

// The 2D capture tests read a live solver-owned evidence view.
struct Inputs {
    Recorded<std::string> string(const char* value) const {
        return value ? Recorded<std::string>(std::string(value)) : Recorded<std::string>();
    }
    std::string text(const char* value, const char* name) const {
        if (!value) throw std::invalid_argument(std::string("stage record requires ") + name);
        return value;
    }
    template<class T> Recorded<T> optional(const T* value) const {
        return value ? Recorded<T>(*value) : Recorded<T>();
    }
    Recorded<Tensor> scalar_array(const double* value) const {
        return value ? Recorded<Tensor>(Tensor(arithmetic::python_float(*value))) : Recorded<Tensor>();
    }
    Recorded<Tensor> array(const RawArray* value) const {
        return value ? Recorded<Tensor>(Tensor(arithmetic::copy(Array(*value)))) : Recorded<Tensor>();
    }
    std::vector<Tensor> arrays(const RawArray* values, std::size_t count) const {
        std::vector<Tensor> out;
        for (std::size_t i = 0; i < count; ++i) out.emplace_back(arithmetic::copy(Array(values[i])));
        return out;
    }
    Arrays named(const tpmshx_stage_named_array_v1* rows, std::size_t count) const {
        Arrays out;
        for (std::size_t i = 0; i < count; ++i) out.emplace(rows[i].name, arithmetic::copy(Array(rows[i].value)));
        return out;
    }
    std::vector<std::string> strings(const char* const* values, std::size_t count) const {
        std::vector<std::string> out;
        for (std::size_t i = 0; i < count; ++i) out.emplace_back(values[i]);
        return out;
    }
};
Truth truth(int value) {
    if ((value < -3 && value != -5) || value > 1) throw std::invalid_argument("invalid stage truth declaration");
    return value == -1 ? Truth{} : Truth(value == 1 || value == -2);
}
TruthEvidence declared_truth(int value) {
    TruthEvidence out;
    out.value = truth(value); out.is_bool = value == 0 || value == 1;
    out.equals_false = value == 0 || value == -3;
    if (out.is_bool) out.recorded = Report(*out.value);
    return out;
}
TruthEvidence gate_evidence(Inputs& input, const tpmshx_stage_gate_v1& gate) {
    auto out = declared_truth(gate.value);
    const auto number = input.optional(gate.recorded_number);
    const auto integer = input.optional(gate.recorded_integer);
    const auto text = input.string(gate.recorded_text);
    const int supplied = static_cast<int>(number.has_value()) + static_cast<int>(integer.has_value()) + static_cast<int>(text.has_value());
    if (out.is_bool || !out.value) {
        if (supplied) throw std::invalid_argument("boolean or unknown gate has a redundant recorded value");
        return out;
    }
    if (supplied != 1)
        throw std::invalid_argument("non-boolean gate requires its recorded numeric scalar or text");
    int expected;
    if (integer) {
        expected = *integer == 0 ? -3 : -2;
        out.recorded = Report(*integer);
    } else if (number) {
        expected = *number == 0.0 ? -3 : -2;
        out.recorded = Report(*number);
    } else {
        expected = text->empty() ? -5 : -2;
        out.recorded = Report(*text);
    }
    if (gate.value != expected) throw std::invalid_argument("gate truth declaration disagrees with its recorded value");
    return out;
}
bool boolean(int value) {
    const auto converted = truth(value);
    if (value < 0) throw std::invalid_argument("stage flag requires an explicit boolean");
    return *converted;
}
GridEvidence grid(Inputs& input, const tpmshx_stage_grid_v1& value) {
    GridEvidence out;
    for (std::size_t i = 0; i < 3; ++i) out.widths[i] = input.array(value.widths[i]);
    return out;
}
Recorded<PressureEvidence> pressure(Inputs& input, const tpmshx_stage_pressure_v1* value) {
    if (!value) return {};

    PressureEvidence out;
    out.pressure = input.array(value->pressure); out.grid = grid(input, value->grid);
    out.inlet_fraction = input.array(value->inlet_fraction); out.outlet_fraction = input.array(value->outlet_fraction);
    out.outlet_geom_fraction = input.array(value->outlet_geom_fraction);
    out.reference = input.optional(value->reference); out.inlet_absolute = input.optional(value->inlet_absolute);
    out.outlet_absolute = input.optional(value->outlet_absolute); out.unit = input.string(value->unit);
    return out;
}
Recorded<EnergyEvidence> energy(Inputs& input, const tpmshx_stage_energy_v1* value) {
    if (!value) return {};

    EnergyEvidence out;
    out.definition = input.string(value->definition); out.power_units = input.string(value->power_units);
    out.physical_dimension = value->physical_dimension;
    out.physical_boundary_complete = truth(value->physical_boundary_complete);
    out.physical_boundary_complete_is_bool = value->physical_boundary_complete >= -1;
    for (std::size_t i = 0; i < value->phase_count; ++i) {
        const auto& raw = value->phases[i]; EnergyPhaseEvidence phase;
        phase.solved = truth(raw.solved); phase.solved_is_bool = raw.solved >= -1; phase.residual = input.array(raw.residual);
        phase.advective_out = input.named(raw.advective_out, raw.advective_count);
        phase.diffusive_out = input.named(raw.diffusive_out, raw.diffusive_count);
        phase.source_integral = input.array(raw.source_integral);
        if (!out.phases.emplace(input.text(raw.name, "a phase name"), std::move(phase)).second)
            throw std::invalid_argument("duplicate stage energy phase");
    }
    out.prescribed_b_power = input.array(value->prescribed_b_power);
    return out;
}
ModelCertificate model(Inputs& input, const tpmshx_stage_model_certificate_v1& value) {
    ModelCertificate out;
    out.passed = truth(value.passed); out.physical_boundary_complete = truth(value.physical_boundary_complete);
    out.passed_is_bool = value.passed >= -1; out.physical_boundary_complete_is_bool = value.physical_boundary_complete >= -1;

    for (std::size_t i = 0; i < 2; ++i) {
        const auto& side = value.sides[i];
        out.sides[i].physical_boundary_complete = truth(side.physical_boundary_complete);
        out.sides[i].physical_boundary_complete_is_bool = side.physical_boundary_complete >= -1;
        out.sides[i].staggered_power = input.arrays(side.staggered_power, side.staggered_count);
        out.sides[i].boundary_power = input.named(side.boundary_power, side.boundary_count);
    }
    return out;
}
ThermalEvidence thermal(Inputs& input, const tpmshx_stage_thermal_v1& value) {
    ThermalEvidence out;
    for (std::size_t i = 0; i < 2; ++i) {
        out.mass[i] = input.arrays(value.mass[i], value.mass_count[i]);
        out.mass_recorded[i] = !out.mass[i].empty();
        out.report_direction[i] = input.optional(value.report_direction[i]);
    }
    out.energy = energy(input, value.energy); out.temperature = energy(input, value.temperature);
    if (value.model_h) {
        out.model_h = model(input, *value.model_h);
    }
    if (value.true_h) {
        const auto& raw = *value.true_h; TrueHEvidence record;
        record.energy_algorithm = input.string(raw.energy_algorithm);
        record.boundary_power_units = input.string(raw.boundary_power_units);
        record.energy_algorithm_version = input.optional(raw.energy_algorithm_version);
        record.physical_boundary_complete = raw.physical_boundary_complete == -4 ? Truth{} : truth(raw.physical_boundary_complete);
        record.physical_boundary_complete_recorded = raw.physical_boundary_complete != -4;
        record.physical_boundary_complete_is_bool = raw.physical_boundary_complete >= -1;
        record.energy_algorithm_version_is_int = !raw.invalid_version_type;
        for (std::size_t i = 0; i < 2; ++i) {
            record.enthalpy[i] = input.array(raw.enthalpy[i]); record.inlet_enthalpy[i] = input.optional(raw.inlet_enthalpy[i]);
            record.mass[i] = input.arrays(raw.mass[i], raw.mass_count[i]);
            record.boundary_power[i] = input.named(raw.boundary_power[i], raw.boundary_count[i]);
        }
        out.true_h = std::move(record);
    }
    return out;
}
std::vector<RangeSample> ranges(Inputs& input, const tpmshx_stage_range_sample_v1* values, std::size_t count) {
    std::vector<RangeSample> out;
    for (std::size_t i = 0; i < count; ++i) {
        const auto& raw = values[i]; RangeSample sample;
        sample.captured = truth(raw.captured).value_or(false); sample.captured_is_bool = raw.captured >= 0;
        sample.side = input.text(raw.side, "a range side"); sample.quantity = input.text(raw.quantity, "a range quantity");
        sample.source = input.strings(raw.source, raw.source_count);
        sample.constraint = input.string(raw.constraint).value_or("parameter");
        sample.bounds = {raw.bounds[0], raw.bounds[1]};
        if (raw.rank) sample.shape.assign(raw.shape, raw.shape + raw.rank);
        sample.size = raw.size; sample.low = raw.low; sample.high = raw.high; sample.nonfinite = raw.nonfinite;
        sample.minimum = input.optional(raw.minimum); sample.maximum = input.optional(raw.maximum);
        for (const auto& provenance : std::array<std::pair<const char*, const char*>, 5>{{
            {"stage", raw.stage}, {"layout", raw.layout}, {"unit", raw.unit}, {"reason", raw.reason}, {"constraint", raw.constraint}}}) {
            const auto text = input.string(provenance.second);
            if (text) sample.captured_record.emplace(provenance.first, *text);
        }
        for (const auto& extreme : std::array<std::pair<const char*, bool>, 2>{{{"minimum", false}, {"maximum", true}}}) {
            const auto number = extreme.second ? sample.maximum : sample.minimum;
            Report value;
            if (number) {
                const auto indices = extreme.second ? raw.maximum_index : raw.minimum_index;
                Report::List index;
                for (std::size_t axis = 0; axis < raw.rank; ++axis) index.emplace_back(static_cast<std::int64_t>(indices[axis]));
                value = Report::List{*number, std::move(index)};
            }
            if (sample.captured) sample.captured_record.emplace(extreme.first, std::move(value));
        }
        out.push_back(std::move(sample));
    }
    return out;
}
Recorded<ApplicabilityEvidence> applicability(Inputs& input, const tpmshx_stage_applicability_v1* value) {
    if (!value) return {};

    ApplicabilityEvidence out;
    out.version = input.text(value->version, "an applicability version");
    out.inlet_recorded = truth(value->inlet_recorded).value_or(false);
    out.groups.emplace("inlet", ranges(input, value->inlet, value->inlet_count));
    out.groups.emplace("final", ranges(input, value->final_state, value->final_count));
    for (std::size_t i = 0; i < value->required_count; ++i) {
        const auto& raw = value->required[i];
        out.required.push_back({input.text(raw.group, "a required range group"), input.text(raw.side, "a required range side"), input.strings(raw.source, raw.source_count)});
    }
    for (const auto& note : input.strings(value->scope_notes, value->scope_note_count)) out.scope_notes.emplace_back(note);
    return out;
}
ResultEvidence evidence(Inputs& input, const tpmshx_result_evidence_v1* value) {
    if (value->abi_version != TPMSHX_RESULT_STAGE_ABI_VERSION || value->struct_size != sizeof(*value))
        throw std::invalid_argument("unsupported result stage evidence ABI");
    ResultEvidence out;
    out.result_id = input.text(value->result_id, "a result ID"); out.dimension = value->dimension;
    out.metadata_dimension = input.optional(value->metadata_dimension);
    out.quantity_basis = input.string(value->quantity_basis); out.mass_unit = input.string(value->mass_unit);
    out.mode = input.string(value->mode).value_or("full");
    out.thermal_mode = input.string(value->thermal_mode); out.temperature_transport = input.string(value->temperature_transport);
    out.grid = grid(input, value->grid); out.fields = input.named(value->fields, value->field_count);
    for (std::size_t i = 0; i < value->field_count; ++i) out.field_order.push_back(value->fields[i].name);
    for (std::size_t i = 0; i < value->field_metadata_count; ++i) {
        const auto& row = value->field_metadata[i];
        if (!out.field_metadata.emplace(input.text(row.name, "a field name"), FieldDeclaration{input.text(row.unit, "a field unit"), input.string(row.state)}).second)
            throw std::invalid_argument("duplicate stage field declaration");
    }
    for (std::size_t i = 0; i < 2; ++i) out.pressure[i] = pressure(input, value->pressure[i]);
    out.thermal = thermal(input, value->thermal);
    if (value->fine) {
        FineEvidence fine; fine.empty_record = boolean(value->fine->empty_record);
        fine.grid = grid(input, value->fine->grid); fine.fields = input.named(value->fine->fields, value->fine->field_count);
        fine.thermal = thermal(input, value->fine->thermal); fine.epsilon = input.array(value->fine->epsilon);
        for (std::size_t i = 0; i < 2; ++i) {
            fine.rho_cp[i] = input.array(value->fine->rho_cp[i]); fine.inlet_fraction[i] = input.array(value->fine->inlet_fraction[i]);
            fine.outlet_fraction[i] = input.array(value->fine->outlet_fraction[i]);
        }
        out.fine = std::move(fine);
    }
    out.thermal_state = input.string(value->thermal_state); out.execution = input.string(value->execution);
    out.converged = declared_truth(value->converged);
    out.outer_index = input.optional(value->outer_index);
    for (std::size_t i = 0; i < value->convergence_gate_count; ++i) {
        const auto& gate = value->convergence_gates[i];
        if (!out.convergence_gates.emplace(input.text(gate.name, "a convergence gate name"), gate_evidence(input, gate)).second)
            throw std::invalid_argument("duplicate stage convergence gate");
    }
    if (value->true_h_certificate) {
        TrueHCertificate cert;
        cert.converged = declared_truth(value->true_h_certificate->converged);
            cert.clip_counts = input.array(value->true_h_certificate->clip_counts);
        for (std::size_t i = 0; i < 2; ++i) {
            cert.ratios[i] = input.optional(value->true_h_certificate->ratios[i]);
            cert.tolerances[i] = input.optional(value->true_h_certificate->tolerances[i]);
        }
        out.true_h_certificate = std::move(cert);
    }
    for (std::size_t i = 0; i < value->model_certificate_count; ++i) {
        const auto& row = value->model_certificates[i];
        out.model_certificate_order.push_back(input.text(row.level, "a model certificate level"));
        if (!out.model_certificates.emplace(input.text(row.level, "a model certificate level"), model(input, row.value)).second)
            throw std::invalid_argument("duplicate stage model certificate");
    }
    for (std::size_t i = 0; i < 4; ++i) out.strict_ratios[i] = input.optional(value->strict_ratios[i]);
    for (std::size_t i = 0; i < 2; ++i) out.source_power[i] = input.optional(value->source_power[i]);
    out.model_active_b = truth(value->model_active_b);
    out.richardson_extrapolated = truth(value->richardson_extrapolated);
    out.execution_version = input.string(value->execution_version);
    for (std::size_t i = 0; i < value->executed_side_count; ++i) {
        const auto& row = value->executed_sides[i];
        auto solved = declared_truth(row.solved);
        if (!out.executed_sides.emplace(input.text(row.side, "an executed side"), ExecutionSide{input.string(row.fluid), std::move(solved)}).second)
            throw std::invalid_argument("duplicate stage executed side");
    }
    out.applicability = applicability(input, value->applicability);
    for (std::size_t i = 0; i < 2; ++i) {
        out.active_fluids[i] = boolean(value->active_fluids[i]); out.direction[i] = input.optional(value->direction[i]);
        out.inlet_temperature[i] = input.scalar_array(value->inlet_temperature[i]);
        out.inlet_geom_fraction[i] = input.array(value->inlet_geom_fraction[i]);
        out.outlet_geom_fraction[i] = input.array(value->outlet_geom_fraction[i]); out.rho_cp[i] = input.array(value->rho_cp[i]);
        const auto& raw = value->quick[i]; auto& side = out.quick[i];
        side.inlet_temperature = input.optional(raw.inlet_temperature); side.mass_flow = input.optional(raw.mass_flow);
        side.cp = input.optional(raw.cp); side.rho = input.optional(raw.rho); side.velocity = input.optional(raw.velocity);
        side.viscosity = input.optional(raw.viscosity);
    }
    out.parameter_epsilon = input.array(value->parameter_epsilon); out.design_epsilon = input.array(value->design_epsilon);
    out.split_a = input.scalar_array(value->split_a); out.solid_density = input.scalar_array(value->solid_density);
    out.quick_model = input.string(value->quick_model); out.arrangement = input.string(value->arrangement);
    out.hydraulic_diameter = input.optional(value->hydraulic_diameter);
    out.absent_records = input.strings(value->absent_records, value->absent_record_count);
    out.model_certificate_error = input.string(value->model_certificate_error);
    return out;
}
}  // namespace

#if defined(_WIN32)
#define TEST_EXPORT __declspec(dllexport)
#else
#define TEST_EXPORT __attribute__((visibility("default")))
#endif
extern "C" TEST_EXPORT int tm1_test_evaluate_2d(const tpmshx_result_evidence_v1* view,
        void (*receive)(const char*), char* error, size_t capacity) {
    try {
        FloatingEnvironment environment;
        Inputs input;
        const auto report_text = json(report(evaluate(evidence(input, view))));
        receive(report_text.c_str());
        return 0;
    } catch (const std::exception& failure) {
        std::snprintf(error, capacity, "%s", failure.what());
        return 1;
    }
}
