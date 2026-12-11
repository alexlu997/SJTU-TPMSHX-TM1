#pragma once

#include <nanobind/stl/array.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "common/arrays.hpp"
#include "common/result_call.hpp"

namespace tpmshx::bindings {
namespace evidence {
using namespace result::stage;
using Row = nb::dict;

inline nb::object field(const Row& row, const char* name) { return row.get(name, nb::none()); }
inline Row mapping(nb::handle value) { return nb::cast<Row>(value); }
inline Row children(const Row& row, const char* name) { return row.contains(name) ? mapping(row[name]) : Row(); }
inline nb::iterable items(nb::handle value) { return nb::borrow<nb::iterable>(value); }

inline Truth truth(int value) { return value == -1 ? Truth{} : Truth(value == 1 || value == -2); }
inline TruthEvidence declared(int value) {
    TruthEvidence out;
    out.value = truth(value);
    out.is_bool = value == 0 || value == 1;
    out.equals_false = value == 0 || value == -3;
    if (out.is_bool) out.recorded = Report(*out.value);
    return out;
}

// Python has already observed each host value. A recorded error is raised only
// when the numerical stage reads the corresponding field.
struct Reader {
    nb::handle fault_type;
    bool fault(nb::handle value) const { return value.type().is(fault_type); }
    InputError error(nb::handle v) const {
        return {nb::cast<std::uint32_t>(v.attr("cause")), nb::cast<std::string>(v.attr("message")),
                nb::cast<std::uint64_t>(v.attr("token"))};
    }
    template<class T> Recorded<T> optional(nb::handle v) const {
        if (v.is_none()) return {};
        if (fault(v)) return Recorded<T>(error(v));
        return nb::cast<T>(v);
    }
    std::string required_text(nb::handle v, const char* label) const {
        const auto text = optional<std::string>(v);
        if (!text) throw std::invalid_argument(std::string("stage record requires ") + label);
        return *text;
    }
    template<class T> Recorded<T> get(const Row& row, const char* key) const { return optional<T>(field(row, key)); }
    template<class T> Recorded<T> record(const Row& row, const char* key, T (Reader::*convert)(const Row&) const) const {
        auto v = field(row, key);
        if (v.is_none()) return {};
        if (fault(v)) return Recorded<T>(error(v));
        return (this->*convert)(mapping(v));
    }
    Recorded<bool> flag(nb::handle v, bool& exact) const {
        if (fault(v)) { exact = true; return Recorded<bool>(error(v)); }
        const int value = nb::cast<int>(v);
        exact = value >= -1;
        return truth(value);
    }
    Tensor tensor(nb::handle v) const {
        if (fault(v)) {
            Tensor out;
            out.shape = nb::cast<std::vector<std::size_t>>(v.attr("shape"));
            out.input_error = error(v);
            return out;
        }
        const auto input = nb::cast<Input>(v, false);
        return r::arithmetic::copy(View(input));
    }
    Recorded<Tensor> array(nb::handle v) const {
        return v.is_none() ? Recorded<Tensor>() : Recorded<Tensor>(tensor(v));
    }
    Recorded<Tensor> array(const Row& row, const char* key) const { return array(field(row, key)); }
    std::vector<Tensor> arrays(nb::handle v) const {
        if (fault(v)) return {tensor(v)};
        std::vector<Tensor> out;
        for (auto item : items(v)) out.push_back(tensor(item));
        return out;
    }
    Arrays named(nb::handle v, std::vector<std::string>* order = nullptr) const {
        Arrays out;
        if (fault(v)) { out.input_error = error(v); return out; }
        for (const auto& [name, item] : mapping(v)) {
            auto key = nb::cast<std::string>(name);
            if (order) order->push_back(key);
            out.emplace(std::move(key), tensor(item));
        }
        return out;
    }
    GridEvidence grid(const Row& row) const {
        GridEvidence out;
        if (row.contains("grid"))
            for (std::size_t i = 0; i < 3; ++i) out.widths[i] = array(row["grid"][i]);
        return out;
    }
    PressureEvidence pressure(const Row& row) const {
        PressureEvidence out;
        out.grid = grid(row);
        out.pressure = array(row, "pressure");
        out.inlet_fraction = array(row, "inlet_fraction");
        out.outlet_fraction = array(row, "outlet_fraction");
        out.outlet_geom_fraction = array(row, "outlet_geom_fraction");
        out.reference = get<double>(row, "reference");
        out.inlet_absolute = get<double>(row, "inlet_absolute");
        out.outlet_absolute = get<double>(row, "outlet_absolute");
        out.unit = get<std::string>(row, "unit");
        return out;
    }
    EnergyEvidence energy(const Row& row) const {
        EnergyEvidence out;
        out.definition = get<std::string>(row, "definition");
        out.power_units = get<std::string>(row, "power_units");
        out.physical_dimension = get<int>(row, "physical_dimension");
        const int complete = nb::cast<int>(row["physical_boundary_complete"]);
        out.physical_boundary_complete = truth(complete);
        out.physical_boundary_complete_is_bool = complete >= -1;
        for (const auto& [name, item] : children(row, "phases")) {
            const Row p = mapping(item);
            EnergyPhaseEvidence phase;
            const int solved = nb::cast<int>(p["solved"]);
            phase.solved = truth(solved);
            phase.solved_is_bool = solved >= -1;
            phase.residual = array(p, "residual");
            phase.source_integral = array(p, "source_integral");
            phase.advective_out = named(p["advective_out"]);
            phase.diffusive_out = named(p["diffusive_out"]);
            out.phases.emplace(nb::cast<std::string>(name), std::move(phase));
        }
        out.prescribed_b_power = array(row, "prescribed_b_power");
        return out;
    }
    ModelCertificate model(const Row& row) const {
        ModelCertificate out;
        out.passed = flag(row["passed"], out.passed_is_bool);
        out.physical_boundary_complete = flag(row["physical_boundary_complete"], out.physical_boundary_complete_is_bool);
        for (std::size_t i = 0; i < 2; ++i) {
            const Row p = mapping(row["sides"][i]);
            auto& side = out.sides[i];
            side.physical_boundary_complete = flag(p["physical_boundary_complete"], side.physical_boundary_complete_is_bool);
            if (p.contains("staggered_power")) side.staggered_power = arrays(p["staggered_power"]);
            if (p.contains("boundary_power")) side.boundary_power = named(p["boundary_power"]);
        }
        return out;
    }
    TrueHEvidence true_h(const Row& row) const {
        TrueHEvidence out;
        out.energy_algorithm = get<std::string>(row, "energy_algorithm");
        out.boundary_power_units = get<std::string>(row, "boundary_power_units");
        out.energy_algorithm_version = get<int>(row, "energy_algorithm_version");
        out.energy_algorithm_version_is_int = nb::cast<bool>(row["version_is_int"]);
        const int complete = nb::cast<int>(row["physical_boundary_complete"]);
        out.physical_boundary_complete_recorded = complete != -4;
        out.physical_boundary_complete_is_bool = complete >= -1;
        out.physical_boundary_complete = complete == -4 ? Truth{} : truth(complete);
        for (std::size_t i = 0; i < 2; ++i) {
            const Row p = mapping(row["sides"][i]);
            out.enthalpy[i] = array(p, "enthalpy");
            out.inlet_enthalpy[i] = get<double>(p, "inlet_enthalpy");
            out.mass[i] = arrays(p["mass"]);
            out.boundary_power[i] = named(p["boundary_power"]);
        }
        return out;
    }
    ThermalEvidence thermal(const Row& row) const {
        ThermalEvidence out;
        out.energy = record(row, "energy", &Reader::energy);
        out.temperature = record(row, "temperature", &Reader::energy);
        out.true_h = record(row, "true_h", &Reader::true_h);
        out.model_h = record(row, "model_h", &Reader::model);
        for (std::size_t i = 0; i < 2; ++i) {
            const Row p = mapping(row["sides"][i]);
            out.mass[i] = arrays(p["mass"]);
            out.mass_recorded[i] = nb::cast<bool>(p["mass_recorded"]);
            out.mass_none[i] = nb::cast<bool>(p["mass_none"]);
            out.report_direction[i] = get<int>(p, "direction");
        }
        return out;
    }
    FineEvidence fine(const Row& row) const {
        FineEvidence out;
        out.empty_record = nb::cast<bool>(row["empty_record"]);
        out.grid = grid(row);
        out.thermal = thermal(mapping(row["thermal"]));
        out.fields = named(row["fields"]);
        out.epsilon = array(row, "epsilon");
        for (std::size_t i = 0; i < 2; ++i) {
            const Row p = mapping(row["sides"][i]);
            out.rho_cp[i] = array(p, "rho_cp");
            out.inlet_fraction[i] = array(p, "inlet_fraction");
            out.outlet_fraction[i] = array(p, "outlet_fraction");
        }
        return out;
    }
    TrueHCertificate certificate(const Row& row) const {
        TrueHCertificate out;
        const auto v = field(row, "converged");
        out.converged = declared(fault(v) ? -2 : nb::cast<int>(v));
        if (fault(v)) out.converged.identity_access = Recorded<int>(error(v));
        out.clip_counts = array(row, "clip_counts");
        for (std::size_t i = 0; i < 2; ++i) {
            auto pair = row["sides"][i];
            out.ratios[i] = optional<double>(pair[0]);
            out.tolerances[i] = optional<double>(pair[1]);
        }
        return out;
    }
    RangeSample range(const Row& row) const {
        RangeSample out;
        const int captured = nb::cast<int>(row["captured"]);
        out.captured = truth(captured).value_or(false);
        out.captured_is_bool = captured >= 0;
        out.side = nb::cast<std::string>(row["side"]);
        out.quantity = nb::cast<std::string>(row["quantity"]);
        out.source = nb::cast<std::vector<std::string>>(row["source"]);
        out.constraint = get<std::string>(row, "constraint").value_or("parameter");
        if (row.contains("bounds")) {
            out.bounds = nb::cast<std::array<double, 2>>(row["bounds"]);
            out.shape = nb::cast<std::vector<std::size_t>>(row["shape"]);
            out.size = nb::cast<std::size_t>(row["size"]);
            out.low = nb::cast<std::size_t>(row["low"]);
            out.high = nb::cast<std::size_t>(row["high"]);
            out.nonfinite = nb::cast<std::size_t>(row["nonfinite"]);
        }
        for (const char* key : {"stage", "layout", "unit", "reason", "constraint"}) {
            const auto value = get<std::string>(row, key);
            if (value) out.captured_record.emplace(key, *value);
        }
        for (const char* key : {"minimum", "maximum"}) {
            const auto value = field(row, key);
            Report detail;
            if (!value.is_none()) {
                auto& number = std::string_view(key) == "minimum" ? out.minimum : out.maximum;
                number = optional<double>(value[0]);
                Report::List indices;
                for (auto index : items(value[1])) indices.emplace_back(nb::cast<std::int64_t>(index));
                detail = Report::List{*number, std::move(indices)};
            }
            if (out.captured) out.captured_record.emplace(key, std::move(detail));
        }
        return out;
    }
    ApplicabilityEvidence applicability(const Row& row) const {
        ApplicabilityEvidence out;
        out.version = nb::cast<std::string>(row["version"]);
        out.inlet_recorded = truth(nb::cast<int>(row["inlet_recorded"])).value_or(false);
        for (const char* key : {"inlet", "final"}) {
            auto& group = out.groups[key];
            for (auto item : items(row[key])) group.push_back(range(mapping(item)));
        }
        for (auto item : items(row["required"])) out.required.push_back({
            nb::cast<std::string>(item[0]), nb::cast<std::string>(item[1]), nb::cast<std::vector<std::string>>(item[2])});
        for (auto note : items(row["scope_notes"])) out.scope_notes.emplace_back(nb::cast<std::string>(note));
        return out;
    }
    TruthEvidence equality(nb::handle pair) const {
        auto out = declared(nb::cast<int>(pair[0]));
        if (!pair[1].is_none()) out.equals_false = Recorded<bool>(error(pair[1]));
        return out;
    }
    void qualification(ResultEvidence& out, const Row& row) const {
        out.qualification_error = get<int>(row, "qualification_error");
        out.execution = get<std::string>(row, "execution");
        if (row.contains("converged")) out.converged = equality(row["converged"]);
        for (const auto& [key, gate] : children(row, "gates")) {
            auto value = equality(gate);
            nb::object recorded = gate[2];
            if (nb::isinstance<nb::int_>(recorded)) value.recorded = Report(nb::cast<std::int64_t>(recorded));
            else if (nb::isinstance<nb::float_>(recorded)) value.recorded = Report(nb::cast<double>(recorded));
            else if (!recorded.is_none()) value.recorded = Report(nb::cast<std::string>(recorded));
            out.convergence_gates.emplace(nb::cast<std::string>(key), std::move(value));
        }
        out.true_h_certificate = record(row, "true_h_certificate", &Reader::certificate);
        for (const auto& [key, value] : children(row, "model_certificates")) {
            const auto level = nb::cast<std::string>(key);
            out.model_certificate_order.push_back(level);
            out.model_certificates.emplace(level, model(mapping(value)));
        }
        out.model_certificate_error = get<std::string>(row, "model_certificate_error");
        if (row.contains("strict_ratios"))
            for (std::size_t i = 0; i < 4; ++i) out.strict_ratios[i] = optional<double>(row["strict_ratios"][i]);
        if (row.contains("source_power"))
            for (std::size_t i = 0; i < 2; ++i) out.source_power[i] = optional<double>(row["source_power"][i]);
        if (row.contains("model_active_b")) {
            auto active = field(row, "model_active_b");
            if (fault(active)) out.model_active_b = Recorded<bool>(error(active));
            else out.model_active_b = truth(nb::cast<int>(active));
        }
        if (row.contains("richardson")) out.richardson_extrapolated = truth(nb::cast<int>(row["richardson"]));
        out.execution_version = get<std::string>(row, "execution_version");
        out.execution_sides_error = get<int>(row, "execution_sides_error");
        out.execution_sides_access_error = get<int>(row, "execution_sides_access_error");
        for (const auto& [key, pair] : children(row, "executed_sides")) {
            nb::object v = pair[1];
            auto solved = declared(fault(v) ? -2 : nb::cast<int>(v));
            if (fault(v)) solved.value = Recorded<bool>(error(v));
            out.executed_sides.emplace(nb::cast<std::string>(key), ExecutionSide{optional<std::string>(pair[0]), std::move(solved)});
        }
        if (row.contains("transfer_flags"))
            out.transfer_flags = nb::cast<std::vector<std::string>>(row["transfer_flags"]);
        if (row.contains("speed_extrapolation_flags"))
            out.speed_extrapolation_flags = nb::cast<std::vector<std::string>>(row["speed_extrapolation_flags"]);
    }
    ResultEvidence read(const Row& row) const {
        ResultEvidence out;
        out.result_id = nb::cast<std::string>(row["result_id"]);
        out.applicability = record(row, "applicability", &Reader::applicability);
        if (!row.contains("dimension")) return out;
        out.dimension = nb::cast<int>(row["dimension"]);
        if (row.contains("declaration_error")) out.declaration_error = error(row["declaration_error"]);
        out.metadata_dimension = get<int>(row, "metadata_dimension");
        out.physical_dimension_index = get<int>(row, "physical_dimension_index");
        out.physical_dimension_slice = get<int>(row, "physical_dimension_slice");
        out.quantity_basis = get<std::string>(row, "quantity_basis");
        out.mass_unit = get<std::string>(row, "mass_unit");
        out.mode = get<std::string>(row, "mode").value_or("full");
        out.invalid_mode_repr = get<std::string>(row, "invalid_mode_repr");
        out.thermal_mode = get<std::string>(row, "thermal_mode");
        out.temperature_transport = get<std::string>(row, "temperature_transport");
        out.grid = grid(row);
        if (row.contains("fields")) out.fields = named(row["fields"], &out.field_order);
        for (const auto& [key, pair] : children(row, "field_metadata"))
            out.field_metadata.emplace(nb::cast<std::string>(key), FieldDeclaration{
                required_text(pair[0], "a field unit"), optional<std::string>(pair[1])});
        out.thermal = thermal(mapping(row["thermal"]));
        out.fine = record(row, "fine", &Reader::fine);
        out.thermal_state = get<std::string>(row, "thermal_state");
        out.outer_index = get<int>(row, "outer_index");
        out.absent_records = nb::cast<std::vector<std::string>>(row["absent_records"]);
        out.model_certificates_recorded = std::find(out.absent_records.begin(), out.absent_records.end(),
            "metadata.diagnostics.model_h_balance") == out.absent_records.end();
        qualification(out, row);
        for (std::size_t i = 0; i < 2; ++i) {
            const Row p = mapping(row["sides"][i]);
            out.pressure[i] = record(p, "pressure", &Reader::pressure);
            if (p.contains("active")) out.active_fluids[i] = nb::cast<bool>(p["active"]);
            out.direction[i] = get<int>(p, "direction");
            out.inlet_temperature[i] = array(p, "inlet_temperature");
            if (p.contains("temperature_none")) out.inlet_temperature_none[i] = nb::cast<bool>(p["temperature_none"]);
            out.inlet_geom_fraction[i] = array(p, "inlet_geom_fraction");
            out.outlet_geom_fraction[i] = array(p, "outlet_geom_fraction");
            out.rho_cp[i] = array(p, "rho_cp");
            if (p.contains("quick")) {
                auto& side = out.quick[i];
                const auto q = field(p, "quick"), access = field(p, "access");
                side.inlet_temperature = optional<double>(q[0]); side.mass_flow = optional<double>(q[1]);
                side.cp = optional<double>(q[2]); side.rho = optional<double>(q[3]);
                side.velocity = optional<double>(q[4]); side.viscosity = optional<double>(q[5]);
                side.access_recorded = true;
                side.boundary_access = optional<int>(access[0]); side.properties_access = optional<int>(access[1]);
                side.pressure_access = optional<int>(access[2]);
            }
        }
        out.parameter_epsilon = array(row, "parameter_epsilon"); out.design_epsilon = array(row, "design_epsilon");
        out.split_a = array(row, "split_a"); out.solid_density = array(row, "solid_density");
        out.quick_model = get<std::string>(row, "quick_model"); out.arrangement = get<std::string>(row, "arrangement");
        out.hydraulic_diameter = get<double>(row, "hydraulic_diameter");
        return out;
    }
};
}  // namespace evidence

inline void bind_evidence(nb::module_& module) {
    using namespace r::stage;
    module.def("query", [](const nb::dict& tree, nb::handle fault, unsigned query, nb::handle selection,
                           const nb::dict& supplied, const nb::callable& callback) {
        const evidence::Reader reader{fault};
        auto input = reader.read(tree);
        std::optional<MetricSpec> spec;
        if (!selection.is_none()) spec = MetricSpec{nb::cast<std::string>(selection[0]), nb::cast<std::string>(selection[1]),
            nb::cast<std::string>(selection[2]), nb::cast<std::string>(selection[3])};
        std::map<std::string, MetricValue> metrics;
        for (const auto& [name, status] : supplied)
            metrics[nb::cast<std::string>(name)].status = nb::cast<std::string>(status);
        HostControl host;
        host.events = [&](const r::Diagnostics& d) {
            nb::gil_scoped_acquire acquire;
            const auto failure = callback(events(d));
            if (!failure.is_none()) {
                auto exc = reader.error(failure);
                throw HostError(exc.cause, exc.message, exc.token);
            }
        };
        struct Output { std::string json; Evaluation evaluation; };
        return primitive([&](r::Diagnostics&) {
            Output out;
            switch (query) {
                case 0: out.evaluation = evaluate(input, spec, &host); out.json = json(report(out.evaluation)); break;
                case 1: out.json = json(report(evaluate_applicability(input, &host))); break;
                case 2: out.json = json(report(evaluate_physical_balance(input, &host))); break;
                case 3: out.json = json(report(evaluate_qualification(input, metrics, &host))); break;
                default: throw std::invalid_argument("unsupported result stage query");
            }
            return out;
        }, [](const Output& out) {
            nb::list rows;
            for (const auto& name : out.evaluation.metric_order) {
                const auto& m = out.evaluation.metrics.at(name);
                rows.append(nb::make_tuple(name, m.value, nb::make_tuple(m.spec.name, m.spec.unit, m.spec.definition_version,
                    m.spec.description), m.status, m.reason));
            }
            return nb::make_tuple(out.json, rows);
        });
    }, nb::arg("tree"), nb::arg("fault"), nb::arg("query"), nb::arg("selection").none(),
       nb::arg("supplied"), nb::arg("events"));
}
}  // namespace tpmshx::bindings
