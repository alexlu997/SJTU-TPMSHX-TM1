#pragma once

#include "tpmshx/result_stage.hpp"
#include "tpmshx/result_balance.hpp"
#include "tpmshx/result_checks.hpp"
#include "tpmshx/result_metrics.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace tpmshx::result::stage::detail {

using Object = Report::Object;
using List = Report::List;

class Unsupported : public NumericError {
public:
    explicit Unsupported(std::string message) : NumericError(not_implemented, std::move(message)) {}
};

template<class T>
const T& need(const Recorded<T>& value, std::string_view key) {
    if (!value) throw Missing(std::string(key));
    return *value;
}

template<class T>
const T& entry(const std::map<std::string, T>& values, std::string_view key) {
    const auto found = values.find(std::string(key));
    if (found == values.end()) throw Missing(std::string(key));
    return found->second;
}

inline const Tensor& entry(const Arrays& values, std::string_view key) {
    values.check();
    return entry(static_cast<const std::map<std::string, Tensor>&>(values), key);
}

inline void record(const ResultEvidence& result, const std::string& path) {
    if (std::find(result.absent_records.begin(), result.absent_records.end(), path) != result.absent_records.end())
        throw Missing(path.substr(path.rfind('.') + 1));
}

class HostScope {
    const HostControl* previous_;
public:
    explicit HostScope(const HostControl* value);
    ~HostScope();
};

void deliver(Diagnostics& diagnostics);

template<class Operation>
auto host_call(Diagnostics& diagnostics, Operation operation) {
    try {
        auto value = operation();
        deliver(diagnostics);
        return value;
    } catch (...) {
        deliver(diagnostics);
        throw;
    }
}

inline std::string side_name(std::size_t side) { return side ? "B" : "A"; }
inline Report nullable(const Recorded<std::string>& value) { return value ? Report(*value) : Report(); }
inline Report nullable(const Recorded<int>& value) { return value ? Report(*value) : Report(); }

inline List strings(const std::vector<std::string>& values) {
    List result;
    for (const auto& value : values) result.emplace_back(value);
    return result;
}

inline List sizes(const std::vector<std::size_t>& values) {
    List result;
    for (const auto value : values) result.emplace_back(static_cast<std::int64_t>(value));
    return result;
}

inline Truth all_known(const std::vector<Truth>& values) {
    bool unknown = values.empty();
    for (const auto value : values) {
        if (value == false) return false;
        if (!value) unknown = true;
    }
    return unknown ? Truth{} : Truth{true};
}

inline Verdict verdict(Truth passed, std::string source, Object details = {}) {
    return {passed == true ? "passed" : passed == false ? "failed" : "unverified",
            std::move(source), passed, std::move(details)};
}

inline Report verdict_report(const Verdict& value) {
    Object out{{"status", value.status}, {"passed", Report(value.passed)}, {"source", value.source}};
    for (const auto& row : value.details) out.emplace(row.first, row.second);
    return out;
}

inline bool ends_with(const std::string& value, const std::string& suffix) {
    return value.size() >= suffix.size() &&
           value.compare(value.size() - suffix.size(), suffix.size(), suffix) == 0;
}

inline bool starts_with(const std::string& value, const std::string& prefix) {
    return value.rfind(prefix, 0) == 0;
}

void declarations(const ResultEvidence& result);

class MetricEvaluation {
public:
    MetricEvaluation(const ResultEvidence& evidence, Diagnostics& diagnostics)
        : result(evidence), diag(diagnostics) {}
    double get(const std::string& name);

private:
    const ResultEvidence& result;
    Diagnostics& diag;
    std::array<std::array<std::optional<double>, 2>, 2> duties;
    std::array<std::optional<std::array<double, 2>>, 2> masses;
    double duty(std::size_t side, bool fine);
    std::array<double, 2> mass(std::size_t side);
};

Object mass_summary(const std::vector<Tensor>& faces, const GridEvidence& grid, int dimension,
                    const std::string& units, const std::string& source, bool unavailable,
                    const Recorded<int>& dimension_index);

Object energy_summary(const ResultEvidence& result, const Recorded<EnergyEvidence>& optional,
                      const GridEvidence& grid, int dimension, const std::string& source);

}  // namespace tpmshx::result::stage::detail
