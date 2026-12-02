#pragma once

#include "tpmshx/closure_evidence.hpp"
#include "tpmshx/quick_design_driver.hpp"
#include <optional>

namespace tpmshx::stages {

struct QuickModel {
    std::string name, version, fluid;
    std::size_t parameter_count;
};

struct SavedQuickCase {
    GridView grid;
    QuickDesignGeometry geometry;
    std::array<ArrayView<const double>, 3> initial;
    std::string topology, arrangement, property_mode;
    std::array<std::string, 2> fluids;
    std::array<QuickDesignSide, 2> sides;
    std::vector<QuickModel> models;
    unsigned direction;
    double tolerance;
    std::optional<std::size_t> chunk;
    std::optional<double> relative_tolerance;
    QuickDesignControl control;
};

struct QuickRange {
    RangeObservation sample;
    std::string label, quantity, unit;
    std::size_t source_count;
};

struct QuickField {
    const char* name;
    const char* unit;
    std::vector<double> values;
};

struct QuickRun {
    int status{};
    std::string message;
    std::optional<QuickDesignWaterFieldError> water_failure;
    QuickDesignResult raw{};
    std::array<QuickField, 15> fields{};
    std::array<std::array<std::vector<QuickRange>, 2>, 2> ranges;
    const char* algorithm{};
    std::string report;

    void run(SavedQuickCase& input);
    void fail(int code, const char* text);
};

void solve_quick(const SavedQuickCase&, Topology, QuickDesignArrangement, QuickDesignProperties,
                 TemperatureStateView, QuickRun&);

}  // namespace tpmshx::stages
