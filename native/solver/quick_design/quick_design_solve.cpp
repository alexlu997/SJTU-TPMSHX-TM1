#include "quick_design/quick_design_stage.hpp"

namespace tpmshx::stages {

void QuickRun::fail(int code, const char* text) {
    status = code;
    message = std::string(text).substr(0, 1023);
}

void solve_quick(const SavedQuickCase& input, Topology topology, QuickDesignArrangement arrangement,
                 QuickDesignProperties properties, TemperatureStateView state, QuickRun& output) {
    try {
        output.raw = solve_quick_design(input.grid, input.geometry, topology, arrangement, properties,
            input.sides[0], input.sides[1], state, input.control);
    } catch (const QuickDesignWaterFieldError& problem) {
        output.water_failure = problem;
        auto& cause = output.water_failure->cause;
        if (cause.size() > 2047) cause.resize(2047);
        output.fail(3, problem.what());
    } catch (const WaterStateError& problem) {
        output.fail(2, problem.what());
    } catch (const std::invalid_argument& problem) {
        output.fail(1, problem.what());
    } catch (const std::domain_error& problem) {
        output.fail(4, problem.what());
    } catch (const std::exception& problem) {
        output.fail(5, problem.what());
    } catch (...) {
        output.fail(5, "unknown native Quick Design exception");
    }
}

}  // namespace tpmshx::stages
