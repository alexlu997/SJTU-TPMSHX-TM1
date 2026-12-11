#pragma once

#include "tpmshx/finite_volume.hpp"
#include "tpmshx/geometry.hpp"
#include "tpmshx/preparation_df.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace tpmshx::preparation {

enum QuickDesignValueIndex : std::size_t {
    quick_value_cell = 0,
    quick_value_wall = 1,
    quick_value_span = 2,
    quick_value_length = 3,
    quick_value_height = 4,
    quick_value_conductivity = 5,
    quick_value_tolerance = 6,
    quick_value_mass_a = 7,
    quick_value_mass_b = 8,
    quick_value_temperature_a = 9,
    quick_value_temperature_b = 10,
    quick_value_pressure_a = 11,
    quick_value_pressure_b = 12,
    quick_value_count = 13,
};

struct QuickDesignInput {
    std::string topology;
    std::string arrangement;
    std::string property_mode;
    std::array<std::string, 2> fluids;
    std::array<double, quick_value_count> values{};
    bool have_height = false;
    std::optional<double> chi;
    bool strict = false;
    std::uint32_t df_mode = 0;
    bool warm_start = false;
    std::array<std::size_t, 3> initial_shape{};
    std::array<ArrayView<const double>, 3> initial{};
};

struct QuickDesignControls {
    std::int32_t dir_b = 0;
    std::size_t ny = 0;
    std::size_t nz = 0;
    std::size_t max_iterations = 0;
    double alpha = 0.;
    double q_relative_tolerance = 0.;
    std::size_t chunk_iterations = 0;
    bool have_q_relative_tolerance = false;
    bool have_chunk_iterations = false;
};

struct QuickDesignRange {
    std::string label;
    std::uint32_t side = 0;
    std::array<double, 2> bounds{};
    double temperature_K = 0.;
};

struct QuickDesignDragSide {
    double scale_F = 1.;
    std::string campaign;
    std::string scope;
    bool geometry_transfer = false;
};

struct QuickDesignPressure {
    std::array<double, 2> fractions{};
    std::array<DfPressure, 2> inlet_pressure{};
    std::array<std::uint32_t, 4> floating_events{};
    std::vector<QuickDesignRange> ranges;
    std::array<QuickDesignDragSide, 2> drag{};
    bool stayed_smooth = false;
    std::string drag_reason;
};

struct QuickDesignPrepared {
    std::array<std::size_t, 3> shape{};
    geometry::Geometry geometry{};
    QuickDesignControls controls{};
    std::array<std::vector<double>, 3> widths;
    std::array<std::vector<double>, 3> edges;
    std::array<std::vector<double>, 3> initial;
    std::vector<double> epsilon;
    std::vector<double> epsilon_a;
    std::vector<double> solid_conductivity;
    double cell_length_m = 0.;
    double wall_thickness_m = 0.;
    QuickDesignPressure pressure;
};

class QuickDesignStateError : public std::runtime_error {
public:
    QuickDesignStateError(int status_code, const std::string& message)
        : std::runtime_error(message), status_(status_code) {}
    int status() const noexcept { return status_; }

private:
    int status_;
};

class QuickDesignDragVelocityError : public std::invalid_argument {
public:
    QuickDesignDragVelocityError(const std::string& message, std::string side,
                                 std::string fluid, double inlet_u_mps,
                                 double lo_mps, double hi_mps)
        : std::invalid_argument(message), side_(std::move(side)), fluid_(std::move(fluid)),
          inlet_u_(inlet_u_mps), bounds_{{lo_mps, hi_mps}} {}
    const std::string& side() const noexcept { return side_; }
    const std::string& fluid() const noexcept { return fluid_; }
    double inlet_u_mps() const noexcept { return inlet_u_; }
    const std::array<double, 2>& application_u_mps() const noexcept { return bounds_; }

private:
    std::string side_;
    std::string fluid_;
    double inlet_u_;
    std::array<double, 2> bounds_;
};

QuickDesignPrepared prepare_quick_design(const QuickDesignInput& input);
QuickDesignPressure quick_pressure_fractions(const QuickDesignInput& input);

}  // namespace tpmshx::preparation
