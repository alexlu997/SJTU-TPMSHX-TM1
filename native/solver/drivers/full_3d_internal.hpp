#pragma once

#include "tpmshx/full_3d.hpp"
#include "tpmshx/thread_pool.hpp"
#include "drivers/full_3d_fields.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace tpmshx::full3d_detail {

using Values = std::vector<double>;
using Faces = std::array<Values, 3>;

template <typename T>
inline ArrayView<const double> view(const T& x) {
    return {x.data(), x.size()};
}

inline ArrayView<double> writable(Values& x) { return {x.data(), x.size()}; }

inline std::array<ArrayView<const double>, 3> views(const Faces& x) {
    return {view(x[0]), view(x[1]), view(x[2])};
}

inline std::size_t product(std::size_t a, std::size_t b) {
    if (!a || !b || a > std::numeric_limits<std::size_t>::max() / b)
        throw std::invalid_argument("invalid full 3D grid extent");
    return a * b;
}

inline std::array<std::size_t, 3> shape(const GridView& g) { return {g.nx, g.ny, g.nz}; }

inline std::size_t index(const std::array<std::size_t, 3>& n,
                         std::size_t i, std::size_t j, std::size_t k) {
    return (i * n[1] + j) * n[2] + k;
}

inline std::size_t index(const std::array<std::size_t, 3>& n, const std::array<std::size_t, 3>& p) {
    return index(n, p[0], p[1], p[2]);
}

inline void extent(ArrayView<const double> a, std::size_t n,
                   bool positive = false, bool nonnegative = false) {
    if (!a.data || a.size != n) throw std::invalid_argument("full 3D array extent mismatch");
    for (std::size_t p = 0; p < n; ++p)
        if (!std::isfinite(a[p]) || (positive && a[p] <= 0.) || (nonnegative && a[p] < 0.))
            throw std::invalid_argument("invalid full 3D field coefficient");
}

inline bool finite(const Values& v) {
    return std::all_of(v.begin(), v.end(), [](double x) { return std::isfinite(x); });
}

inline double sum(ArrayView<const double> v) { return std::accumulate(v.data, v.data + v.size, 0.); }

inline double average(const Values& v) {
    return std::accumulate(v.begin(), v.end(), 0.) / static_cast<double>(v.size());
}

inline double cell_average(const GridView& g, const Values& field) {
    double numerator = 0., denominator = 0.;
    const auto n = shape(g);
    for (std::size_t i = 0; i < g.nx; ++i)
        for (std::size_t j = 0; j < g.ny; ++j)
            for (std::size_t k = 0; k < g.nz; ++k) {
                const double volume = g.dx[i] * g.dy[j] * g.dz[k];
                numerator += field[index(n, i, j, k)] * volume;
                denominator += volume;
            }
    return numerator / denominator;
}

inline GridView grid(const Full3DFlowState& s) {
    return {s.widths[0].size(), s.widths[1].size(), s.widths[2].size(),
            view(s.widths[0]), view(s.widths[1]), view(s.widths[2])};
}

inline Faces empty_faces(const GridView& g) {
    return {Values((g.nx + 1) * g.ny * g.nz), Values(g.nx * (g.ny + 1) * g.nz),
            Values(g.nx * g.ny * (g.nz + 1))};
}

Values to_solver(const GridView& real, const Full3DSide& side, ArrayView<const double> field);
Values to_real(const GridView& real, const Full3DSide& side, ArrayView<const double> field,
               int staggered_axis = -1, double sign = 1.);
Values multiply(ArrayView<const double> a, ArrayView<const double> b);
Faces mass_faces(const GridView& g, const Faces& velocity,
                 ArrayView<const double> epsilon, const Values& rho);
Values inlet_capacity(const GridView& g, int direction, const Faces& velocity,
                      ArrayView<const double> epsilon, const Values& rho, double cp);

// Enumerate a physical boundary in its native transverse C order. No mask is
// multiplied here: SIMPLE's face-average velocity already contains open area.
template <typename F>
inline void boundary(const GridView& g, int axis, bool high, F operation) {
    const auto n = shape(g);
    auto fn = n;
    ++fn[axis];
    const std::array<ArrayView<const double>, 3> widths{g.dx, g.dy, g.dz};
    std::array<int, 2> cross{};
    int next = 0;
    for (int d = 0; d < 3; ++d) if (d != axis) cross[next++] = d;
    std::size_t face_index = 0;
    for (std::size_t i = 0; i < n[cross[0]]; ++i)
        for (std::size_t j = 0; j < n[cross[1]]; ++j) {
            std::array<std::size_t, 3> cell{}, face{};
            cell[cross[0]] = face[cross[0]] = i;
            cell[cross[1]] = face[cross[1]] = j;
            cell[axis] = high ? n[axis] - 1 : 0;
            face[axis] = high ? n[axis] : 0;
            operation(face_index++, index(n, cell), index(fn, face),
                      widths[cross[0]][i] * widths[cross[1]][j]);
        }
}

std::optional<PressurePortState> inlet_state(const Full3DSide& side, const Full3DFlowState& state);
void anchor(const Full3DSide& side, Full3DFlowState& state);

struct Cancelled {};
inline void cancel(const Full3DControl& c) {
    if (c.cancel && c.cancel(c.context)) throw Cancelled{};
}

inline constexpr std::size_t model_h_3d_default_budget = 100;
inline constexpr double water_startup_alpha_min = 1. / 4096.;

inline bool strict_model_h(const Full3DInput& in) {
    return in.geometry.asymmetric || (in.a.fluid == Fluid::water && in.b.fluid == Fluid::water);
}

inline Full3DThermalMode thermal_mode(const Full3DInput& in, const Full3DControl& c) {
    if (in.solve_b && (uses_co2_eos(in.a.fluid) || uses_co2_eos(in.b.fluid)))
        return Full3DThermalMode::true_h;
    if (in.geometry.grid.nz > 1 && c.variable_rho_cp && in.solve_b && c.conservative)
        return Full3DThermalMode::model_h;
    return Full3DThermalMode::temperature;
}

inline bool uses_coupled_model_h_route(const Full3DInput& in, const Full3DControl& c) {
    return thermal_mode(in, c) != Full3DThermalMode::true_h;
}

inline std::size_t model_h_3d_budget(const Full3DControl& c) {
    return c.model_h_iterations.max_iterations ? c.model_h_iterations.max_iterations : model_h_3d_default_budget;
}

inline Simple3DMaterialView material(const Full3DFlowState& geometry, const Full3DFlowState& s) {
    return {view(geometry.epsilon), view(s.viscosity), view(s.effective_viscosity),
            view(geometry.permeability), view(geometry.forchheimer), view(s.temperature)};
}

inline Simple3DMaterialView material(const Full3DFlowState& s) { return material(s, s); }

inline Simple3DBoundaryView ports(const Full3DFlowState& s) {
    return {view(s.outlet_u_fraction), view(s.outlet_w_fraction)};
}

inline Simple3DStateView flow_view(Full3DFlowState& s) {
    return {writable(s.u), writable(s.v), writable(s.w), writable(s.pressure),
            writable(s.pressure_correction), writable(s.d_u), writable(s.d_v), writable(s.d_w),
            writable(s.density), writable(s.inlet_velocity)};
}

inline std::optional<std::size_t> active_flow(Full3DPhase phase) {
    if (phase == Full3DPhase::initial_flow_a || phase == Full3DPhase::post_flow_a) return 0;
    if (phase == Full3DPhase::initial_flow_b || phase == Full3DPhase::post_flow_b) return 1;
    return std::nullopt;
}

inline bool initial_flow(Full3DPhase phase) {
    return phase == Full3DPhase::initial_flow_a || phase == Full3DPhase::initial_flow_b;
}

inline bool saved_boundary(Full3DPhase phase) {
    return phase == Full3DPhase::outer_boundary || phase == Full3DPhase::ready_to_finish
        || phase == Full3DPhase::thermal_boundary || active_flow(phase).has_value();
}

void validate(const Full3DInput& in, const Full3DControl& c);
Values prolong(const Values& v, const std::array<std::size_t, 3>& n,
               const std::array<std::size_t, 3>& target, ThreadPool* pool = nullptr);

struct RangeRecorder {
    const Full3DInput& input;
    std::vector<RangeObservation>& observations;
    const Full3DSide& side(std::size_t s) const { return s ? input.b : input.a; }
    void property(std::size_t s, const char* source, const char* stage, const char* layout,
                  const std::vector<std::size_t>& dims, ArrayView<const double> values, unsigned mask);
    void temperature(const std::array<Values, 3>& values, const char* stage, const char* layout);
    RangeObservation nu(std::size_t s, const char* source, const char* stage, const char* layout,
                        std::vector<std::size_t> dims) const;
    void bulk(const std::array<FluidProperties, 2>& inlet);
};

struct TransportProperties {
    const Full3DInput& input;
    PropertyEvaluator evaluator;
    std::array<FluidProperties, 2> inlet;
    std::array<Values, 2> sampled_temperature;
    std::array<std::vector<FluidProperties>, 2> sampled_values;
    explicit TransportProperties(const Full3DInput& i) : input(i) {}
    const Full3DSide& side(std::size_t s) const { return s ? input.b : input.a; }
    void check_water(const std::array<Values, 3>& temperature, const std::array<Values, 2>& pressure);
    void prefetch_parallel(std::size_t s, const Values& temperature, std::size_t cpu_threads);
    const FluidProperties& sample(std::size_t s, std::size_t p, const Values& temperature);
};

struct FlowRun {
    const Full3DInput& input;
    const Full3DControl& control;
    Full3DResult& result;
    TransportProperties& properties;
    RangeRecorder& ranges;
    std::array<std::unique_ptr<Simple3DSolver>, 2> simple;
    std::atomic<bool> stop_second{false};
    std::array<double, 2> drag_k{}, drag_cf{}, mass_flux{};

    const Full3DSide& side(std::size_t s) const { return s ? input.b : input.a; }
    FlowRun(const Full3DInput& i, const Full3DControl& c, Full3DResult& r,
            TransportProperties& p, RangeRecorder& observations);

    bool sequential_large_flow() const {
        const auto& g = input.geometry.grid;
        return input.solve_b && g.nx * g.ny * g.nz >= 32768 && control.enthalpy.cpu_threads >= 4;
    }

    Simple3DControl call_control(std::size_t s, std::size_t cap, const Full3DFlowState&) const;
    void seed(std::size_t s, const Full3DFlowState& geometry, Full3DFlowState&,
              Simple3DSolver&, const Simple3DControl&) const;
    void prepare(std::size_t s, std::size_t outer, const std::optional<PressurePortState>& pressure,
                 const Values& temperature, Full3DFlowState& flow, RangeRecorder& observations);
    void initialize(std::size_t s);
    void start(std::size_t s, std::size_t cap, const Simple3DRunState* saved = nullptr, bool worker = false);
    bool advance(std::size_t s, const std::string& stage);
    void finish(std::size_t s, const std::string& stage);
    void drain(std::size_t s);
    void advance_pair(const std::string& stage);
    void refresh(std::size_t s, std::size_t outer, const std::optional<PressurePortState>& pressure,
                 const Values& temperature, bool worker = false);
    void snapshot(Full3DRunState& state) const;
    void restore(const Full3DRunState& state);
};

struct ThermalRun {
    const Full3DInput& input;
    const Full3DControl& control;
    Full3DResult& result;
    TransportProperties& properties;
    RangeRecorder& ranges;
    const Full3DThermalMode mode;
    const std::array<SidePhysics, 2> physics;
    const bool cell_centered;
    EnthalpyEOS eos;
    MacFaceProjector mac_projector;
    std::array<double, 2> dispersion{}, hv_ratio{1., 1.};
    std::array<Values, 2> conductivity, rho_cp, hv;
    std::array<Values, 3> temperature;
    std::optional<Full3DThermalRunState> pending;
    std::unique_ptr<ModelHRun2D> model_h_2d;
    std::unique_ptr<ModelHRun3D> model_h_3d;
    std::unique_ptr<EnthalpyRun> enthalpy;
    std::array<std::array<Values, 2>, 2> planar_mass;
    std::array<Values, 2> planar_capacity;
    double unit_depth = 1.;
    bool last_thermal_was_strict = true;

    const Full3DSide& side(std::size_t s) const { return s ? input.b : input.a; }
    ArrayView<const double> epsilon(std::size_t s) const {
        return s ? input.geometry.epsilon_b : input.geometry.epsilon_a;
    }
    bool active(std::size_t s) const { return !s || input.solve_b; }

    ThermalRun(const Full3DInput& i, const Full3DControl& c, Full3DResult& r,
               TransportProperties& p, RangeRecorder& observations)
        : input(i), control(c), result(r), properties(p), ranges(observations),
          mode(thermal_mode(i, c)), physics(resolve_full_3d_physics(i, c)),
          cell_centered(mode == Full3DThermalMode::temperature) {}

    bool use_relaxed_intermediate_thermal(std::size_t outer, double& prev_max_dt) const;
    void initialize_side(std::size_t s);
    void initialize_temperature();
    void heat_transfer(std::size_t s, bool warm);
    Full3DThermalEvidence prepare(bool warm, std::size_t outer);
    void begin(std::size_t outer);
    void start(const Full3DThermalRunState* saved = nullptr);
    void start_enthalpy(const EnthalpyRunState* saved = nullptr);
    bool advance();
    void finish();
    void refresh_properties(std::size_t outer, bool defer_a_density = false);
    void evaluate_properties(std::size_t outer, bool defer_a_density,
                             std::array<Values, 2>& next_conductivity,
                             std::array<Values, 2>& next_rho_cp,
                             std::vector<PropertySample>& sampling,
                             RangeRecorder& observations);
    void finish_deferred_a_density();
    void snapshot(Full3DRunState& state) const;
    void restore_fields(const Full3DRunState& state);
    void restore_active(const std::optional<Full3DThermalRunState>& state);
};

void warm_start_model_h_coarse(const Full3DInput& input, const Full3DControl& control,
                               const Full3DThermalEvidence& e,
                               const std::array<Values, 2>& conductivity,
                               const std::array<Values, 2>& hv,
                               std::array<double, 2> constant_cp,
                               bool strict_balance,
                               std::array<Values, 3>& temperature);

void warm_start_true_h_coarse(const Full3DInput& input, const Full3DControl& control,
                              const std::array<SidePhysics, 2>& physics,
                              const Full3DThermalEvidence& e,
                              const std::array<Values, 2>& hv,
                              std::array<Values, 3>& temperature);

void finish_result(const Full3DInput& input, const Full3DControl& control,
                   Full3DResult& result, TransportProperties& properties,
                   ThermalRun& thermal, RangeRecorder& ranges);

}  // namespace tpmshx::full3d_detail
