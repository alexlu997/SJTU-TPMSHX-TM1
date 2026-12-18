#include "saved_volume.hpp"
#include "tpmshx/full_3d_state.hpp"
#include "closure_evidence_c_views.hpp"
#include "tpmshx/full_3d.hpp"
#include "property_sampling_c_views.hpp"
#include "model_h_c_views.hpp"
#include "enthalpy_c_views.hpp"
#include "temperature_c_views.hpp"
#include "simple_3d_c_views.hpp"
#include <algorithm>
#include <deque>
#include <memory>
#include <stdexcept>

namespace tpmshx::stages {
struct VolumeBuffers {
    std::vector<tpmshx_model_h_iteration_record_v1> model_h_iterations;
    Full3DResult result;
    std::array<std::vector<VolumePressureIteration>, 2> pressure;
    std::array<std::vector<double>, 2> momentum;
    std::vector<VolumeOuter> outer;
    std::vector<tpmshx_energy_result_v1> energy_outer;
    tpmshx_energy_effective_settings_v1 energy_settings{};
    std::vector<tpmshx_energy_effective_settings_v1> energy_outer_settings;
    std::vector<tpmshx_model_h_check_v1> finishing;
    std::vector<std::vector<tpmshx_model_h_check_v1>> outer_finishing;
    std::vector<tpmshx_model_h_linear_step_v1> linear_steps;
    std::vector<std::vector<tpmshx_model_h_linear_step_v1>> outer_linear_steps;
    std::deque<std::vector<tpmshx_model_h_linear_step_v1>> iteration_linear_steps;
    std::vector<std::vector<const char*>> startup_reasons;
    std::vector<const char*> failures, warnings, envelope_reasons;
    std::vector<tpmshx_range_observation_v1> ranges, last_ranges;
    std::vector<tpmshx_property_sample_v1> property_sampling;
    std::array<std::vector<VolumeBootstrapLevel>, 2> bootstrap_levels;
    std::array<VolumeBootstrapTrace, 2> bootstrap_traces{};
};

namespace {
ArrayView<const double> input(VolumeArray a) { return {a.data, a.size}; }
VolumeArray array(const std::vector<double>& a) { return {a.data(), a.size()}; }
VolumePressureState pressure(const std::optional<PressurePortState>& state) {
    VolumePressureState p{};
    if (!state) return p;
    const auto& s = *state;
    p.available = 1; p.passed = s.passed; p.specified = s.specified_Pa; p.realized = s.realized_Pa;
    p.outlet = s.outlet_Pa; p.outlet_gauge = s.outlet_gauge_Pa; p.minimum = s.minimum_Pa;
    p.relative_error = s.relative_error; p.relative_tolerance = s.relative_tolerance;
    p.definition = s.definition.c_str();
    return p;
}
Full3DSide side(const VolumeSide& a) {
    if (a.fluid > 3 || a.direction > 5) throw std::invalid_argument("invalid full 3D fluid or direction");
    Full3DSide s;
    s.fluid = static_cast<Fluid>(a.fluid);
    s.direction = static_cast<int>(a.direction);
    for (std::size_t d = 0; d < 3; ++d) {
        if (a.solver_axes[d] > 2) throw std::invalid_argument("invalid full 3D axis");
        s.solver_axes[d] = static_cast<int>(a.solver_axes[d]);
    }
    s.inlet_temperature = a.inlet_temperature; s.inlet_pressure = a.inlet_pressure; s.inlet_velocity = a.inlet_velocity;
    std::copy(a.inlet_rectangle, a.inlet_rectangle + 4, s.inlet_rectangle.begin());
    std::copy(a.outlet_rectangle, a.outlet_rectangle + 4, s.outlet_rectangle.begin());
    s.inlet_opening = input(a.inlet_opening); s.outlet_opening = input(a.outlet_opening);
    s.permeability_scale = a.permeability_scale; s.forchheimer_scale = a.forchheimer_scale;
    s.dispersion = a.dispersion; s.sco2_nusselt_multiplier = a.sco2_nusselt_multiplier;
    std::copy(a.heat_transfer_geometry, a.heat_transfer_geometry + 4, s.heat_transfer_geometry.begin());
    s.forchheimer_scale_field = input(a.forchheimer_scale_field);
    return s;
}
bool cancel(void* context) {
    const auto& c = *static_cast<const VolumeCallbacks*>(context);
    return c.cancel && c.cancel(c.context) != 0;
}
void progress(void* context, double value) {
    const auto& c = *static_cast<const VolumeCallbacks*>(context);
    if (c.progress) c.progress(c.context, value);
}
void outer_iteration(void* context, std::size_t done, std::size_t total) {
    const auto& c = *static_cast<const VolumeCallbacks*>(context);
    if (c.outer_iteration) c.outer_iteration(c.context, done, total);
}
Full3DControl controls(const VolumeControl& c, const VolumeCallbacks* callbacks) {
    for (auto flag : {c.pressure_shooting, c.variable_rho_cp, c.conservative, c.strict_mass_balance, c.force_cell_centered,
        c.refined_port_energy, c.red_black_energy, c.sco2_local_pressure_a, c.coarse_bootstrap, c.has_initial_solid_temperature,
        c.simple.ideal_gas, c.simple.massflux_inlet, c.simple.second_order_upwind, c.simple.adaptive_pressure_tolerance, c.simple.track_momentum})
        if (flag > 1) throw std::invalid_argument("full 3D boolean control must be 0 or 1");
    if (c.envelope_mode > 2 || c.simple.ordering > 1)
        throw std::invalid_argument("invalid full 3D resolved mode");
    Full3DControl r;
    r.max_outer = c.max_outer; r.initial_simple_iterations = c.initial_simple_iterations;
    r.warm_simple_iterations = c.warm_simple_iterations; r.thermal_iterations = c.thermal_iterations;
    r.outer_temperature_tolerance = c.outer_temperature_tolerance; r.thermal_relaxation = c.thermal_relaxation;
    r.pressure_shooting = c.pressure_shooting; r.variable_rho_cp = c.variable_rho_cp; r.conservative = c.conservative;
    r.strict_mass_balance = c.strict_mass_balance; r.force_cell_centered = c.force_cell_centered;
    r.refined_port_energy = c.refined_port_energy; r.red_black_energy = c.red_black_energy;
    r.sco2_local_pressure_a = c.sco2_local_pressure_a; r.coarse_bootstrap = c.coarse_bootstrap;
    r.coarse_iterations = c.coarse_iterations;
    r.envelope_mode = static_cast<int>(c.envelope_mode);
    if (c.has_initial_solid_temperature) r.initial_solid_temperature = c.initial_solid_temperature;
    auto& s = r.simple; const auto& p = c.simple;
    s.max_iterations = p.max_iterations; s.inner_sweeps = p.inner_sweeps; s.pressure_rebuild_every = p.pressure_rebuild_every;
    s.alpha_velocity = p.alpha_velocity; s.alpha_pressure = p.alpha_pressure; s.alpha_density = p.alpha_density;
    s.pressure_reference_absolute = p.pressure_reference_absolute; s.gas_constant = p.gas_constant;
    s.pressure_diagonal_drift = p.pressure_diagonal_drift; s.ideal_gas = p.ideal_gas;
    s.massflux_inlet = p.massflux_inlet; s.second_order_upwind = p.second_order_upwind;
    s.adaptive_pressure_tolerance = p.adaptive_pressure_tolerance; s.track_momentum = p.track_momentum;
    s.ordering = static_cast<Simple3DOrdering>(p.ordering);
    const auto& f = p.convergence;
    s.convergence = {f.momentum_tolerance, f.local_mass_tolerance, f.global_mass_tolerance, f.backflow_maximum,
        f.velocity_check_tolerance, f.stall_ratio, f.confirmations, f.momentum_interval, f.stall_window};
    r.enthalpy.max_iterations = c.enthalpy_iterations; r.enthalpy.sweeps = c.enthalpy_sweeps;
    r.enthalpy.omega = c.enthalpy_omega; r.enthalpy.update_tolerance = c.enthalpy_update_tolerance;
    if (callbacks) {
        r.cancel = callbacks->cancel ? cancel : nullptr;
        r.progress = callbacks->progress ? progress : nullptr;
        r.outer_iteration = callbacks->outer_iteration ? outer_iteration : nullptr;
        r.context = const_cast<VolumeCallbacks*>(callbacks);
    }
    return r;
}
void fill(VolumeRaw& out, VolumeBuffers& o) {
    const auto& r = o.result; const auto& e = r.thermal;
    out.stop = static_cast<uint32_t>(r.stop); out.converged = r.converged; out.simple_ok = r.simple_ok;
    out.thermal_ok = r.thermal_ok; out.outer_ok = r.outer_ok; out.finite_fields = r.finite_fields;
    out.envelope_ok = r.envelope_ok; out.post_after_last_thermal = r.post_after_last_thermal;
    out.thermal_mode = static_cast<uint32_t>(e.mode); out.thermal_outer_index = e.outer_index;
    for (std::size_t d = 0; d < 3; ++d) out.temperature[d] = array(e.temperature[d]);
    for (std::size_t s = 0; s < 2; ++s) {
        const auto& f = r.flow[s]; auto& v = out.flow[s];
        const auto& trace = f.bootstrap_trace; auto& tv = o.bootstrap_traces[s];
        tv.available = trace.available; tv.selected = trace.selected;
        tv.policy = trace.policy.c_str(); tv.decision = trace.decision.c_str();
        std::copy(trace.fine_shape.begin(), trace.fine_shape.end(), tv.fine_shape);
        tv.coarse_iteration_cap = trace.coarse_iteration_cap; tv.recursive_iteration_cap = bootstrap_recursive_iterations;
        tv.auto_cell_threshold = bootstrap_auto_cell_threshold; tv.min_coarse_axis = bootstrap_min_coarse_axis;
        for (const auto& level : trace.levels) {
            VolumeBootstrapLevel row{}; row.depth = level.depth;
            std::copy(level.fine_shape.begin(), level.fine_shape.end(), row.fine_shape);
            std::copy(level.coarse_shape.begin(), level.coarse_shape.end(), row.coarse_shape);
            row.iteration_cap = level.iteration_cap; row.charged_iterations = level.charged_iterations;
            row.solve_started = level.solve_started; row.applied = level.applied;
            row.converged = level.converged; row.child_selected = level.child_selected; row.stop = level.stop.c_str();
            o.bootstrap_levels[s].push_back(row);
            if (level.solve_started) { ++tv.actual_levels; tv.started_cap_sum += level.iteration_cap; }
            tv.total_charged_iterations += level.charged_iterations;
        }
        tv.levels = o.bootstrap_levels[s].data(); tv.level_count = o.bootstrap_levels[s].size();
        out.bootstrap_traces[s] = tv;
        for (std::size_t d = 0; d < 3; ++d) {
            v.widths[d] = array(f.widths[d]); v.velocity_real[d] = array(f.velocity_real[d]);
            v.face_velocity_real[d] = array(f.face_velocity_real[d]);
        }
        v.epsilon = array(f.epsilon); v.permeability = array(f.permeability); v.forchheimer = array(f.forchheimer);
        v.temperature = array(f.temperature); v.viscosity = array(f.viscosity);
        v.effective_viscosity = array(f.effective_viscosity); v.density = array(f.density);
        v.u = array(f.u); v.v = array(f.v); v.w = array(f.w); v.pressure = array(f.pressure);
        v.pressure_correction = array(f.pressure_correction); v.d_u = array(f.d_u); v.d_v = array(f.d_v); v.d_w = array(f.d_w);
        v.inlet_velocity = array(f.inlet_velocity); v.inlet_opening = array(f.inlet_opening);
        v.outlet_opening = array(f.outlet_opening); v.outlet_u_fraction = array(f.outlet_u_fraction);
        v.outlet_w_fraction = array(f.outlet_w_fraction); v.fixed_inlet_massflux = array(f.fixed_inlet_massflux);
        v.pressure_real = array(f.pressure_real); v.density_real = array(f.density_real);
        v.speed_real = array(f.speed_real); v.pressure_reference = f.pressure_reference;
        v.last = simple_3d_c_view(f.last); v.legacy = array(f.history.legacy);
        v.local_mass = array(f.history.local_mass); v.global_mass = array(f.history.global_mass);
        for (const auto& h : f.history.momentum) {
            auto& m = o.momentum[s]; m.push_back(static_cast<double>(h.iteration)); m.push_back(h.residual.maximum);
            for (const auto* values : {&h.residual.numerator, &h.residual.denominator, &h.residual.component})
                m.insert(m.end(), values->begin(), values->end());
        }
        v.momentum = array(o.momentum[s]); v.inlet_pressure = pressure(f.inlet_pressure);
        for (const auto& p : f.pressure_iterations) {
            o.pressure[s].push_back({p.stage.c_str(), p.anchor_Pa, p.estimate_Pa2.value_or(0.),
                p.relative_error.value_or(0.), p.target_Pa2.value_or(0.), p.step_fraction.value_or(0.),
                p.estimate_Pa2.has_value(), p.relative_error.has_value(), p.target_Pa2.has_value(),
                p.step_fraction.has_value(), p.method ? p.method->c_str() : nullptr});
        }
        v.pressure_iterations = o.pressure[s].data(); v.pressure_iteration_count = o.pressure[s].size();
        if (f.bootstrap) {
            const auto& b = *f.bootstrap; v.bootstrap.available = 1; v.bootstrap.applied = b.applied;
            v.bootstrap.converged = b.converged; v.bootstrap.iterations = b.iterations;
            std::copy(b.shape.begin(), b.shape.end(), v.bootstrap.shape);
            v.bootstrap.residual = b.residual; v.bootstrap.reason = b.reason.c_str();
        }
        out.thermal_pressure[s] = array(e.pressure[s]); out.hv[s] = array(e.hv[s]);
        out.rho_cp[s] = array(e.rho_cp[s]); out.conductivity[s] = array(e.conductivity[s]);
        for (std::size_t d = 0; d < 3; ++d) {
            out.mass[s][d] = array(e.mass[s][d]); out.face_velocity[s][d] = array(e.face_velocity[s][d]);
        }
        out.inlet_capacity[s] = array(e.inlet_capacity[s]); out.enthalpy[s] = array(e.enthalpy[s]);
        if (e.staggered) {
            const auto& p = e.staggered->projection[s]; const auto& residual = e.staggered->residual[s];
            out.staggered[s] = {1, p.skipped, p.used_bordered_lu, p.cg_iterations, p.rhs_mean, p.residual_relative,
                array(residual.cells), residual.available, residual.sum, residual.maximum, residual.exchange,
                residual.global_ratio, residual.cell_ratio};
        }
        out.pressure_drop[s] = r.pressure_drop[s]; out.outlet_temperature[s] = r.outlet_temperature[s];
        out.inlet_mass[s] = r.inlet_mass[s]; out.duty[s] = r.duty[s];
        out.maximum_mach[s] = r.maximum_mach[s]; out.minimum_pressure[s] = r.minimum_pressure[s];
        out.solid_exchange[s] = r.solid_exchange[s]; out.interior_exchange[s] = r.interior_exchange[s];
        out.physical_mass_in[s] = r.physical_mass_in[s]; out.physical_mass_out[s] = r.physical_mass_out[s];
        out.mass_imbalance[s] = r.mass_imbalance[s]; out.final_conductivity[s] = array(r.final_conductivity[s]);
        out.final_rho_cp[s] = array(r.final_rho_cp[s]); out.inlet_cp[s] = r.inlet_cp[s];
        out.nu_observations[s] = nu_observation_view(r.nu_observations[s]);
    }
    if (e.model_h) {
        out.has_model_h = 1; model_h_c_views::volume(out.model_h, o.finishing, o.linear_steps, *e.model_h);
        out.model_h.dimension = 3; out.model_h.finishing_checks = o.finishing.data();
        out.model_h.finishing_count = o.finishing.size();
    }
    if (e.true_h) { out.has_true_h = 1; out.true_h = enthalpy_c_view(*e.true_h); }
    o.outer_finishing.resize(r.outer.size()); o.outer_linear_steps.resize(r.outer.size());
    o.startup_reasons.resize(r.outer.size());
    for (const auto& h : r.outer) {
        for (std::size_t attempt = 0; attempt < h.model_h_iterations.size(); ++attempt) {
            const auto& settings = h.model_h_iterations[attempt];
            auto rec = model_h_c_views::iteration_record(settings, h.outer_index, attempt);
            if (attempt < h.model_h_coupled_calls.size()) {
                const auto& call = h.model_h_coupled_calls[attempt];
                rec.total_krylov_steps = call.total_krylov_steps;
                rec.max_step_krylov_steps = call.max_step_krylov_steps;
                rec.factorizations = call.factorizations;
                rec.max_step_true_residual = call.max_step_true_residual;
                auto& steps = o.iteration_linear_steps.emplace_back();
                steps.reserve(call.linear_steps.size());
                for (const auto& step : call.linear_steps) {
                    steps.push_back({step.newton_step, step.krylov_steps, static_cast<uint32_t>(step.rebuilt),
                        static_cast<uint32_t>(step.rebuild_reason), step.row_scale_min, step.row_scale_max,
                        step.true_residual, step.alpha, step.factor_nnz});
                }
                rec.linear_steps = steps.data();
                rec.linear_step_count = steps.size();
            }
            o.model_h_iterations.push_back(rec);
        }
        VolumeOuter record{}; record.outer_index = h.outer_index; record.thermal_iterations = h.thermal_iterations;
        record.thermal_residual = h.thermal_residual;
        std::copy(h.temperature_change.begin(), h.temperature_change.end(), record.temperature_change);
        for (std::size_t s = 0; s < 2; ++s) {
            record.inlet_pressure[s] = pressure(h.inlet_pressure[s]);
            record.pressure_reference[s] = h.pressure_reference[s];
            std::copy(h.pressure_range[s].begin(), h.pressure_range[s].end(), record.pressure_range[s]);
        }
        record.thermal_converged = h.thermal_converged; record.coupling_converged = h.coupling_converged;
        record.rejected_startup_iterations = h.rejected_startup_iterations.data();
        record.rejected_startup_count = h.rejected_startup_iterations.size();
        record.startup_total_iterations = h.startup_total_iterations;
        auto& reasons = o.startup_reasons[o.outer.size()];
        for (const auto& reason : h.rejected_startup_reasons) reasons.push_back(reason.c_str());
        record.rejected_startup_reasons = reasons.data();
        if (h.model_h) {
            record.has_model_h = 1; auto& checks = o.outer_finishing[o.outer.size()];
            auto& steps = o.outer_linear_steps[o.outer.size()];
            model_h_c_views::volume(record.model_h, checks, steps, *h.model_h); record.model_h.dimension = 3;
            record.model_h.finishing_checks = checks.data(); record.model_h.finishing_count = checks.size();
        }
        if (h.true_h) { record.has_true_h = 1; record.true_h = enthalpy_c_view(*h.true_h); }
        o.outer.push_back(record);
        o.energy_outer.push_back(h.true_h ? energy_c_view(*h.true_h) : tpmshx_energy_result_v1{});
        auto settings = o.energy_settings;
        settings.available = r.stop != Full3DStop::cancelled && h.true_h && h.true_h->stop != EnthalpyStop::cancelled;
        o.energy_outer_settings.push_back(settings);
    }
    out.outer = o.outer.data(); out.outer_count = o.outer.size();
    for (const auto& f : r.simple_failures) o.failures.push_back(f.c_str());
    out.simple_failures = o.failures.data(); out.simple_failure_count = o.failures.size();
    for (const auto& w : r.warnings) o.warnings.push_back(w.c_str());
    out.warnings = o.warnings.data(); out.warning_count = o.warnings.size();
    for (const auto& w : r.envelope_reasons) o.envelope_reasons.push_back(w.c_str());
    out.envelope_reasons = o.envelope_reasons.data(); out.envelope_reason_count = o.envelope_reasons.size();
    for (const auto& observation : r.range_observations) {
        o.ranges.push_back(range_observation_view(observation));
        o.last_ranges.push_back(last_range_observation_view(observation));
    }
    out.range_observations = o.ranges.data(); out.range_observation_count = o.ranges.size();
    out.energy_imbalance = r.energy_imbalance; out.interior_duty = r.interior_duty;
    out.interior_imbalance = r.interior_imbalance; out.enthalpy_imbalance = r.enthalpy_imbalance;
}
Full3DInput prepared_input(const VolumeInput* in) {
    if (!in) throw std::invalid_argument("null full 3D input");
    if (in->topology > 1 || in->spatial > 1 || in->asymmetric > 1 || in->solve_b > 1)
        throw std::invalid_argument("invalid full 3D topology or flag");
    Full3DInput data;
    data.geometry = {{in->shape[0], in->shape[1], in->shape[2], input(in->widths[0]), input(in->widths[1]), input(in->widths[2])},
        input(in->epsilon), input(in->epsilon_a), input(in->epsilon_b), input(in->permeability), input(in->forchheimer),
        input(in->solid_conductivity), input(in->cell_length), input(in->area_density), input(in->hydraulic_diameter),
        in->reference_cell_length, in->reference_hydraulic_diameter, in->spatial != 0, in->asymmetric != 0};
    data.topology = static_cast<Topology>(in->topology);
    data.solve_b = in->solve_b != 0;
    data.a = side(in->sides[0]);
    data.b = side(in->sides[1]);
    for (std::size_t s = 0; s < 3; ++s) data.sources[s] = input(in->sources[s]);
    return data;
}
template<class Work> decltype(auto) volume_work(Work&& work) {
    try {
        return work();
    } catch (const WaterStateError& e) { throw VolumeError(2, e.what()); }
    catch (const std::invalid_argument& e) { throw VolumeError(1, e.what()); }
    catch (const std::domain_error& e) { throw VolumeError(3, e.what()); }
    catch (const std::exception& e) { throw VolumeError(4, e.what()); }
    catch (...) { throw VolumeError(4, "unknown full 3D run failure"); }
}
}  // namespace

struct SavedVolumeRun::Impl {
    VolumeCallbacks callbacks{};
    Full3DInput data;
    Full3DControl control;
    std::vector<std::vector<double>> storage;
    std::unique_ptr<Full3DRun> run;
    Impl(const VolumeInput* in, const VolumeControl* c, const tpmshx_energy_options_v2* energy,
         const tpmshx_model_h_iteration_options_v1* model_h, const VolumeCallbacks* cb, size_t cpu_threads)
        : data(prepared_input(in)) {
        if (!c) throw std::invalid_argument("null full 3D run controls");
        if (cb) callbacks = *cb;
        control = controls(*c, cb ? &callbacks : nullptr);
        if (model_h) control.model_h_iterations = model_h_c_views::iteration_options(*model_h);
        if (control.model_h_iterations.active() && energy)
            throw std::invalid_argument("model-h controls cannot be combined with EOS energy options");
        if (energy) {
            if (!data.solve_b || (!uses_co2_eos(data.a.fluid) && !uses_co2_eos(data.b.fluid)))
                throw std::invalid_argument("strict full 3D energy controls require the existing two-sided true-h route");
            apply_energy_options(control.enthalpy, *energy);
        }
        if (!cpu_threads) throw std::invalid_argument("CPU thread count must be positive");
        control.enthalpy.cpu_threads = cpu_threads;
        storage.reserve(21);
        auto copy = [&](ArrayView<const double>& field, size_t uniform_cells = 0) {
            if (field.size && !field.data) throw std::invalid_argument("null full 3D input array");
            if (uniform_cells && field.size == 1) storage.emplace_back(uniform_cells, field[0]);
            else if (field.size) storage.emplace_back(field.data, field.data + field.size);
            else storage.emplace_back();
            field = {storage.back().data(), storage.back().size()};
        };
        auto& g = data.geometry;
        for (auto* field : {&g.grid.dx, &g.grid.dy, &g.grid.dz, &g.epsilon, &g.epsilon_a, &g.epsilon_b, &g.permeability,
            &g.forchheimer, &g.solid_conductivity, &g.cell_length,
            &data.a.inlet_opening, &data.a.outlet_opening, &data.b.inlet_opening, &data.b.outlet_opening,
            &data.a.forchheimer_scale_field, &data.b.forchheimer_scale_field})
            copy(*field);
        const size_t uniform_cells = g.spatial ? 0 : g.cell_length.size;
        copy(g.area_density, uniform_cells);
        copy(g.hydraulic_diameter, uniform_cells);
        for (auto& source : data.sources) copy(source);
    }
};

VolumeRaw::~VolumeRaw() = default;
SavedVolumeRun::~SavedVolumeRun() = default;
void SavedVolumeRun::ImplDeleter::operator()(Impl* p) const noexcept { delete p; }

void SavedVolumeRun::initialize(const VolumeInput* in, const VolumeControl* c,
    const tpmshx_energy_options_v2* energy, const tpmshx_model_h_iteration_options_v1* model_h,
    const VolumeHostControl& host, const RunStateRecord* state) {
    volume_work([&] {
        impl_.reset(new Impl(in, c, energy, model_h, &host.callbacks, host.cpu_threads));
        auto& data = impl_->data;
        auto& control = impl_->control;
        if (state) {
            const auto restored = import_full_3d_state(data, control, *state);
            impl_->run = std::make_unique<Full3DRun>(data, control, restored);
        } else {
            impl_->run = std::make_unique<Full3DRun>(data, control);
        }
    });
}

Full3DPhase SavedVolumeRun::phase() const { return impl_->run->phase(); }
VolumeArray SavedVolumeRun::owned_scale_field(size_t side) const noexcept {
    if (!impl_) return {};
    const auto& view = side == 0 ? impl_->data.a.forchheimer_scale_field : impl_->data.b.forchheimer_scale_field;
    return {view.data, view.size};
}
Full3DPhase SavedVolumeRun::advance() { return volume_work([&] { return impl_->run->advance_step(); }); }
Full3DPhase SavedVolumeRun::advance_complete() { return volume_work([&] { return impl_->run->advance(); }); }

int SavedVolumeRun::drive(tpmshx_checkpoint_due_v1 due, void* context) {
    bool advanced=false;
    auto& run=*impl_->run;
    for(;;) {
        const auto current=run.phase();
        if(current==Full3DPhase::completed)return TPMSHX_DRIVE_COMPLETED;
        if(current==Full3DPhase::cancelled)return TPMSHX_DRIVE_CANCELLED;
        if(current==Full3DPhase::failed)throw VolumeError(4,"native run is in the failed phase");
        const bool probe=advanced && due && (current==Full3DPhase::outer_boundary ||
            current==Full3DPhase::ready_to_finish ||
            (current>=Full3DPhase::initial_flow_a && current<=Full3DPhase::post_flow_b));
        if(probe) {
            int decision;
            try { decision=due(context); }
            catch(...) { volume_work([&] {run.publish_checkpoint();}); throw; }
            if(decision!=0) {
                volume_work([&] {run.publish_checkpoint();});
                if(decision==1)return TPMSHX_DRIVE_CHECKPOINT;
                throw VolumeError(4,"checkpoint predicate failed");
            }
        }
        if(due)volume_work([&] {return run.advance_step(false,probe);});
        else advance_complete();
        advanced=true;
    }
}

RunStateRecord SavedVolumeRun::snapshot() const {
    return volume_work([&] { return export_full_3d_state(impl_->data, impl_->control, impl_->run->snapshot()); });
}

std::unique_ptr<VolumeRaw> SavedVolumeRun::transfer() {
    return volume_work([&] {
        auto out = std::make_unique<VolumeRaw>();
        out->buffers = std::make_unique<VolumeBuffers>();
        auto& o = *out->buffers;
        o.result = impl_->run->take_result();
        const auto& r = o.result;
        const auto& e = r.thermal;
        const auto& h = e.true_h;
        const bool completed = r.stop != Full3DStop::cancelled && h && h->stop != EnthalpyStop::cancelled;
        o.energy_settings = energy_settings_c_view(impl_->control.enthalpy, completed);
        if (r.stop != Full3DStop::cancelled) {
            append_property_samples(o.property_sampling, e.property_sampling);
            for (const auto& flow : r.flow) append_property_samples(o.property_sampling, flow.property_sampling);
            append_property_samples(o.property_sampling, r.property_sampling);
        }
        fill(*out, o);
        out->energy_settings = {o.energy_settings, o.energy_settings,
            o.energy_outer_settings.data(), o.energy_outer_settings.size()};
        out->energy_settings.last.available = completed;
        auto& ee = out->energy_evidence;
        if (e.true_h) ee.energy = energy_c_view(*e.true_h);
        ee.available = r.stop != Full3DStop::cancelled && e.true_h && e.true_h->final_audit.has_value();
        if (ee.available) {
            for (std::size_t s = 0; s < 2; ++s) {
                ee.actual_conductivity[s] = array(e.actual_conductivity[s]);
                for (std::size_t f = 0; f < 6; ++f) ee.boundary_power[s][f] = array(e.enthalpy_boundary_power[s][f]);
            }
        }
        ee.outer = o.energy_outer.data();
        ee.outer_count = o.energy_outer.size();
        out->update_scale = energy_update_scale_c_view(
            r.stop == Full3DStop::cancelled ? nullptr : (h ? &*h : nullptr));
        if (r.stop != Full3DStop::cancelled && e.temperature_algorithm && e.physical_audit) {
            out->temperature_ledger = model_enthalpy_c_view(
                *e.physical_audit, e.temperature_cp_coefficients, e.temperature_algorithm->c_str(), 3);
        } else if (r.stop != Full3DStop::cancelled && e.temperature_algorithm) {
            out->temperature_ledger.physical_dimension = 3;
            out->temperature_ledger.algorithm = e.temperature_algorithm->c_str();
        }
        if (r.stop != Full3DStop::cancelled && e.physical_audit) {
            out->heat_ledger = physical_ledger_c_view(*e.physical_audit, 3);
        }
        out->last_ranges = {r.stop == Full3DStop::cancelled ? nullptr : o.last_ranges.data(),
                            r.stop == Full3DStop::cancelled ? 0 : o.last_ranges.size()};
        out->sampling = {o.property_sampling.data(), o.property_sampling.size()};
        out->model_h_iterations = {o.model_h_iterations.data(), o.model_h_iterations.size()};
        return out;
    });
}
}  // namespace tpmshx::stages
