#include "drivers/full_3d_internal.hpp"
#include "flow/checkpoint_flow_3d.hpp"
#include "thermal/model_h_common.hpp"

#include <future>
#include <utility>

namespace tpmshx {
namespace {

using namespace full3d_detail;

struct Runtime {
    const Full3DInput& input;
    const Full3DControl& control;
    Full3DResult result;
    TransportProperties properties;
    RangeRecorder ranges;
    FlowRun flow;
    ThermalRun thermal;
    std::array<Values, 3> previous;

    Runtime(const Full3DInput& i, const Full3DControl& c)
        : input(i), control(c), properties(i), ranges{i, result.range_observations},
          flow(i, c, result, properties, ranges), thermal(i, c, result, properties, ranges) {}

    void initialize() {
        for (std::size_t s = 0; s < 2; ++s) {
            const auto& a = s ? input.b : input.a;
            properties.inlet[s] = properties.evaluator.evaluate(a.fluid, a.inlet_temperature, a.inlet_pressure);
            if (s == 0 || input.solve_b) flow.initialize(s);
            thermal.initialize_side(s);
        }
        thermal.initialize_temperature();
    }
};

// Only the driver publishes a property update. An A checkpoint still owns the
// original thermal arrays, flow B and closure records.
struct PostFlowDraft {
    std::array<Values, 2> conductivity, rho_cp;
    std::vector<PropertySample> sampling;
    std::vector<RangeObservation> observations;
    Full3DFlowState side;

    explicit PostFlowDraft(Runtime& r)
        : conductivity(r.thermal.conductivity), rho_cp(r.thermal.rho_cp),
          sampling(r.result.property_sampling), observations(r.result.range_observations) {
        RangeRecorder ranges{r.input, observations};
        const auto outer = r.result.outer.size() - 1;
        r.thermal.evaluate_properties(outer, true, conductivity, rho_cp, sampling, ranges);
        const auto& b = r.result.flow[1];
        side.density = b.density;
        side.viscosity = b.viscosity;
        side.effective_viscosity.resize(b.effective_viscosity.size());
        side.inlet_velocity = b.inlet_velocity;
        side.pressure_reference = b.pressure_reference;
        side.pressure_iterations = b.pressure_iterations;
        r.flow.prepare(1, outer, r.result.outer.back().inlet_pressure[1], r.thermal.temperature[1], side, ranges);
    }

    void publish(Runtime& r) {
        r.thermal.conductivity = std::move(conductivity);
        r.thermal.rho_cp = std::move(rho_cp);
        r.thermal.finish_deferred_a_density();
        r.result.property_sampling = std::move(sampling);
        r.result.range_observations = std::move(observations);
        auto& b = r.result.flow[1];
        b.temperature = std::move(side.temperature);
        b.density = std::move(side.density);
        b.viscosity = std::move(side.viscosity);
        b.effective_viscosity = std::move(side.effective_viscosity);
        b.inlet_velocity = std::move(side.inlet_velocity);
        b.pressure_reference = side.pressure_reference;
        b.pressure_iterations = std::move(side.pressure_iterations);
        b.property_sampling = std::move(side.property_sampling);
    }
};

constexpr std::array<Values Full3DFlowState::*, 10> writable_flow_fields{
    &Full3DFlowState::u, &Full3DFlowState::v, &Full3DFlowState::w, &Full3DFlowState::pressure,
    &Full3DFlowState::pressure_correction, &Full3DFlowState::d_u, &Full3DFlowState::d_v,
    &Full3DFlowState::d_w, &Full3DFlowState::density, &Full3DFlowState::inlet_velocity
};

using FlowEvent = detail::CheckpointFlowProbe::Event;
void observe_flow(detail::CheckpointFlowProbe* probe, FlowEvent event, std::size_t step = 0) {
    if (probe) probe->observe(probe->context, event, step);
}

struct PrivateFlowB {
    detail::CheckpointFlowProbe* probe;
    Full3DFlowState state;
    std::unique_ptr<Simple3DSolver> simple;
    std::atomic<bool> discard{false}, handoff{false};
    bool polled = false;
    std::vector<unsigned char> polls;
    std::exception_ptr error;
    bool started = false;
    std::future<void> worker;

    explicit PrivateFlowB(detail::CheckpointFlowProbe* p) : probe(p) {}
    static bool cancelled(void* context) {
        auto& b = *static_cast<PrivateFlowB*>(context);
        b.polled = true;
        return b.discard.load();
    }
    ~PrivateFlowB() {
        discard.store(true);
        if (worker.valid()) {
            observe_flow(probe, FlowEvent::discard);
            worker.wait();
        }
    }

    void start(Runtime& r, std::size_t cap, const Full3DFlowState& prepared) {
        worker = std::async(std::launch::async, [this, &r, cap, &prepared] {
            try {
                observe_flow(probe, FlowEvent::setup);
                const auto& published = r.result.flow[1];
                if (discard.load() || handoff.load()) return;
                simple = r.flow.simple[1]->fork_idle();
                observe_flow(probe, FlowEvent::forked);
                for (auto member : writable_flow_fields) {
                    const auto& source = (member == &Full3DFlowState::density || member == &Full3DFlowState::inlet_velocity)
                        ? prepared : published;
                    state.*member = source.*member;
                }
                state.viscosity = prepared.viscosity;
                state.effective_viscosity = prepared.effective_viscosity;
                state.temperature = prepared.temperature;
                state.pressure_reference = prepared.pressure_reference;
                state.bootstrap = published.bootstrap;
                state.bootstrap_trace = published.bootstrap_trace;
                if (discard.load() || handoff.load()) return;
                auto c = r.flow.call_control(1, cap, state);
                c.cancel = cancelled;
                c.progress = nullptr;
                c.context = this;
                r.flow.seed(1, published, state, *simple, c);
                simple->start(material(published, state), ports(published), flow_view(state), c);
                started = true;
                while (!handoff.load() && !discard.load() && simple->phase() == SimplePhase::active) {
                    polled = false;
                    observe_flow(probe, FlowEvent::before_b, polls.size() + 1);
                    simple->advance();
                    polls.push_back(polled);
                    observe_flow(probe, FlowEvent::after_b, polls.size());
                }
            } catch (...) {
                error = std::current_exception();
                observe_flow(probe, FlowEvent::failed, polls.size());
            }
        });
    }

    void join() {
        observe_flow(probe, FlowEvent::before_join);
        handoff.store(true);
        observe_flow(probe, FlowEvent::handoff);
        worker.get();
        observe_flow(probe, FlowEvent::joined);
    }
};

// The public B owner stays at B0 while the driver delivers earlier boundaries.
// At the last private step it adopts the live owner and runs the tail directly.
class CheckpointFlow {
public:
    CheckpointFlow(Runtime& runtime, bool initial, detail::CheckpointFlowProbe* observer)
        : r(runtime), cap(initial ? r.control.initial_simple_iterations : r.control.warm_simple_iterations), probe(observer) {
        if (!initial) {
            try {
                observe_flow(probe, FlowEvent::draft);
                draft = std::make_unique<PostFlowDraft>(r);
            } catch (...) {
                return;
            }
        }
        work = std::make_unique<PrivateFlowB>(probe);
        observe_flow(probe, FlowEvent::launch);
        work->start(r, cap, draft ? draft->side : r.result.flow[1]);
    }

    bool prepare_public_b() {
        if (!work) return false;
        work->join();
        if (!draft) return false;
        draft->publish(r);
        draft.reset();
        return true;
    }

    void public_b_started() {
        if (!work) return;
        if (work->error && !work->started) std::rethrow_exception(work->error);
        if (!work->error && work->polls.empty()) work.reset();
    }

    bool advance_b(const std::string& stage) {
        if (!work) return r.flow.advance(1, stage);
        if (work->error) {
            if (position < work->polls.size()) {
                ++position;
                return r.flow.advance(1, stage);
            }
            if (work->polled && host_cancelled()) return finish_cancel(stage);
            std::rethrow_exception(work->error);
        }
        if (work->polls[position] && host_cancelled()) {
            materialize();
            return finish_cancel(stage);
        }
        ++position;
        if (position < work->polls.size()) return false;
        auto& b = r.result.flow[1];
        for (auto member : writable_flow_fields) b.*member = std::move(work->state.*member);
        r.flow.simple[1] = std::move(work->simple);
        bind(r.flow.call_control(1, cap, b));
        observe_flow(probe, FlowEvent::adopt, position);
        work.reset();
        if (r.flow.simple[1]->phase() == SimplePhase::active) return false;
        r.flow.finish(1, stage);
        return true;
    }

    void materialize() {
        if (!work || work->error || !position) return;
        auto c = r.flow.call_control(1, cap, r.result.flow[1]);
        auto silent = c;
        silent.cancel = nullptr;
        silent.progress = nullptr;
        silent.context = nullptr;
        bind(silent);
        observe_flow(probe, FlowEvent::replay_begin, position);
        for (std::size_t i = 0; i < position; ++i) r.flow.simple[1]->advance();
        bind(c);
        observe_flow(probe, FlowEvent::replay, position);
        work.reset();
    }

private:
    Runtime& r;
    std::size_t cap, position = 0;
    detail::CheckpointFlowProbe* probe;
    std::unique_ptr<PostFlowDraft> draft;
    std::unique_ptr<PrivateFlowB> work;

    bool host_cancelled() const { return r.control.cancel && r.control.cancel(r.control.context); }
    void bind(const Simple3DControl& c) {
        auto& b = r.result.flow[1];
        r.flow.simple[1]->rebind_call(material(b), ports(b), flow_view(b), c);
    }
    bool finish_cancel(const std::string& stage) {
        auto c = r.flow.call_control(1, cap, r.result.flow[1]);
        c.cancel = [](void*) { return true; };
        bind(c);
        return r.flow.advance(1, stage);
    }
};

void validate_continuation(const Full3DInput& input, const Full3DControl& control, const Full3DRunState& state) {
    const auto outer = state.result.outer.size();
    const auto& g = input.geometry.grid;
    const auto n = g.nx * g.ny * g.nz;
    const auto flow_side = active_flow(state.phase);
    const bool initial = initial_flow(state.phase), thermal_active = state.phase == Full3DPhase::thermal_boundary;
    const bool post = flow_side.has_value() && !initial;
    if (!saved_boundary(state.phase) || outer > control.max_outer
        || ((state.phase == Full3DPhase::outer_boundary || thermal_active) && outer == control.max_outer)
        || (initial && outer) || (post && !outer) || (flow_side == 1 && !input.solve_b)
        || (state.phase == Full3DPhase::ready_to_finish && !state.result.outer_ok && outer != control.max_outer)
        || (state.result.outer_ok && state.phase != Full3DPhase::ready_to_finish)
        || state.flow_convergence.has_value() != flow_side.has_value()
        || state.flow_iteration.has_value() != flow_side.has_value() || state.thermal.has_value() != thermal_active)
        throw std::invalid_argument("invalid full 3D continuation position");
    const bool completed = outer && state.result.outer.back().coupling_converged
        && state.result.outer.back().thermal_converged;
    if (state.result.outer_ok != completed
        || state.result.stop != (completed ? Full3DStop::converged : Full3DStop::iteration_limit))
        throw std::invalid_argument("full 3D continuation exit differs from its history");
    const bool expect_coupled = uses_coupled_model_h_route(input, control);
    const auto& gmres_limits = g.nz == 1 ? model_h_common::coupled_gmres_limits_2d : model_h_common::coupled_gmres_limits_3d;
    const auto route_mode = thermal_mode(input, control);
    const auto coupled_total = model_h_3d_budget(control);
    const double coupled_tol = control.model_h_iterations.temperature_tolerance
        ? control.model_h_iterations.temperature_tolerance : .01;
    const double coupled_q_tol = control.model_h_iterations.q_relative_tolerance
        ? control.model_h_iterations.q_relative_tolerance : (g.nz == 1 ? 2e-8 : 1e-4);
    const auto equal_step = [](const ModelHLinearStepRecord& a, const ModelHLinearStepRecord& b) {
        return a.newton_step == b.newton_step && a.krylov_steps == b.krylov_steps
            && a.rebuilt == b.rebuilt && a.rebuild_reason == b.rebuild_reason
            && a.row_scale_min == b.row_scale_min && a.row_scale_max == b.row_scale_max
            && a.true_residual == b.true_residual && a.alpha == b.alpha
            && a.factor_nnz == b.factor_nnz;
    };
    const auto same_model_h_history = [&](const ModelHResult3D& mh, const Full3DOuterRecord& rec,
                                          const ModelHCoupledCallRecord& last_call) {
        const auto expected_stop = rec.thermal_converged ? TemperatureStop::converged : TemperatureStop::budget_exhausted;
        return mh.iterations == rec.thermal_iterations && mh.stop == expected_stop && mh.residual == rec.thermal_residual
            && (!mh.audit_available || mh.audit.boundary_complete == last_call.boundary_complete)
            && mh.total_krylov_steps == last_call.total_krylov_steps
            && mh.max_step_krylov_steps == last_call.max_step_krylov_steps
            && mh.factorizations == last_call.factorizations
            && mh.max_step_true_residual == last_call.max_step_true_residual
            && mh.linear_steps.size() == last_call.linear_steps.size()
            && std::equal(mh.linear_steps.begin(), mh.linear_steps.end(), last_call.linear_steps.begin(), equal_step);
    };
    const auto validate_coupled_call = [&](const ModelHCoupledCallRecord& call, std::size_t call_iters,
                                           std::size_t call_budget, double step_limit, bool allow_empty_handback) {
        if ((call_budget > 0 && call_iters == 0) || call_iters > call_budget)
            throw std::invalid_argument("invalid full 3D continuation coupled call iterations");
        if (call.linear_steps.empty()) {
            if (!(call_budget == 0 && call_iters == 0)
                && !(allow_empty_handback && call_iters == 1 && !call.boundary_complete))
                throw std::invalid_argument("invalid full 3D continuation empty coupled step history");
        } else {
            if (call.linear_steps.size() != call_iters || !call.boundary_complete)
                throw std::invalid_argument("invalid full 3D continuation coupled call steps");
        }
        (void)model_h_common::validate_coupled_linear_steps(
            call.linear_steps, call.total_krylov_steps, call.max_step_krylov_steps,
            call.factorizations, call.max_step_true_residual, step_limit, gmres_limits);
    };
    for (std::size_t i = 0; i < outer; ++i) {
        const auto& rec = state.result.outer[i];
        if (rec.outer_index != i
            || rec.rejected_startup_iterations.size() != rec.rejected_startup_reasons.size()
            || rec.model_h_coupled_calls.size() != (expect_coupled ? rec.model_h_iterations.size() : std::size_t{0}))
            throw std::invalid_argument("invalid full 3D continuation history");
        if (expect_coupled) {
            const bool allow_startup = route_mode == Full3DThermalMode::model_h
                && (input.a.fluid == Fluid::water || input.b.fluid == Fluid::water) && i == 0;
            if (rec.model_h_iterations.size() != rec.rejected_startup_iterations.size() + 1
                || (route_mode == Full3DThermalMode::model_h) != rec.model_h.has_value())
                throw std::invalid_argument("invalid full 3D continuation coupled history count");
            if (!allow_startup && (!rec.rejected_startup_iterations.empty() || rec.startup_total_iterations != 0))
                throw std::invalid_argument("invalid full 3D continuation startup total");
            auto rem = coupled_total, bgt = coupled_total;
            std::size_t sum_rejected = 0;
            double alpha = 1.;
            for (std::size_t attempt = 0; attempt < rec.model_h_iterations.size(); ++attempt) {
                const auto& settings = rec.model_h_iterations[attempt];
                if (settings.max_iterations != bgt || settings.temperature_tolerance != coupled_tol
                    || settings.q_relative_tolerance != coupled_q_tol || settings.total_iteration_budget != coupled_total)
                    throw std::invalid_argument("invalid full 3D continuation coupled history settings");
                const bool is_rejected = attempt < rec.rejected_startup_iterations.size();
                const auto call_iters = is_rejected ? rec.rejected_startup_iterations[attempt] : rec.thermal_iterations;
                if (is_rejected) {
                    const double next_alpha = 0.5 * alpha;
                    if (!allow_startup || !call_iters || call_iters > bgt || call_iters >= rem
                        || next_alpha < water_startup_alpha_min * 0.999999)
                        throw std::invalid_argument("invalid full 3D continuation coupled startup history");
                }
                const auto& call = rec.model_h_coupled_calls[attempt];
                const bool no_temp_update = i == 0
                    ? (std::isinf(rec.temperature_change[0]) && rec.temperature_change[0] > 0.
                       && std::isinf(rec.temperature_change[1]) && rec.temperature_change[1] > 0.
                       && std::isinf(rec.temperature_change[2]) && rec.temperature_change[2] > 0.)
                    : (rec.temperature_change[0] == 0. && rec.temperature_change[1] == 0. && rec.temperature_change[2] == 0.);
                const bool legal_incomp = (!is_rejected) && !rec.thermal_converged && rec.thermal_residual == 0.
                    && !call.boundary_complete && no_temp_update
                    && (!rec.model_h.has_value()
                        || (rec.model_h->stop == TemperatureStop::budget_exhausted
                            && rec.model_h->audit_available && !rec.model_h->audit.boundary_complete))
                    && (i + 1 != outer
                        || (state.result.thermal.physical_audit.has_value()
                            && !state.result.thermal.physical_audit->boundary_complete));
                validate_coupled_call(call, call_iters, bgt, alpha, legal_incomp);
                if (is_rejected) {
                    sum_rejected += call_iters;
                    rem -= call_iters;
                    bgt = 1;
                    alpha *= 0.5;
                } else if (allow_startup) {
                    if (call_iters > rem || rec.startup_total_iterations != sum_rejected + call_iters)
                        throw std::invalid_argument("invalid full 3D continuation startup total");
                }
            }
            const auto& last_call = rec.model_h_coupled_calls.back();
            if (i + 1 == outer && (!state.result.thermal.physical_audit.has_value()
                                   || state.result.thermal.physical_audit->boundary_complete != last_call.boundary_complete))
                throw std::invalid_argument("invalid full 3D continuation physical ledger boundary state");
            if (rec.model_h.has_value()) {
                if (!same_model_h_history(*rec.model_h, rec, last_call))
                    throw std::invalid_argument("invalid full 3D continuation model_h history mismatch");
                if (i + 1 == outer && (!state.result.thermal.model_h.has_value()
                                       || state.result.thermal.model_h->stop != rec.model_h->stop
                                       || !same_model_h_history(*state.result.thermal.model_h, rec, last_call)
                                       || state.result.thermal.model_h->audit_available != rec.model_h->audit_available
                                       || (rec.model_h->audit_available
                                           && state.result.thermal.model_h->audit.boundary_complete != rec.model_h->audit.boundary_complete)))
                    throw std::invalid_argument("invalid full 3D continuation thermal model_h mismatch");
            }
        }
    }
    auto check = [&](const Values& values, std::size_t size, bool positive = false) {
        if (values.size() != size || !finite(values) || (positive && !std::all_of(values.begin(), values.end(), [](double v) { return v > 0.; })))
            throw std::invalid_argument("invalid full 3D continuation field");
    };
    for (std::size_t field = 0; field < 3; ++field) {
        check(state.temperature[field], n, true);
        check(state.previous[field], outer ? n : 0, true);
    }
    for (std::size_t side = 0; side < 2; ++side) {
        check(state.conductivity[side], n, true);
        check(state.rho_cp[side], n, true);
        check(state.hv[side], n);
        const auto& inlet = state.inlet[side];
        for (double value : {inlet.rho, inlet.mu, inlet.k, inlet.cp, inlet.pr, state.hv_ratio[side]})
            if (!(value > 0.) || !std::isfinite(value)) throw std::invalid_argument("invalid full 3D continuation property");
        for (double value : {state.drag_k[side], state.drag_cf[side], state.mass_flux[side], state.dispersion[side]})
            if (value < 0. || !std::isfinite(value)) throw std::invalid_argument("invalid full 3D continuation coefficient");
        const bool active = side == 0 || input.solve_b;
        if (state.simple[side].has_value() != active) throw std::invalid_argument("invalid full 3D continuation owner");
        if (!active) continue;
        const auto& flow = state.result.flow[side];
        const auto& a = side ? input.b : input.a;
        const std::array<ArrayView<const double>, 3> widths{g.dx, g.dy, g.dz};
        for (std::size_t d = 0; d < 3; ++d) {
            const auto expected = widths[a.solver_axes[d]];
            check(flow.widths[d], expected.size, true);
            for (std::size_t j = 0; j < expected.size; ++j)
                if (flow.widths[d][j] != expected[d == 1 && a.direction % 2 ? expected.size - 1 - j : j])
                    throw std::invalid_argument("full 3D continuation grid differs from input");
        }
        const auto sg = grid(flow);
        const auto& geo = input.geometry;
        auto expected_k = to_solver(g, a, geo.permeability), expected_cf = to_solver(g, a, geo.forchheimer);
        for (auto& value : expected_k) value *= a.permeability_scale;
        if (a.forchheimer_scale_field.size) {
            const auto scale_f = to_solver(g, a, a.forchheimer_scale_field);
            for (std::size_t p = 0; p < n; ++p) expected_cf[p] *= scale_f[p];
        } else {
            for (auto& value : expected_cf) value *= a.forchheimer_scale;
        }
        if (flow.epsilon != to_solver(g, a, geo.epsilon) || flow.permeability != expected_k || flow.forchheimer != expected_cf
            || flow.inlet_opening != Values(a.inlet_opening.data, a.inlet_opening.data + a.inlet_opening.size)
            || flow.outlet_opening != Values(a.outlet_opening.data, a.outlet_opening.data + a.outlet_opening.size))
            throw std::invalid_argument("full 3D continuation geometry differs from input");
        if (!(flow.pressure_reference > 0.) || !std::isfinite(flow.pressure_reference))
            throw std::invalid_argument("invalid full 3D continuation pressure reference");
        for (const auto* v : {&flow.epsilon, &flow.permeability, &flow.temperature, &flow.viscosity, &flow.effective_viscosity, &flow.density})
            check(*v, n, true);
        for (const auto* v : {&flow.forchheimer, &flow.pressure, &flow.pressure_correction}) check(*v, n);
        const bool have_real = !initial || (state.phase == Full3DPhase::initial_flow_b && side == 0);
        check(flow.pressure_real, have_real ? n : 0);
        check(flow.density_real, have_real ? n : 0);
        const std::array<std::size_t, 3> faces{(sg.nx + 1) * sg.ny * sg.nz, sg.nx * (sg.ny + 1) * sg.nz, sg.nx * sg.ny * (sg.nz + 1)};
        for (std::size_t d = 0; d < 3; ++d) {
            const Values* velocity[]{&flow.u, &flow.v, &flow.w};
            const Values* diagonal[]{&flow.d_u, &flow.d_v, &flow.d_w};
            check(*velocity[d], faces[d]); check(*diagonal[d], faces[d]);
            check(flow.velocity_real[d], have_real ? n : 0);
            const std::array<std::size_t, 3> physical_faces{(g.nx + 1) * g.ny * g.nz, g.nx * (g.ny + 1) * g.nz, g.nx * g.ny * (g.nz + 1)};
            check(flow.face_velocity_real[d], have_real ? physical_faces[d] : 0);
        }
        for (const auto* v : {&flow.inlet_velocity, &flow.inlet_opening, &flow.outlet_opening, &flow.fixed_inlet_massflux})
            check(*v, sg.nx * sg.nz);
        check(flow.outlet_u_fraction, (sg.nx + 1) * sg.nz);
        check(flow.outlet_w_fraction, sg.nx * (sg.nz + 1));
    }
    if (state.thermal) {
        const auto& run = *state.thermal;
        const auto& e = run.evidence;
        const auto& record = run.record;
        const auto mode = thermal_mode(input, control);
        const bool eos = mode == Full3DThermalMode::true_h;
        const bool model = mode == Full3DThermalMode::model_h;
        const auto owners = run.model_h_2d.has_value() + run.model_h_3d.has_value() + run.enthalpy.has_value();
        if (owners != 1 || e.outer_index != outer || record.outer_index != outer || e.mode != mode
            || (run.enthalpy.has_value() != eos)
            || (run.model_h_2d && (eos || g.nz != 1))
            || (run.model_h_3d && (eos || g.nz <= 1))
            || record.rejected_startup_iterations.size() != record.rejected_startup_reasons.size())
            throw std::invalid_argument("invalid full 3D continuation thermal owner");
        const bool integral = run.model_h_2d.has_value() || run.model_h_3d.has_value();
        const auto total = integral ? model_h_3d_budget(control)
            : (control.model_h_iterations.max_iterations ? control.model_h_iterations.max_iterations : control.thermal_iterations);
        const bool startup = model && (input.a.fluid == Fluid::water || input.b.fluid == Fluid::water) && outer == 0;
        auto remaining = total, budget = eos ? std::size_t{0} : total;
        double expected_alpha = 1.;
        if (record.model_h_iterations.size() != (integral ? record.rejected_startup_iterations.size() + 1 : 0))
            throw std::invalid_argument("invalid full 3D continuation thermal call history");
        for (std::size_t attempt = 0; attempt < record.model_h_iterations.size(); ++attempt) {
            const auto& settings = record.model_h_iterations[attempt];
            const double tolerance = control.model_h_iterations.temperature_tolerance ? control.model_h_iterations.temperature_tolerance : .01;
            const double q_tolerance = control.model_h_iterations.q_relative_tolerance ? control.model_h_iterations.q_relative_tolerance : g.nz == 1 ? 2e-8 : 1e-4;
            if (settings.max_iterations != budget || settings.temperature_tolerance != tolerance
                || settings.q_relative_tolerance != q_tolerance || settings.total_iteration_budget != total)
                throw std::invalid_argument("full 3D continuation thermal settings differ from input");
            if (attempt == record.rejected_startup_iterations.size()) break;
            const auto charged = record.rejected_startup_iterations[attempt];
            const double next_alpha = 0.5 * expected_alpha;
            if (!startup || !run.model_h_3d.has_value() || !charged || charged > budget || charged >= remaining
                || next_alpha < water_startup_alpha_min * 0.999999 || attempt >= record.model_h_coupled_calls.size())
                throw std::invalid_argument("invalid full 3D continuation startup history");
            validate_coupled_call(record.model_h_coupled_calls[attempt], charged, budget, expected_alpha, false);
            remaining -= charged;
            budget = 1;
            expected_alpha = next_alpha;
        }
        if (!integral && !record.rejected_startup_iterations.empty())
            throw std::invalid_argument("invalid full 3D continuation startup history");
        if (record.startup_total_iterations != 0 || run.remaining != remaining || run.budget != budget
            || run.startup_attempt != record.rejected_startup_iterations.size()
            || run.startup_alpha_max != expected_alpha
            || record.model_h_coupled_calls.size() != (integral ? record.rejected_startup_iterations.size() : std::size_t{0}))
            throw std::invalid_argument("invalid full 3D continuation thermal budget");
        for (std::size_t field = 0; field < 3; ++field) {
            check(run.initial[field], n, true);
            check(e.temperature[field], 0);
            if (outer && run.initial[field] != state.previous[field])
                throw std::invalid_argument("full 3D continuation thermal start differs from the previous state");
            if (!outer) {
                const double expected = field == 0 ? input.a.inlet_temperature : field == 1 ? input.b.inlet_temperature
                    : control.initial_solid_temperature.value_or(.5 * (input.a.inlet_temperature + input.b.inlet_temperature));
                if (!std::all_of(run.initial[field].begin(), run.initial[field].end(), [&](double value) { return value == expected; }))
                    throw std::invalid_argument("full 3D continuation initial temperature differs from input");
            }
        }
        const std::array<std::size_t, 3> faces{(g.nx + 1) * g.ny * g.nz, g.nx * (g.ny + 1) * g.nz, g.nx * g.ny * (g.nz + 1)};
        for (std::size_t side = 0; side < 2; ++side) {
            if (e.pressure[side] != state.result.flow[side].pressure_real || e.hv[side] != state.hv[side]
                || e.conductivity[side] != state.conductivity[side] || e.rho_cp[side] != state.rho_cp[side])
                throw std::invalid_argument("full 3D continuation thermal input differs from the current state");
            for (std::size_t d = 0; d < 3; ++d) {
                check(e.face_velocity[side][d], faces[d]);
                check(e.mass[side][d], faces[d]);
            }
            check(e.enthalpy[side], run.enthalpy ? n : 0);
            const auto direction = side ? input.b.direction : input.a.direction;
            const auto patch = direction < 2 ? g.ny * g.nz : direction < 4 ? g.nx * g.nz : g.nx * g.ny;
            check(e.inlet_capacity[side], side == 0 || input.solve_b ? patch : 0);
        }
        const auto empty = [&](const auto& fields) { for (const auto& field : fields) check(field, 0); };
        if (run.model_h_2d) empty(run.model_h_2d->iteration.temperature);
        if (run.model_h_3d) empty(run.model_h_3d->iteration.temperature);
        if (run.enthalpy) empty(run.enthalpy->fields);
    }
    if (outer) {
        const auto& thermal = state.result.thermal;
        if (thermal.outer_index != outer - 1)
            throw std::invalid_argument("full 3D thermal evidence has a different continuation position");
        if ((thermal.mode == Full3DThermalMode::true_h) != thermal.true_h.has_value()
            || (thermal.mode == Full3DThermalMode::model_h) != thermal.model_h.has_value())
            throw std::invalid_argument("full 3D continuation thermal mode differs from its evidence");
        for (const auto& temperature : thermal.temperature) check(temperature, n, true);
        const std::array<std::size_t, 3> faces{(g.nx + 1) * g.ny * g.nz, g.nx * (g.ny + 1) * g.nz, g.nx * g.ny * (g.nz + 1)};
        const bool actual_mass = thermal.mode != Full3DThermalMode::temperature || thermal.temperature_algorithm.has_value();
        for (std::size_t side = 0; side < 2; ++side) {
            check(thermal.hv[side], n);
            check(thermal.conductivity[side], n, true);
            check(thermal.rho_cp[side], n, true);
            const bool active = side == 0 || input.solve_b;
            check(thermal.pressure[side], active ? n : 0, true);
            for (std::size_t d = 0; d < 3; ++d) {
                check(thermal.face_velocity[side][d], faces[d]);
                check(thermal.mass[side][d], actual_mass ? faces[d] : 0);
            }
            check(thermal.enthalpy[side], thermal.true_h ? n : 0);
            if (!thermal.actual_conductivity[side].empty()) check(thermal.actual_conductivity[side], n, true);
        }
    }
}

}  // namespace

std::array<SidePhysics, 2> resolve_full_3d_physics(const Full3DInput& input, const Full3DControl& control) {
    if (!input.solve_b && input.a.fluid == Fluid::sco2)
        throw std::invalid_argument("single-A sCO2 execution is retired");
    const auto mode = thermal_mode(input, control);
    const auto relation = mode == Full3DThermalMode::true_h ? EnergyRelation::eos_h_TP : EnergyRelation::integral_cp_T;
    std::array<SidePhysics, 2> selected;
    for (std::size_t side = 0; side < 2; ++side) {
        const auto fluid = side ? input.b.fluid : input.a.fluid;
        if (side && !input.solve_b) {
            selected[side] = {fluid, EnergyRelation::prescribed_temperature,
                              ConductivitySource::prescribed, HeatTransferSampling::prescribed};
            continue;
        }
        const auto energy = relation == EnergyRelation::eos_h_TP && !uses_co2_eos(fluid)
            ? EnergyRelation::integral_cp_T : relation;
        selected[side] = {fluid, energy,
                          energy == EnergyRelation::eos_h_TP ? ConductivitySource::local_eos : ConductivitySource::outer_transport,
                          uses_co2_eos(fluid) ? HeatTransferSampling::inlet_then_thermal_local_at_inlet_pressure
                                              : fluid == Fluid::air ? HeatTransferSampling::thermal_local_at_current_flow_pressure
                                                                    : HeatTransferSampling::thermal_local_at_inlet_pressure};
    }
    return selected;
}

struct Full3DRun::Impl {
    Full3DInput input;
    Full3DControl control;
    Runtime runtime;
    std::unique_ptr<CheckpointFlow> checkpoint_flow;
    Full3DPhase phase = Full3DPhase::created;
    bool result_taken = false, boundary = true;
    Impl(const Full3DInput& i, const Full3DControl& c) : input(i), control(c), runtime(input, control) {}
};

Full3DRun::Full3DRun(const Full3DInput& input, const Full3DControl& control) {
    validate(input, control);
    impl_ = std::make_unique<Impl>(input, control);
}
Full3DRun::~Full3DRun() = default;
Full3DPhase Full3DRun::phase() const { return impl_->phase; }

Full3DPhase Full3DRun::advance() {
    do { advance_step(true); } while (impl_->phase >= Full3DPhase::initial_flow_a);
    return impl_->phase;
}

Full3DPhase Full3DRun::advance_step() { return advance_step(false); }

void Full3DRun::publish_checkpoint() {
    auto flow = std::move(impl_->checkpoint_flow);
    if (flow && active_flow(impl_->phase) == 1) flow->materialize();
}

Full3DPhase Full3DRun::advance_step(bool drain_flow, bool allow_checkpoint_pair, detail::CheckpointFlowProbe* probe) {
    auto& runtime = impl_->runtime;
    const auto& input = impl_->input;
    const auto& control = impl_->control;
    if (!impl_->boundary) throw std::logic_error("unfinished full 3D step cannot advance");
    if (impl_->phase == Full3DPhase::completed || impl_->phase == Full3DPhase::cancelled) return impl_->phase;
    if (impl_->phase == Full3DPhase::failed) throw std::logic_error("full 3D failed run cannot advance");
    impl_->boundary = false;
    try {
        const auto step = [&] {
            if (impl_->phase == Full3DPhase::created) {
                cancel(control);
                runtime.initialize();
                runtime.flow.start(0, control.initial_simple_iterations);
                impl_->phase = Full3DPhase::initial_flow_a;
                return;
            }
            if (impl_->phase == Full3DPhase::ready_to_finish) {
                runtime.result.post_after_last_thermal = !runtime.result.outer_ok;
                finish_result(input, control, runtime.result, runtime.properties, runtime.thermal, runtime.ranges);
                cancel(control);
                if (control.progress) control.progress(control.context, 100.);
                impl_->phase = Full3DPhase::completed;
                return;
            }
            if (const auto side = active_flow(impl_->phase)) {
                const bool initial = initial_flow(impl_->phase);
                const auto outer = runtime.result.outer.size();
                const std::string stage = initial ? "init" : "outer" + std::to_string(outer - 1);
                const bool eligible = *side == 0 && input.solve_b && control.enthalpy.cpu_threads > 1
                    && !control.simple.progress && !runtime.flow.sequential_large_flow();
                auto& saved = impl_->checkpoint_flow;
                if (allow_checkpoint_pair && eligible && !saved)
                    saved = std::make_unique<CheckpointFlow>(runtime, initial, probe);
                if (drain_flow && eligible) {
                    if (initial) runtime.flow.start(1, control.initial_simple_iterations, nullptr, true);
                    else {
                        runtime.thermal.refresh_properties(outer - 1, true);
                        runtime.flow.refresh(1, outer - 1, runtime.result.outer.back().inlet_pressure[1], runtime.thermal.temperature[1], true);
                    }
                    runtime.flow.advance_pair(stage);
                    if (!initial) runtime.thermal.finish_deferred_a_density();
                } else if (*side == 1 && saved) {
                    if (!saved->advance_b(stage)) return;
                    saved.reset();
                } else if (*side == 0) {
                    observe_flow(probe, FlowEvent::before_a);
                    const bool finished = runtime.flow.advance(0, stage);
                    observe_flow(probe, FlowEvent::after_a);
                    if (!finished) return;
                    const bool prepared = saved && saved->prepare_public_b();
                    if (initial) {
                        if (input.solve_b) {
                            runtime.flow.start(1, control.initial_simple_iterations);
                            if (saved) saved->public_b_started();
                            impl_->phase = Full3DPhase::initial_flow_b;
                            return;
                        }
                    } else {
                        if (!prepared) runtime.thermal.refresh_properties(outer - 1);
                        if (input.solve_b) {
                            if (prepared) runtime.flow.start(1, control.warm_simple_iterations);
                            else runtime.flow.refresh(1, outer - 1, runtime.result.outer.back().inlet_pressure[1], runtime.thermal.temperature[1]);
                            if (saved) saved->public_b_started();
                            impl_->phase = Full3DPhase::post_flow_b;
                            return;
                        }
                    }
                } else if (!runtime.flow.advance(1, stage)) {
                    return;
                }
                if (initial) runtime.ranges.bulk(runtime.properties.inlet);
                impl_->phase = !initial && outer == control.max_outer ? Full3DPhase::ready_to_finish : Full3DPhase::outer_boundary;
                return;
            }
            const auto outer = runtime.result.outer.size();
            if (impl_->phase == Full3DPhase::outer_boundary) {
                cancel(control);
                if (control.outer_iteration) control.outer_iteration(control.context, outer + 1, control.max_outer);
                if (control.progress) control.progress(control.context, 10. + 80. * static_cast<double>(outer) / static_cast<double>(control.max_outer));
                runtime.thermal.begin(outer);
                impl_->phase = Full3DPhase::thermal_boundary;
                return;
            }
            if (!runtime.thermal.advance()) return;
            auto record = std::move(runtime.thermal.pending->record);
            runtime.result.thermal = std::move(runtime.thermal.pending->evidence);
            runtime.thermal.pending.reset();
            cancel(control);
            bool temperature_ok = outer > 0;
            for (std::size_t field = 0; field < 3; ++field) {
                double delta = outer ? 0. : std::numeric_limits<double>::infinity();
                if (outer)
                    for (std::size_t p = 0; p < runtime.thermal.temperature[field].size(); ++p)
                        delta = std::max(delta, std::abs(runtime.thermal.temperature[field][p] - runtime.previous[field][p]));
                record.temperature_change[field] = delta;
                temperature_ok = temperature_ok && delta < control.outer_temperature_tolerance;
                runtime.previous[field] = runtime.thermal.temperature[field];
            }
            record.inlet_pressure = {inlet_state(input.a, runtime.result.flow[0]),
                                     input.solve_b ? inlet_state(input.b, runtime.result.flow[1]) : std::nullopt};
            const bool pressure_ok = std::all_of(record.inlet_pressure.begin(), record.inlet_pressure.end(),
                                                 [](const auto& p) { return !p || p->passed; });
            record.coupling_converged = temperature_ok && pressure_ok && runtime.thermal.last_thermal_was_strict;
            runtime.result.outer.push_back(record);
            if (record.coupling_converged && record.thermal_converged) {
                runtime.result.outer_ok = true;
                runtime.result.stop = Full3DStop::converged;
                impl_->phase = Full3DPhase::ready_to_finish;
                return;
            }
            const std::array<Values, 2> absolute{runtime.result.flow[0].pressure_real, runtime.result.flow[1].pressure_real};
            runtime.properties.check_water(runtime.thermal.temperature, absolute);
            runtime.flow.refresh(0, outer, record.inlet_pressure[0], runtime.thermal.temperature[0]);
            impl_->phase = Full3DPhase::post_flow_a;
        };
        step();
        impl_->boundary = true;
    } catch (const Cancelled&) {
        impl_->checkpoint_flow.reset();
        runtime.result.stop = Full3DStop::cancelled;
        runtime.result.converged = false;
        for (auto& flow : runtime.result.flow)
            if (flow.bootstrap_trace.available && flow.bootstrap_trace.decision == "not-started")
                flow.bootstrap_trace.decision = "cancelled";
        impl_->phase = Full3DPhase::cancelled;
        impl_->boundary = true;
    } catch (...) {
        impl_->checkpoint_flow.reset();
        impl_->phase = Full3DPhase::failed;
        throw;
    }
    return impl_->phase;
}

Full3DRunState Full3DRun::snapshot() const {
    if (!impl_->boundary || !saved_boundary(impl_->phase))
        throw std::logic_error("full 3D snapshot requires a completed iteration boundary");
    const auto& r = impl_->runtime;
    Full3DRunState state;
    state.phase = impl_->phase;
    state.result = r.result;
    state.inlet = r.properties.inlet;
    state.previous = r.previous;
    r.flow.snapshot(state);
    r.thermal.snapshot(state);
    validate_continuation(impl_->input, impl_->control, state);
    return state;
}

Full3DRun::Full3DRun(const Full3DInput& input, const Full3DControl& control, const Full3DRunState& state)
    : Full3DRun(input, control) {
    validate_continuation(input, control, state);
    auto& r = impl_->runtime;
    r.result = state.result;
    r.properties.inlet = state.inlet;
    r.previous = state.previous;
    impl_->phase = state.phase;
    r.thermal.restore_fields(state);
    r.flow.restore(state);
    r.thermal.restore_active(state.thermal);
}

Full3DResult Full3DRun::take_result() {
    if (!impl_->boundary || (impl_->phase != Full3DPhase::completed && impl_->phase != Full3DPhase::cancelled) || impl_->result_taken)
        throw std::logic_error("full 3D result is not available");
    impl_->result_taken = true;
    return std::move(impl_->runtime.result);
}

Full3DResult solve_full_3d(const Full3DInput& input, const Full3DControl& control) {
    Full3DRun run(input, control);
    while (run.phase() != Full3DPhase::completed && run.phase() != Full3DPhase::cancelled) run.advance();
    return run.take_result();
}

}  // namespace tpmshx
