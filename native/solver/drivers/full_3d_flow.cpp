#include "drivers/full_3d_internal.hpp"
#include "tpmshx/port_check.hpp"
#include "tpmshx/model_coefficients.hpp"
#include "thermal/eos_pt_table.hpp"

#include <chrono>
#include <future>
#include <utility>

namespace tpmshx {
namespace full3d_detail {

Values to_solver(const GridView& real, const Full3DSide& side, ArrayView<const double> field) {
    const auto rn = shape(real);
    const std::array<std::size_t, 3> sn{rn[side.solver_axes[0]], rn[side.solver_axes[1]], rn[side.solver_axes[2]]};
    Values out(field.size);
    for (std::size_t i = 0; i < sn[0]; ++i)
        for (std::size_t j = 0; j < sn[1]; ++j)
            for (std::size_t k = 0; k < sn[2]; ++k) {
                std::array<std::size_t, 3> p{};
                p[side.solver_axes[0]] = i;
                p[side.solver_axes[1]] = (side.direction % 2 ? sn[1] - 1 - j : j);
                p[side.solver_axes[2]] = k;
                out[index(sn, i, j, k)] = field[index(rn, p)];
            }
    return out;
}

Values to_real(const GridView& real, const Full3DSide& side, ArrayView<const double> field,
               int staggered_axis, double sign) {
    auto rn = shape(real);
    if (staggered_axis >= 0) ++rn[side.solver_axes[static_cast<std::size_t>(staggered_axis)]];
    const std::array<std::size_t, 3> sn{rn[side.solver_axes[0]], rn[side.solver_axes[1]], rn[side.solver_axes[2]]};
    Values out(field.size);
    for (std::size_t i = 0; i < sn[0]; ++i)
        for (std::size_t j = 0; j < sn[1]; ++j)
            for (std::size_t k = 0; k < sn[2]; ++k) {
                std::array<std::size_t, 3> p{};
                p[side.solver_axes[0]] = i;
                p[side.solver_axes[1]] = (side.direction % 2 ? sn[1] - 1 - j : j);
                p[side.solver_axes[2]] = k;
                out[index(rn, p)] = sign * field[index(sn, i, j, k)];
            }
    return out;
}

Values multiply(ArrayView<const double> a, ArrayView<const double> b) {
    Values out(a.size);
    for (std::size_t p = 0; p < a.size; ++p) out[p] = a[p] * b[p];
    return out;
}

Faces mass_faces(const GridView& g, const Faces& velocity,
                 ArrayView<const double> epsilon, const Values& rho) {
    auto out = empty_faces(g);
    const auto coefficient = multiply(epsilon, view(rho));
    simple_face_mass_flux(3, g, {view(velocity[0]), view(velocity[1]), view(velocity[2])},
                          view(coefficient), {writable(out[0]), writable(out[1]), writable(out[2])});
    return out;
}

Values inlet_capacity(const GridView& g, int direction, const Faces& velocity,
                      ArrayView<const double> epsilon, const Values& rho, double cp) {
    const int axis = direction / 2;
    const bool reverse = direction % 2;
    Values result(rho.size() / shape(g)[axis]);
    boundary(g, axis, reverse, [&](std::size_t q, std::size_t p, std::size_t f, double area) {
        result[q] = epsilon[p] * rho[p] * cp * velocity[axis][f] * area * (reverse ? -1. : 1.);
    });
    return result;
}

std::optional<PressurePortState> inlet_state(const Full3DSide& side, const Full3DFlowState& state) {
    if (side.fluid != Fluid::air) return std::nullopt;
    return inlet_pressure_state(grid(state), view(state.pressure), view(state.inlet_opening),
                                view(state.outlet_opening), state.pressure_reference, side.inlet_pressure);
}

void anchor(const Full3DSide& side, Full3DFlowState& state) {
    if (side.fluid == Fluid::air) return;
    const auto measured = inlet_pressure_state(grid(state), view(state.pressure), view(state.inlet_opening),
                                               view(state.outlet_opening), 0., side.inlet_pressure);
    state.pressure_reference = side.inlet_pressure - measured.realized_Pa;
}

namespace {

Values block_average(const Values& values, const std::array<std::size_t, 3>& n) {
    const std::array<std::size_t, 3> c{n[0] / 2, n[1] / 2, n[2] / 2};
    Values out(c[0] * c[1] * c[2]);
    for (std::size_t i = 0; i < c[0]; ++i)
        for (std::size_t j = 0; j < c[1]; ++j)
            for (std::size_t k = 0; k < c[2]; ++k) {
                double value = 0.;
                for (std::size_t x = 0; x < 2; ++x)
                    for (std::size_t y = 0; y < 2; ++y)
                        for (std::size_t z = 0; z < 2; ++z)
                            value += values[index(n, 2 * i + x, 2 * j + y, 2 * k + z)];
                out[index(c, i, j, k)] = value / 8.;
            }
    return out;
}

Values open_intersections(const Values& fine, const Values& coarse, double lo, double hi) {
    Values f(fine.size() + 1), c(coarse.size() + 1), out(fine.size() * coarse.size());
    std::partial_sum(fine.begin(), fine.end(), f.begin() + 1);
    std::partial_sum(coarse.begin(), coarse.end(), c.begin() + 1);
    for (std::size_t i = 0; i < coarse.size(); ++i)
        for (std::size_t j = 0; j < fine.size(); ++j)
            out[i * fine.size() + j] = std::max(std::min({c[i + 1], f[j + 1], hi}) - std::max({c[i], f[j], lo}), 0.);
    return out;
}

void bootstrap(const Full3DSide& a, const Full3DFlowState& geometry, Full3DFlowState& fine,
               Simple3DSolver& solver, const Simple3DControl& parent, std::size_t iterations,
               Full3DFlowState::BootstrapTrace& trace, std::size_t depth = 1) {
    Full3DFlowState::Bootstrap info;
    const auto fg = grid(geometry);
    const auto fn = shape(fg);
    const std::array<std::size_t, 3> cn{fg.nx / 2, fg.ny / 2, fg.nz / 2};
    info.shape = cn;
    const auto level_index = trace.levels.size();
    trace.levels.emplace_back();
    trace.levels[level_index].depth = depth;
    trace.levels[level_index].fine_shape = fn;
    trace.levels[level_index].coarse_shape = cn;
    trace.levels[level_index].iteration_cap = iterations;
    if (*std::min_element(cn.begin(), cn.end()) < bootstrap_min_coarse_axis) {
        info.reason = "coarse-too-small";
        trace.levels[level_index].stop = info.reason;
        if (depth == 1) trace.decision = info.reason;
        fine.bootstrap = info;
        return;
    }
    try {
        Full3DFlowState c;
        const auto count = cn[0] * cn[1] * cn[2];
        for (std::size_t d = 0; d < 3; ++d) {
            c.widths[d].resize(cn[d]);
            for (std::size_t q = 0; q < cn[d]; ++q) {
                const std::size_t f0 = 2 * q, f1 = (q + 1 == cn[d]) ? fn[d] : (2 * q + 2);
                double w = 0.;
                for (std::size_t idx = f0; idx < f1; ++idx) w += geometry.widths[d][idx];
                c.widths[d][q] = w;
            }
        }
        const auto cg = grid(c);
        c.permeability = block_average(geometry.permeability, fn);
        c.forchheimer = block_average(geometry.forchheimer, fn);
        const double eps_mean = average(geometry.epsilon);
        double variance = 0.;
        for (double v : geometry.epsilon) variance += (v - eps_mean) * (v - eps_mean);
        c.epsilon = std::sqrt(variance / static_cast<double>(geometry.epsilon.size())) > 1e-12
            ? block_average(geometry.epsilon, fn) : Values(count, geometry.epsilon[0]);
        const double rho = average(fine.density), mu = fine.viscosity[0];
        c.density.assign(count, rho);
        c.temperature.assign(count, a.inlet_temperature);
        c.viscosity.assign(count, mu);
        c.effective_viscosity.resize(count);
        for (std::size_t p = 0; p < count; ++p) c.effective_viscosity[p] = mu / c.epsilon[p];
        auto faces = empty_faces(cg);
        c.u = std::move(faces[0]); c.v = std::move(faces[1]); c.w = std::move(faces[2]);
        c.d_u.assign(c.u.size(), 0.); c.d_v.assign(c.v.size(), 0.); c.d_w.assign(c.w.size(), 0.);
        c.pressure.assign(count, 0.); c.pressure_correction.assign(count, 0.);
        const auto xi = port_overlap_1d(cg.dx, a.inlet_rectangle[0], a.inlet_rectangle[1]);
        const auto zi = port_overlap_1d(cg.dz, a.inlet_rectangle[2], a.inlet_rectangle[3]);
        const auto xo = port_overlap_1d(cg.dx, a.outlet_rectangle[0], a.outlet_rectangle[1]);
        const auto zo = port_overlap_1d(cg.dz, a.outlet_rectangle[2], a.outlet_rectangle[3]);
        const auto xu = port_overlap_1d(cg.dx, a.outlet_rectangle[0], a.outlet_rectangle[1], true);
        const auto zw = port_overlap_1d(cg.dz, a.outlet_rectangle[2], a.outlet_rectangle[3], true);
        c.inlet_opening.resize(cg.nx * cg.nz); c.outlet_opening.resize(cg.nx * cg.nz);
        c.outlet_u_fraction.resize((cg.nx + 1) * cg.nz); c.outlet_w_fraction.resize(cg.nx * (cg.nz + 1));
        std::vector<unsigned char> opened(cg.nx * cg.nz);
        for (std::size_t i = 0; i < cg.nx; ++i)
            for (std::size_t k = 0; k < cg.nz; ++k) {
                const auto p = i * cg.nz + k;
                c.inlet_opening[p] = xi[i] * zi[k];
                c.outlet_opening[p] = xo[i] * zo[k];
                opened[p] = c.outlet_opening[p] > 0.;
            }
        for (std::size_t i = 0; i <= cg.nx; ++i)
            for (std::size_t k = 0; k < cg.nz; ++k) c.outlet_u_fraction[i * cg.nz + k] = xu[i] * zo[k];
        for (std::size_t i = 0; i < cg.nx; ++i)
            for (std::size_t k = 0; k <= cg.nz; ++k) c.outlet_w_fraction[i * (cg.nz + 1) + k] = xo[i] * zw[k];
        const auto ox = open_intersections(geometry.widths[0], c.widths[0], a.inlet_rectangle[0], a.inlet_rectangle[1]);
        const auto oz = open_intersections(geometry.widths[2], c.widths[2], a.inlet_rectangle[2], a.inlet_rectangle[3]);
        Values mass_open(fg.nx * fg.nz);
        for (std::size_t i = 0; i < fg.nx; ++i)
            for (std::size_t k = 0; k < fg.nz; ++k) {
                const auto p = i * fg.nz + k;
                mass_open[p] = geometry.inlet_opening[p] > 0.
                    ? geometry.fixed_inlet_massflux[p] * geometry.epsilon[i * fg.ny * fg.nz + k] / geometry.inlet_opening[p] : 0.;
            }
        c.inlet_velocity.resize(cg.nx * cg.nz); c.fixed_inlet_massflux.resize(cg.nx * cg.nz);
        for (std::size_t i = 0; i < cg.nx; ++i)
            for (std::size_t k = 0; k < cg.nz; ++k) {
                double mass = 0.;
                for (std::size_t z = 0; z < fg.nz; ++z) {
                    double integrated = 0.;
                    for (std::size_t x = 0; x < fg.nx; ++x) integrated += ox[i * fg.nx + x] * mass_open[x * fg.nz + z];
                    mass += integrated * oz[k * fg.nz + z];
                }
                const auto p = i * cg.nz + k;
                c.inlet_velocity[p] = mass / (cg.dx[i] * cg.dz[k] * rho * c.epsilon[i * cg.ny * cg.nz + k]);
                c.fixed_inlet_massflux[p] = c.inlet_velocity[p] * rho;
                c.v[i * (cg.ny + 1) * cg.nz + k] = c.inlet_velocity[p];
            }
        Simple3DSolver coarse(cg, {opened.data(), opened.size()});
        auto controls = Full3DControl{}.simple;
        controls.max_iterations = iterations;
        controls.alpha_velocity = parent.alpha_velocity;
        controls.alpha_pressure = parent.alpha_pressure;
        controls.alpha_density = parent.alpha_density;
        controls.ideal_gas = parent.ideal_gas;
        controls.gas_constant = parent.gas_constant;
        controls.pressure_reference_absolute = parent.pressure_reference_absolute;
        controls.adaptive_pressure_tolerance = parent.adaptive_pressure_tolerance;
        controls.cancel = parent.cancel;
        controls.context = parent.context;
        controls.ordering = count >= 16384 ? Simple3DOrdering::red_black : Simple3DOrdering::natural;
        controls.cpu_threads = parent.cpu_threads;
        controls.consistent_pressure_coupling = parent.consistent_pressure_coupling;
        if (controls.ideal_gas && controls.massflux_inlet) coarse.capture_massflux_target(view(c.fixed_inlet_massflux));
        trace.levels[level_index].child_selected = count > bootstrap_auto_cell_threshold;
        if (count > bootstrap_auto_cell_threshold)
            bootstrap(a, c, c, coarse, controls, bootstrap_recursive_iterations, trace, depth + 1);
        try {
            c.last = coarse.solve(material(c), ports(c), flow_view(c), controls);
        } catch (...) {
            trace.levels[level_index].charged_iterations = coarse.charged_iterations();
            trace.levels[level_index].solve_started = coarse.charged_iterations() > 0;
            throw;
        }
        auto& level = trace.levels[level_index];
        level.charged_iterations = c.last.iterations;
        level.converged = c.last.converged;
        level.solve_started = level.charged_iterations > 0;
        level.stop = simple_stop_name(c.last.stop);
        if (c.last.stop == SimpleStop::cancelled) throw Cancelled{};
        if (c.last.stop == SimpleStop::pressure_failure) throw std::runtime_error(c.last.linear.detail);
        Values pin(fg.nx * fg.nz);
        for (std::size_t i = 0; i < fg.nx; ++i)
            for (std::size_t k = 0; k < fg.nz; ++k) pin[i * fg.nz + k] = fine.pressure[(i * fg.ny + fg.ny - 1) * fg.nz + k];
        ThreadPool bpool(std::max<std::size_t>(1, parent.cpu_threads));
        for (std::size_t d = 0; d < 3; ++d) {
            auto from = cn, to = fn;
            ++from[d]; ++to[d];
            Values* dest[]{&fine.u, &fine.v, &fine.w};
            const Values* source[]{&c.u, &c.v, &c.w};
            *dest[d] = prolong(*source[d], from, to, &bpool);
        }
        fine.pressure = prolong(c.pressure, cn, fn, &bpool);
        if (finite(fine.u) && finite(fine.v) && finite(fine.w) && finite(fine.pressure) && finite(fine.density)) {
            for (std::size_t i = 0; i < fg.nx; ++i)
                for (std::size_t k = 0; k < fg.nz; ++k) {
                    const auto p = i * fg.nz + k;
                    if (geometry.outlet_opening[p] > 0.) fine.pressure[(i * fg.ny + fg.ny - 1) * fg.nz + k] = pin[p];
                    fine.v[i * (fg.ny + 1) * fg.nz + k] = fine.inlet_velocity[p];
                }
            solver.refresh_after_seed(material(geometry, fine), ports(geometry), flow_view(fine), parent);
        }
        info.applied = true; info.converged = c.last.converged; info.iterations = c.last.iterations;
        level.applied = true;
        if (!coarse.history().legacy.empty()) info.residual = coarse.history().legacy.back();
    } catch (const Cancelled&) {
        trace.levels[level_index].stop = "cancelled";
        if (depth == 1) trace.decision = "cancelled";
        throw;
    } catch (const std::exception& error) {
        info.reason = "exception:" + std::string(error.what());
        if (trace.levels[level_index].stop == "not-started") trace.levels[level_index].stop = "error";
    }
    if (depth == 1) trace.decision = info.applied ? "applied" : "error";
    fine.bootstrap = std::move(info);
}

}  // namespace

// scipy.ndimage.zoom(order=1, mode='nearest', grid_mode=False): points are
// aligned at the first and last samples, including staggered endpoints.
Values prolong(const Values& v, const std::array<std::size_t, 3>& n,
               const std::array<std::size_t, 3>& target, ThreadPool* pool) {
    const std::size_t total = target[0] * target[1] * target[2];
    Values out(total);
    auto run_slabs = [&](std::size_t i_lo, std::size_t i_hi) {
        for (std::size_t i = i_lo; i < i_hi; ++i)
            for (std::size_t j = 0; j < target[1]; ++j)
                for (std::size_t k = 0; k < target[2]; ++k) {
                    const std::array<std::size_t, 3> p{i, j, k};
                    std::array<std::size_t, 3> lower{}, upper{};
                    std::array<double, 3> fraction{};
                    for (std::size_t d = 0; d < 3; ++d) {
                        const double coordinate = target[d] > 1 ? double(p[d]) * double(n[d] - 1) / double(target[d] - 1) : 0.;
                        lower[d] = static_cast<std::size_t>(std::floor(coordinate));
                        upper[d] = std::min(lower[d] + 1, n[d] - 1);
                        fraction[d] = coordinate - double(lower[d]);
                    }
                    double value = 0.;
                    for (std::size_t x = 0; x < 2; ++x)
                        for (std::size_t y = 0; y < 2; ++y)
                            for (std::size_t z = 0; z < 2; ++z)
                                value += v[index(n, x ? upper[0] : lower[0], y ? upper[1] : lower[1], z ? upper[2] : lower[2])]
                                    * (x ? fraction[0] : 1. - fraction[0])
                                    * (y ? fraction[1] : 1. - fraction[1])
                                    * (z ? fraction[2] : 1. - fraction[2]);
                    out[index(target, p)] = value;
                }
    };
    if (pool && pool->thread_count() > 1 && total >= 32768) pool->parallel_for(0, target[0], 2, run_slabs);
    else run_slabs(0, target[0]);
    return out;
}

FlowRun::FlowRun(const Full3DInput& i, const Full3DControl& c, Full3DResult& r,
                 TransportProperties& p, RangeRecorder& observations)
    : input(i), control(c), result(r), properties(p), ranges(observations) {
    const auto physical = shape(i.geometry.grid);
    for (std::size_t s = 0; s < 2; ++s)
        if (s == 0 || i.solve_b) {
            auto& trace = result.flow[s].bootstrap_trace;
            trace.available = true;
            trace.selected = c.coarse_bootstrap;
            trace.coarse_iteration_cap = c.coarse_iterations;
            trace.policy = c.coarse_bootstrap ? "explicit_on" : "explicit_off";
            trace.decision = c.coarse_bootstrap ? "not-started" : "disabled";
            for (std::size_t d = 0; d < 3; ++d) trace.fine_shape[d] = physical[side(s).solver_axes[d]];
        }
}

void FlowRun::initialize(std::size_t s) {
    const auto& a = side(s);
    auto& state = result.flow[s];
    const auto& geo = input.geometry;
    const auto& g = geo.grid;
    const std::array<ArrayView<const double>, 3> widths{g.dx, g.dy, g.dz};
    for (std::size_t d = 0; d < 3; ++d) {
        const auto w = widths[static_cast<std::size_t>(a.solver_axes[d])];
        state.widths[d] = Values(w.data, w.data + w.size);
        if (d == 1 && a.direction % 2) std::reverse(state.widths[d].begin(), state.widths[d].end());
    }
    const auto sg = grid(state);
    const auto n = sg.nx * sg.ny * sg.nz;
    state.epsilon = to_solver(g, a, geo.epsilon);
    state.permeability = to_solver(g, a, geo.permeability);
    state.forchheimer = to_solver(g, a, geo.forchheimer);
    for (double& value : state.permeability) value *= a.permeability_scale;
    if (a.forchheimer_scale_field.size) {
        const auto scale_f = to_solver(g, a, a.forchheimer_scale_field);
        for (std::size_t p = 0; p < n; ++p) state.forchheimer[p] *= scale_f[p];
    } else {
        for (double& value : state.forchheimer) value *= a.forchheimer_scale;
    }
    const auto seed_drag = [&](const Values& values) {
        if (!geo.spatial) return values[0];
        if ((input.a.forchheimer_scale_field.size != 0 || input.b.forchheimer_scale_field.size != 0)
            && std::all_of(values.begin(), values.end(), [&](double v) { return v == values[0]; }))
            return values[0];
        return average(values);
    };
    drag_k[s] = seed_drag(state.permeability);
    drag_cf[s] = seed_drag(state.forchheimer);
    state.inlet_opening = Values(a.inlet_opening.data, a.inlet_opening.data + a.inlet_opening.size);
    state.outlet_opening = Values(a.outlet_opening.data, a.outlet_opening.data + a.outlet_opening.size);
    const auto xo = port_overlap_1d(sg.dx, a.outlet_rectangle[0], a.outlet_rectangle[1]);
    const auto zo = port_overlap_1d(sg.dz, a.outlet_rectangle[2], a.outlet_rectangle[3]);
    const auto xu = port_overlap_1d(sg.dx, a.outlet_rectangle[0], a.outlet_rectangle[1], true);
    const auto zw = port_overlap_1d(sg.dz, a.outlet_rectangle[2], a.outlet_rectangle[3], true);
    std::vector<unsigned char> opened(state.outlet_opening.size());
    state.outlet_u_fraction.resize((sg.nx + 1) * sg.nz);
    state.outlet_w_fraction.resize(sg.nx * (sg.nz + 1));
    for (std::size_t p = 0; p < opened.size(); ++p) opened[p] = state.outlet_opening[p] > 0.;
    for (std::size_t i = 0; i <= sg.nx; ++i)
        for (std::size_t k = 0; k < sg.nz; ++k) state.outlet_u_fraction[i * sg.nz + k] = xu[i] * zo[k];
    for (std::size_t i = 0; i < sg.nx; ++i)
        for (std::size_t k = 0; k <= sg.nz; ++k) state.outlet_w_fraction[i * (sg.nz + 1) + k] = xo[i] * zw[k];
    state.temperature.assign(n, a.inlet_temperature);
    state.density.assign(n, properties.inlet[s].rho);
    state.viscosity.assign(n, properties.inlet[s].mu);
    state.effective_viscosity.resize(n);
    for (std::size_t p = 0; p < n; ++p) state.effective_viscosity[p] = state.viscosity[p] / state.epsilon[p];
    auto faces = empty_faces(sg);
    state.u = std::move(faces[0]); state.v = std::move(faces[1]); state.w = std::move(faces[2]);
    state.d_u.assign(state.u.size(), 0.); state.d_v.assign(state.v.size(), 0.); state.d_w.assign(state.w.size(), 0.);
    state.pressure.assign(n, 0.); state.pressure_correction.assign(n, 0.);
    state.inlet_velocity.resize(sg.nx * sg.nz); state.fixed_inlet_massflux.resize(sg.nx * sg.nz);
    for (std::size_t i = 0; i < sg.nx; ++i)
        for (std::size_t k = 0; k < sg.nz; ++k) {
            const auto p = i * sg.nz + k;
            state.inlet_velocity[p] = state.inlet_opening[p] * a.inlet_velocity;
            state.fixed_inlet_massflux[p] = state.inlet_velocity[p] * properties.inlet[s].rho;
            state.v[i * (sg.ny + 1) * sg.nz + k] = state.inlet_velocity[p];
        }
    mass_flux[s] = properties.inlet[s].rho * a.inlet_velocity;
    const double drag = properties.inlet[s].mu * mass_flux[s] / std::max(drag_k[s], 1e-16)
        + drag_cf[s] * mass_flux[s] * mass_flux[s];
    if (a.fluid == Fluid::air)
        state.pressure_reference = pressure_initial_reference(
            predict_outlet_p_sq(a.inlet_pressure, a.inlet_temperature, drag, sum(sg.dy)),
            a.inlet_pressure, state.pressure_iterations);
    else
        state.pressure_reference = std::max(a.inlet_pressure - drag * sum(sg.dy) / properties.inlet[s].rho, 1e4);
    simple[s] = std::make_unique<Simple3DSolver>(sg, ArrayView<const unsigned char>{opened.data(), opened.size()});
    record_property_samples(state.property_sampling, s, -1, "flow",
                            a.fluid == Fluid::air ? "ideal_gas" : uses_co2_eos(a.fluid) ? "HEOS" : "model_resource",
                            "inlet", a.fluid == Fluid::air ? "current_SIMPLE_absolute" : "inlet",
                            a.fluid == Fluid::air ? "local_evaluation" : "scalar_evaluation", {"density"});
    record_property_samples(state.property_sampling, s, -1, "flow",
                            uses_co2_eos(a.fluid) ? "HEOS" : "model_resource",
                            "inlet", "inlet", "scalar_evaluation", {"viscosity"});
}

Simple3DControl FlowRun::call_control(std::size_t s, std::size_t cap, const Full3DFlowState& state) const {
    auto c = control.simple;
    c.max_iterations = cap;
    c.ideal_gas = side(s).fluid == Fluid::air;
    c.pressure_reference_absolute = state.pressure_reference;
    c.cancel = control.cancel;
    c.context = control.context;
    const auto& g = input.geometry.grid;
    const std::size_t n = g.nx * g.ny * g.nz;
    if (n >= 8192 && !c.second_order_upwind) {
        c.consistent_pressure_coupling = true;
        if (c.alpha_velocity == 0.5 && c.alpha_pressure == 0.2) {
            c.alpha_velocity = 0.7;
            c.alpha_pressure = 0.8;
            c.alpha_density = 0.45;
        }
    }
    const std::size_t total_threads = std::max<std::size_t>(1, control.enthalpy.cpu_threads);
    c.cpu_threads = (input.solve_b && !sequential_large_flow())
        ? std::max<std::size_t>(1, total_threads / 2)
        : total_threads;
    return c;
}

void FlowRun::seed(std::size_t s, const Full3DFlowState& geometry, Full3DFlowState& state,
                   Simple3DSolver& solver, const Simple3DControl& c) const {
    if (control.coarse_bootstrap && solver.history().legacy.empty() && !state.bootstrap) {
        if (c.ideal_gas && c.massflux_inlet) solver.capture_massflux_target(view(geometry.fixed_inlet_massflux));
        bootstrap(side(s), geometry, state, solver, c, control.coarse_iterations, state.bootstrap_trace);
    }
}

void FlowRun::start(std::size_t s, std::size_t cap, const Simple3DRunState* saved, bool worker) {
    auto& v = result.flow[s];
    auto c = call_control(s, cap, v);
    if (!saved) seed(s, v, v, *simple[s], c);
    if (worker) {
        stop_second.store(false);
        c.cancel = [](void* context) { return static_cast<std::atomic<bool>*>(context)->load(); };
        c.context = &stop_second;
    }
    if (saved) simple[s]->restore_active(material(v), ports(v), flow_view(v), c, *saved);
    else simple[s]->start(material(v), ports(v), flow_view(v), c);
    if (simple[s]->phase() == SimplePhase::cancelled) throw Cancelled{};
}

bool FlowRun::advance(std::size_t s, const std::string& stage) {
    if (simple[s]->phase() == SimplePhase::active && simple[s]->advance() == SimplePhase::active) return false;
    finish(s, stage);
    return true;
}

void FlowRun::finish(std::size_t s, const std::string& stage) {
    auto& v = result.flow[s];
    const auto& a = side(s);
    v.last = simple[s]->take_result();
    if (v.last.stop == SimpleStop::cancelled) throw Cancelled{};
    if (v.last.stop == SimpleStop::pressure_failure)
        throw std::runtime_error("full 3D SIMPLE pressure solve failed: " + v.last.linear.detail);
    anchor(a, v);
    v.history = simple[s]->history();
    if (!v.last.converged)
        result.simple_failures.push_back(std::string(s ? "B@" : "A@") + stage + "[" + simple_stop_name(v.last.stop) + "]");
    detail::update_real(input.geometry.grid, a, v);
    v.inlet_pressure = inlet_state(a, v);
}

void FlowRun::drain(std::size_t s) {
    while (simple[s]->phase() == SimplePhase::active) simple[s]->advance();
}

void FlowRun::advance_pair(const std::string& stage) {
    auto second = std::async(std::launch::async, [this] { drain(1); });
    try {
        drain(0);
        finish(0, stage);
        if (control.cancel) {
            while (second.wait_for(std::chrono::milliseconds(20)) != std::future_status::ready)
                cancel(control);
        }
        second.get();
    } catch (...) {
        stop_second.store(true);
        if (second.valid()) second.wait();
        throw;
    }
    finish(1, stage);
}

void FlowRun::refresh(std::size_t s, std::size_t outer, const std::optional<PressurePortState>& pressure,
                      const Values& temperature, bool worker) {
    prepare(s, outer, pressure, temperature, result.flow[s], ranges);
    start(s, control.warm_simple_iterations, nullptr, worker);
}

void FlowRun::prepare(std::size_t s, std::size_t outer, const std::optional<PressurePortState>& pressure,
                      const Values& temperature, Full3DFlowState& flow, RangeRecorder& observations) {
    const auto& a = side(s);
    const auto& geometry = result.flow[s];
    const auto& g = input.geometry.grid;
    const bool air = a.fluid == Fluid::air;
    const bool local_sco2 = s == 0 && a.fluid == Fluid::sco2 && control.sco2_local_pressure_a;
    flow.property_sampling.clear();
    const auto sample_index = static_cast<std::int64_t>(outer);
    const char* provider = uses_co2_eos(a.fluid) ? "HEOS" : "model_resource";
    record_property_samples(flow.property_sampling, s, sample_index, "flow_post", air ? "ideal_gas" : provider,
                            "current_thermal_return", air ? "current_SIMPLE_absolute" : local_sco2 ? "previous_SIMPLE_absolute" : "inlet",
                            air ? "local_evaluation" : outer ? "relax_0.6" : "local_evaluation", {"density"});
    record_property_samples(flow.property_sampling, s, sample_index, "flow_post", provider,
                            "current_thermal_return", local_sco2 ? "previous_SIMPLE_absolute" : "inlet",
                            outer && !air ? "relax_0.6" : "local_evaluation", {"viscosity"});
    auto next_temperature = to_solver(g, a, view(temperature));
    const auto local_grid = grid(geometry);
    observations.property(s, "property", "property-refresh", "solver-cell(cross1,stream,cross2)",
                          {local_grid.nx, local_grid.ny, local_grid.nz}, view(next_temperature), air ? 2 : 3);
    Values rho_new(flow.density.size()), mu_new(flow.viscosity.size());
    const auto physical_shape = shape(g);
    if (!local_sco2) properties.prefetch_parallel(s, temperature, control.enthalpy.cpu_threads);
    if (local_sco2 && rho_new.size() >= 8192 && control.enthalpy.cpu_threads > 1) {
        const std::size_t lanes = std::min<std::size_t>(control.enthalpy.cpu_threads, 16);
        std::vector<std::exception_ptr> errors(lanes);
        ThreadPool pool(lanes);
        double t_min = next_temperature[0], t_max = next_temperature[0];
        double p_min = flow.pressure_reference + geometry.pressure[0], p_max = p_min;
        for (std::size_t p = 1; p < rho_new.size(); ++p) {
            t_min = std::min(t_min, next_temperature[p]);
            t_max = std::max(t_max, next_temperature[p]);
            const double ap = flow.pressure_reference + geometry.pressure[p];
            p_min = std::min(p_min, ap);
            p_max = std::max(p_max, ap);
        }
        EosPtTable tbl;
        const bool have_tbl = tbl.build_transport(a.fluid, t_min, t_max, p_min, p_max, pool, 513, 9);
        pool.parallel_for_chunks(0, rho_new.size(), 1024, [&](std::size_t lo, std::size_t hi, std::size_t lane) {
            try {
                PropertyEvaluator local;
                for (std::size_t p = lo; p < hi; ++p) {
                    const double absolute = flow.pressure_reference + geometry.pressure[p];
                    FluidProperties property{};
                    if (!have_tbl || !tbl.lookup_transport(next_temperature[p], absolute, property))
                        property = local.transport(a.fluid, next_temperature[p], absolute);
                    rho_new[p] = property.rho;
                    mu_new[p] = property.mu;
                }
            } catch (...) {
                if (!errors[lane]) errors[lane] = std::current_exception();
            }
        });
        for (auto& err : errors) if (err) std::rethrow_exception(err);
    } else {
        for (std::size_t p = 0; p < rho_new.size(); ++p) {
            const double absolute = flow.pressure_reference + geometry.pressure[p];
            FluidProperties property;
            if (local_sco2) property = properties.evaluator.transport(a.fluid, next_temperature[p], absolute);
            else {
                std::array<std::size_t, 3> cell{};
                const auto stream = (p / local_grid.nz) % local_grid.ny;
                cell[a.solver_axes[0]] = p / (local_grid.ny * local_grid.nz);
                cell[a.solver_axes[1]] = a.direction % 2 ? local_grid.ny - 1 - stream : stream;
                cell[a.solver_axes[2]] = p % local_grid.nz;
                property = properties.sample(s, index(physical_shape, cell), temperature);
            }
            rho_new[p] = air ? absolute / (model_coefficients::envelope_r_air * next_temperature[p]) : property.rho;
            mu_new[p] = property.mu;
        }
    }
    if (s == 0) {
        flow.temperature = next_temperature;
        if (air) flow.viscosity = mu_new;
    }
    double prop_relax = outer ? .6 : 1.;
    if (outer >= 1 && rho_new.size() >= 8192) {
        prop_relax = .75;
        if (outer >= 2 && !result.outer.empty()) {
            const auto& dt = result.outer.back().temperature_change;
            const double max_dt = std::max({dt[0], dt[1], dt[2]});
            if (std::isfinite(max_dt) && max_dt < 2.0) prop_relax = 1.0;
        }
    }
    const double keep_relax = 1. - prop_relax;
    for (std::size_t p = 0; p < rho_new.size(); ++p) {
        flow.density[p] = prop_relax * rho_new[p] + keep_relax * flow.density[p];
        flow.viscosity[p] = prop_relax * mu_new[p] + keep_relax * flow.viscosity[p];
    }
    for (std::size_t p = 0; p < flow.viscosity.size(); ++p)
        flow.effective_viscosity[p] = flow.viscosity[p] / geometry.epsilon[p];
    const auto sg = grid(geometry);
    if (!air)
        for (std::size_t i = 0; i < sg.nx; ++i)
            for (std::size_t k = 0; k < sg.nz; ++k) {
                const auto face = i * sg.nz + k;
                flow.inlet_velocity[face] = geometry.fixed_inlet_massflux[face] / std::max(flow.density[(i * sg.ny) * sg.nz + k], 1e-9);
            }
    if (air) {
        if (control.pressure_shooting)
            flow.pressure_reference = pressure_shooting_reference(*pressure, flow.pressure_iterations);
        else {
            const double mean = cell_average(g, temperature);
            observations.property(s, "property", "property-refresh", "mean", {}, {&mean, 1}, 2);
            const double mu = properties.evaluator.transport(a.fluid, mean, a.inlet_pressure).mu;
            record_property_samples(flow.property_sampling, s, sample_index, "pressure_seed", provider,
                                    "volume_mean_current_thermal_return", "inlet", "scalar_evaluation", {"viscosity"});
            const double drag = mu * mass_flux[s] / std::max(drag_k[s], 1e-16) + drag_cf[s] * mass_flux[s] * mass_flux[s];
            flow.pressure_reference = pressure_initial_reference(
                predict_outlet_p_sq(a.inlet_pressure, mean, drag, sum(sg.dy)),
                a.inlet_pressure, flow.pressure_iterations);
        }
    } else if (s == 0) {
        const double mean = cell_average(g, temperature);
        observations.property(s, "property", "property-refresh", "mean", {}, {&mean, 1}, 2);
        if (a.fluid == Fluid::water) properties.evaluator.check_water(mean, a.inlet_pressure);
        const double mu = properties.evaluator.transport(a.fluid, mean, a.inlet_pressure).mu;
        record_property_samples(flow.property_sampling, s, sample_index, "pressure_seed", provider,
                                "volume_mean_current_thermal_return", "inlet", "scalar_evaluation", {"viscosity"});
        const double drag = mu * mass_flux[s] / std::max(drag_k[s], 1e-16) + drag_cf[s] * mass_flux[s] * mass_flux[s];
        if (local_sco2) {
            const double rho = std::max(cell_average(sg, flow.density), 1e-9);
            const double outlet = a.inlet_pressure - drag * sum(sg.dy) / rho;
            if (outlet <= model_coefficients::pressure_floor_pa) {
                const std::string message = "A-side local-pressure sCO2 property experiment has an inadmissible 1D D-F pressure seed; this approximation does not establish physical choking";
                if (control.envelope_mode == 0) throw ChokedFlowError(message);
                if (control.envelope_mode == 1) result.warnings.push_back(message);
            }
            flow.pressure_reference = std::max(outlet, model_coefficients::pressure_floor_pa);
        } else {
            flow.pressure_reference = std::max(a.inlet_pressure - drag * sum(sg.dy) / properties.inlet[s].rho, 1e4);
        }
    }
    if (s == 1) {
        flow.temperature = std::move(next_temperature);
        if (air) {
            flow.viscosity = std::move(mu_new);
            for (std::size_t p = 0; p < flow.viscosity.size(); ++p)
                flow.effective_viscosity[p] = flow.viscosity[p] / geometry.epsilon[p];
        }
    }
}

void FlowRun::snapshot(Full3DRunState& state) const {
    state.drag_k = drag_k; state.drag_cf = drag_cf; state.mass_flux = mass_flux;
    const auto flow = active_flow(state.phase);
    for (std::size_t side = 0; side < 2; ++side) {
        if (flow == side) {
            auto active = simple[side]->snapshot_active();
            state.simple[side] = std::move(active.owner);
            state.flow_convergence = std::move(active.convergence);
            state.flow_iteration = std::move(active.result);
        } else if (simple[side]) {
            state.simple[side] = simple[side]->snapshot();
        }
    }
}

void FlowRun::restore(const Full3DRunState& state) {
    drag_k = state.drag_k; drag_cf = state.drag_cf; mass_flux = state.mass_flux;
    const auto active = active_flow(state.phase);
    for (std::size_t side = 0; side < 2; ++side)
        if (state.simple[side]) {
            auto& flow = result.flow[side];
            const auto sg = grid(flow);
            std::vector<unsigned char> opened(flow.outlet_opening.size());
            for (std::size_t j = 0; j < opened.size(); ++j) opened[j] = flow.outlet_opening[j] > 0.;
            simple[side] = std::make_unique<Simple3DSolver>(sg, ArrayView<const unsigned char>{opened.data(), opened.size()});
            if (active == side) {
                Simple3DRunState saved;
                saved.owner = *state.simple[side];
                saved.convergence = *state.flow_convergence;
                saved.result = *state.flow_iteration;
                saved.fields = {flow.u, flow.v, flow.w, flow.pressure, flow.pressure_correction,
                                flow.d_u, flow.d_v, flow.d_w, flow.density, flow.inlet_velocity};
                start(side, initial_flow(state.phase) ? control.initial_simple_iterations : control.warm_simple_iterations, &saved);
            } else {
                simple[side]->restore(*state.simple[side]);
            }
        }
}

}  // namespace full3d_detail

namespace detail {
void update_real(const GridView& real, const Full3DSide& side, Full3DFlowState& state) {
    using namespace full3d_detail;
    const auto g = grid(state);
    const auto sn = shape(g);
    const std::size_t count = g.nx * g.ny * g.nz;
    const Values* components[]{&state.u, &state.v, &state.w};
    for (std::size_t d = 0; d < 3; ++d) {
        const double sign = (d == 1 && side.direction % 2) ? -1. : 1.;
        const auto real_axis = static_cast<std::size_t>(side.solver_axes[d]);
        state.face_velocity_real[real_axis] = to_real(real, side, view(*components[d]), static_cast<int>(d), sign);
        Values cc(count);
        auto fs = sn;
        ++fs[d];
        for (std::size_t i = 0; i < g.nx; ++i)
            for (std::size_t j = 0; j < g.ny; ++j)
                for (std::size_t k = 0; k < g.nz; ++k) {
                    std::array<std::size_t, 3> p{i, j, k}, next = p;
                    ++next[d];
                    cc[index(sn, p)] = .5 * ((*components[d])[index(fs, p)] + (*components[d])[index(fs, next)]);
                }
        state.velocity_real[real_axis] = to_real(real, side, view(cc), -1, sign);
    }
    Values absolute = state.pressure;
    for (double& p : absolute) p += state.pressure_reference;
    state.pressure_real = to_real(real, side, view(absolute));
    state.density_real = to_real(real, side, view(state.density));
}

void balance_outflow(const GridView& g, int direction, std::array<std::vector<double>, 3>& velocity,
                     const std::vector<double>& coefficient) {
    using namespace full3d_detail;
    const int axis = direction / 2;
    const bool reverse = direction % 2;
    double low = 0., high = 0.;
    boundary(g, axis, false, [&](std::size_t, std::size_t p, std::size_t f, double area) {
        low += coefficient[p] * velocity[axis][f] * area;
    });
    boundary(g, axis, true, [&](std::size_t, std::size_t p, std::size_t f, double area) {
        high += coefficient[p] * velocity[axis][f] * area;
    });
    const double inlet = reverse ? high : low, outlet = reverse ? low : high;
    if (std::abs(outlet) < 1e-12 * (std::abs(inlet) + 1e-30)) return;
    const double scale = inlet / outlet;
    if (!std::isfinite(scale) || scale <= 0.) return;
    boundary(g, axis, !reverse, [&](std::size_t, std::size_t, std::size_t f, double) { velocity[axis][f] *= scale; });
}
}  // namespace detail

const char* port_check::energy_error(const GridView& g, const Full3DSide& side,
                                     const std::array<std::vector<double>, 3>& mass) {
    using namespace full3d_detail;
    const auto counts = shape(g);
    const char* error = nullptr;
    for (int axis = 0; axis < 3; ++axis)
        for (bool high : {false, true})
            boundary(g, axis, high, [&](std::size_t, std::size_t p, std::size_t f, double) {
                if (error) return;
                const double flux = mass[axis][f];
                const bool inlet = high == static_cast<bool>(side.direction % 2);
                const auto face = port_check::inspect(high ? flux : -flux, axis == side.direction / 2, inlet, [&] {
                    const std::array<std::size_t, 3> coord{p / (g.ny * g.nz), (p / g.nz) % g.ny, p % g.nz};
                    const auto q = coord[side.solver_axes[0]] * counts[side.solver_axes[2]] + coord[side.solver_axes[2]];
                    return (inlet ? side.inlet_opening : side.outlet_opening)[q];
                });
                error = face.energy_error(3);
            });
    return error;
}

}  // namespace tpmshx
