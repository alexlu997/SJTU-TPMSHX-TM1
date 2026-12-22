#include "drivers/full_3d_internal.hpp"

#include <algorithm>

namespace tpmshx::full3d_detail {
namespace {

std::vector<std::array<std::size_t, 3>> build_fmg_shapes(const std::array<std::size_t, 3>& fn) {
    std::vector<std::array<std::size_t, 3>> shapes;
    std::array<std::size_t, 3> cur = fn;
    while (cur[0] * cur[1] * cur[2] > 16384 && (cur[0] >= 12 || cur[1] >= 12 || cur[2] >= 8)) {
        std::array<std::size_t, 3> next = cur;
        if (next[0] >= 12) next[0] /= 2;
        if (next[1] >= 12) next[1] /= 2;
        if (next[2] >= 8) next[2] /= 2;
        if (next == cur || next[2] <= 1) break;
        shapes.push_back(next);
        cur = next;
    }
    return shapes;
}

struct CoarseLevelGrid {
    std::array<std::size_t, 3> cn{};
    std::array<std::vector<std::size_t>, 3> bounds;
    std::array<Values, 3> widths;

    GridView grid_view() const {
        return {cn[0], cn[1], cn[2], view(widths[0]), view(widths[1]), view(widths[2])};
    }
    std::size_t cells() const { return cn[0] * cn[1] * cn[2]; }
};

CoarseLevelGrid build_coarse_level(const GridView& fg, const std::array<std::size_t, 3>& cn) {
    CoarseLevelGrid lvl;
    lvl.cn = cn;
    const std::array<std::size_t, 3> fn{fg.nx, fg.ny, fg.nz};
    const std::array<ArrayView<const double>, 3> fw{fg.dx, fg.dy, fg.dz};
    for (std::size_t d = 0; d < 3; ++d) {
        lvl.bounds[d].resize(cn[d] + 1);
        lvl.widths[d].resize(cn[d]);
        for (std::size_t q = 0; q <= cn[d]; ++q) lvl.bounds[d][q] = (fn[d] * q) / cn[d];
        for (std::size_t q = 0; q < cn[d]; ++q) {
            double w = 0.;
            for (std::size_t idx = lvl.bounds[d][q]; idx < lvl.bounds[d][q + 1]; ++idx) w += fw[d][idx];
            lvl.widths[d][q] = w;
        }
    }
    return lvl;
}

std::array<Faces, 2> coarsen_face_mass_fluxes(
    const std::array<std::size_t, 3>& fn, const CoarseLevelGrid& lvl,
    const std::array<Faces, 2>& fine_mass, ThreadPool& pool) {
    const auto cg = lvl.grid_view();
    const auto& cn = lvl.cn;
    const auto& bounds = lvl.bounds;
    std::array<Faces, 2> cmass{empty_faces(cg), empty_faces(cg)};
    for (std::size_t s = 0; s < 2; ++s) {
        pool.parallel_for(0, cn[0] + 1, 2, [&](std::size_t I_lo, std::size_t I_hi) {
            for (std::size_t I = I_lo; I < I_hi; ++I) {
                const std::size_t fi = bounds[0][I];
                for (std::size_t J = 0; J < cn[1]; ++J)
                    for (std::size_t K = 0; K < cn[2]; ++K) {
                        double m = 0.;
                        for (std::size_t j = bounds[1][J]; j < bounds[1][J + 1]; ++j)
                            for (std::size_t k = bounds[2][K]; k < bounds[2][K + 1]; ++k)
                                m += fine_mass[s][0][(fi * fn[1] + j) * fn[2] + k];
                        cmass[s][0][(I * cn[1] + J) * cn[2] + K] = m;
                    }
            }
        });
        pool.parallel_for(0, cn[0], 2, [&](std::size_t I_lo, std::size_t I_hi) {
            for (std::size_t I = I_lo; I < I_hi; ++I) {
                for (std::size_t J = 0; J <= cn[1]; ++J) {
                    const std::size_t fj = bounds[1][J];
                    for (std::size_t K = 0; K < cn[2]; ++K) {
                        double m = 0.;
                        for (std::size_t i = bounds[0][I]; i < bounds[0][I + 1]; ++i)
                            for (std::size_t k = bounds[2][K]; k < bounds[2][K + 1]; ++k)
                                m += fine_mass[s][1][(i * (fn[1] + 1) + fj) * fn[2] + k];
                        cmass[s][1][(I * (cn[1] + 1) + J) * cn[2] + K] = m;
                    }
                }
                for (std::size_t J = 0; J < cn[1]; ++J)
                    for (std::size_t K = 0; K <= cn[2]; ++K) {
                        const std::size_t fk = bounds[2][K];
                        double m = 0.;
                        for (std::size_t i = bounds[0][I]; i < bounds[0][I + 1]; ++i)
                            for (std::size_t j = bounds[1][J]; j < bounds[1][J + 1]; ++j)
                                m += fine_mass[s][2][(i * fn[1] + j) * (fn[2] + 1) + fk];
                        cmass[s][2][(I * cn[1] + J) * (cn[2] + 1) + K] = m;
                    }
            }
        });
    }
    return cmass;
}

bool prepare_coarse_temperatures(bool have_prev, const std::array<Values, 3>& prev_t,
                                 const std::array<std::size_t, 3>& prev_shape,
                                 const std::array<std::size_t, 3>& cn,
                                 const Full3DInput& input, double t_lo, double t_hi,
                                 std::array<Values, 3>& out) {
    if (have_prev) {
        for (std::size_t s = 0; s < 3; ++s) {
            out[s] = prolong(prev_t[s], prev_shape, cn);
            if (!finite(out[s])) return false;
            for (double& v : out[s]) v = std::clamp(v, t_lo, t_hi);
        }
        return true;
    }
    const std::size_t nc = cn[0] * cn[1] * cn[2];
    out = {
        Values(nc, input.a.inlet_temperature),
        Values(nc, input.b.inlet_temperature),
        Values(nc, .5 * (input.a.inlet_temperature + input.b.inlet_temperature))
    };
    return true;
}

void finalize_prolonged_temperatures(const std::array<Values, 3>& prev_t,
                                     const std::array<std::size_t, 3>& prev_shape,
                                     const std::array<std::size_t, 3>& fn,
                                     double t_lo, double t_hi, ThreadPool& pool,
                                     std::array<Values, 3>& temperature) {
    std::array<Values, 3> prolonged;
    for (std::size_t s = 0; s < 3; ++s) {
        prolonged[s] = prolong(prev_t[s], prev_shape, fn, &pool);
        if (!finite(prolonged[s])) return;
        for (double& v : prolonged[s]) v = std::clamp(v, t_lo, t_hi);
    }
    temperature = std::move(prolonged);
}

}  // namespace

void warm_start_model_h_coarse(const Full3DInput& input, const Full3DControl& control,
                               const Full3DThermalEvidence& e,
                               const std::array<Values, 2>& conductivity,
                               const std::array<Values, 2>& hv,
                               std::array<double, 2> constant_cp,
                               bool strict_balance,
                               std::array<Values, 3>& temperature) {
    const auto& g = input.geometry.grid;
    const std::size_t n = g.nx * g.ny * g.nz;
    if (n < 32768 || g.nx < 16 || g.ny < 16 || g.nz < 8) return;
    for (auto src : input.sources)
        if (src.size && std::any_of(src.data, src.data + src.size, [](double v) { return v != 0.; })) return;

    const std::array<std::size_t, 3> fn{g.nx, g.ny, g.nz};
    const auto fmg_shapes = build_fmg_shapes(fn);
    if (fmg_shapes.empty()) return;

    try {
        const double t_lo = std::min(input.a.inlet_temperature, input.b.inlet_temperature);
        const double t_hi = std::max(input.a.inlet_temperature, input.b.inlet_temperature);
        const std::array<ArrayView<const double>, 3> fw{g.dx, g.dy, g.dz};
        const auto& fks = input.geometry.solid_conductivity;
        ThreadPool pool(std::max<std::size_t>(1, control.enthalpy.cpu_threads));
        std::array<std::size_t, 3> prev_shape{};
        std::array<Values, 3> prev_t;
        bool have_prev = false;

        for (auto it = fmg_shapes.rbegin(); it != fmg_shapes.rend(); ++it) {
            const auto lvl = build_coarse_level(g, *it);
            const auto& cn = lvl.cn;
            const auto& bounds = lvl.bounds;
            const auto cg = lvl.grid_view();
            const std::size_t nc = lvl.cells();

            std::array<Values, 2> ck{Values(nc, 0.), Values(nc, 0.)};
            std::array<Values, 2> chv{Values(nc, 0.), Values(nc, 0.)};
            Values cks(nc, 0.);
            pool.parallel_for(0, cn[0], 2, [&](std::size_t I_lo, std::size_t I_hi) {
                for (std::size_t I = I_lo; I < I_hi; ++I)
                    for (std::size_t J = 0; J < cn[1]; ++J)
                        for (std::size_t K = 0; K < cn[2]; ++K) {
                            const std::size_t P = (I * cn[1] + J) * cn[2] + K;
                            double vsum = 0., k0 = 0., k1 = 0., h0 = 0., h1 = 0., ks_acc = 0.;
                            for (std::size_t i = bounds[0][I]; i < bounds[0][I + 1]; ++i)
                                for (std::size_t j = bounds[1][J]; j < bounds[1][J + 1]; ++j)
                                    for (std::size_t k = bounds[2][K]; k < bounds[2][K + 1]; ++k) {
                                        const std::size_t p = (i * fn[1] + j) * fn[2] + k;
                                        const double vol = g.dx[i] * g.dy[j] * g.dz[k];
                                        vsum += vol;
                                        k0 += conductivity[0][p] * vol;
                                        k1 += conductivity[1][p] * vol;
                                        h0 += hv[0][p] * vol;
                                        h1 += hv[1][p] * vol;
                                        ks_acc += fks[p] * vol;
                                    }
                            const double iv = vsum > 0. ? 1. / vsum : 0.;
                            ck[0][P] = k0 * iv; ck[1][P] = k1 * iv;
                            chv[0][P] = h0 * iv; chv[1][P] = h1 * iv;
                            cks[P] = ks_acc * iv;
                        }
            });

            const auto cmass = coarsen_face_mass_fluxes(fn, lvl, e.mass, pool);

            std::array<Values, 2> copen;
            std::array<TemperatureBoundary, 2> cbc{};
            for (std::size_t s = 0; s < 2; ++s) {
                const auto& sd = s ? input.b : input.a;
                const std::size_t ax = static_cast<std::size_t>(sd.direction) / 2;
                const std::size_t cax0 = (ax == 0) ? 1U : 0U;
                const std::size_t cax1 = (ax == 2) ? 1U : 2U;
                copen[s].assign(cn[cax0] * cn[cax1], 0.);
                for (std::size_t P0 = 0; P0 < cn[cax0]; ++P0)
                    for (std::size_t P1 = 0; P1 < cn[cax1]; ++P1) {
                        double oa = 0., ta = 0.;
                        for (std::size_t p0 = bounds[cax0][P0]; p0 < bounds[cax0][P0 + 1]; ++p0)
                            for (std::size_t p1 = bounds[cax1][P1]; p1 < bounds[cax1][P1 + 1]; ++p1) {
                                const double area = fw[cax0][p0] * fw[cax1][p1];
                                ta += area;
                                std::array<std::size_t, 3> pt{};
                                pt[cax0] = p0; pt[cax1] = p1;
                                const std::size_t sq = pt[sd.solver_axes[0]] * fn[sd.solver_axes[2]] + pt[sd.solver_axes[2]];
                                const double op = sd.inlet_opening.size ? sd.inlet_opening[sq] : 1.;
                                oa += op * area;
                            }
                        copen[s][P0 * cn[cax1] + P1] = ta > 0. ? std::clamp(oa / ta, 0., 1.) : 0.;
                    }
                cbc[s] = {sd.direction, sd.inlet_temperature, {}, view(copen[s]), {}};
            }

            std::array<Values, 3> ct;
            if (!prepare_coarse_temperatures(have_prev, prev_t, prev_shape, cn, input, t_lo, t_hi, ct)) return;

            ModelHControl3D mc;
            mc.max_iterations = have_prev ? 18 : 25;
            mc.q_relative_tolerance = 1e-3;
            mc.temperature_tolerance = have_prev ? 2e-2 : 1e-2;
            mc.energy_ratio_tolerance = 1e-3;
            mc.warm_start = true;
            mc.cancel = control.cancel;
            mc.context = control.context;
            mc.cpu_threads = control.enthalpy.cpu_threads;
            mc.strict_energy_balance = strict_balance;
            const ModelHFluid3D ca{input.a.fluid, view(ck[0]), view(chv[0]), view(cmass[0][0]), view(cmass[0][1]), view(cmass[0][2]), cbc[0], {}, constant_cp[0]};
            const ModelHFluid3D cb{input.b.fluid, view(ck[1]), view(chv[1]), view(cmass[1][0]), view(cmass[1][1]), view(cmass[1][2]), cbc[1], {}, constant_cp[1]};
            const TemperatureStateView cfields{writable(ct[0]), writable(ct[1]), writable(ct[2])};
            const auto cres = solve_model_h_3d(cg, ca, cb, view(cks), {}, cfields, mc);
            if (cres.stop == TemperatureStop::cancelled) throw Cancelled{};
            if (cres.stop == TemperatureStop::converged || cres.iterations > 0) {
                prev_t = std::move(ct);
                prev_shape = cn;
                have_prev = true;
            } else {
                break;
            }
        }
        if (have_prev) finalize_prolonged_temperatures(prev_t, prev_shape, fn, t_lo, t_hi, pool, temperature);
    } catch (const Cancelled&) {
        throw;
    } catch (...) {
        // Coarse warm-start is advisory only; keep default fine-grid initial temperature on any error.
    }
}

void warm_start_true_h_coarse(const Full3DInput& input, const Full3DControl& control,
                              const std::array<SidePhysics, 2>& physics,
                              const Full3DThermalEvidence& e,
                              const std::array<Values, 2>& hv,
                              std::array<Values, 3>& temperature) {
    const auto& g = input.geometry.grid;
    const std::size_t n = g.nx * g.ny * g.nz;
    if (n < 32768 || g.nx < 16 || g.ny < 16 || g.nz < 8) return;

    const std::array<std::size_t, 3> fn{g.nx, g.ny, g.nz};
    const auto fmg_shapes = build_fmg_shapes(fn);
    if (fmg_shapes.empty()) return;

    try {
        const double t_lo = std::min(input.a.inlet_temperature, input.b.inlet_temperature);
        const double t_hi = std::max(input.a.inlet_temperature, input.b.inlet_temperature);
        const auto& fks = input.geometry.solid_conductivity;
        const std::array<ArrayView<const double>, 2> feps{input.geometry.epsilon_a, input.geometry.epsilon_b};
        ThreadPool pool(std::max<std::size_t>(1, control.enthalpy.cpu_threads));
        std::array<std::size_t, 3> prev_shape{};
        std::array<Values, 3> prev_t;
        bool have_prev = false;

        for (auto it = fmg_shapes.rbegin(); it != fmg_shapes.rend(); ++it) {
            const auto lvl = build_coarse_level(g, *it);
            const auto& cn = lvl.cn;
            const auto& bounds = lvl.bounds;
            const auto cg = lvl.grid_view();
            const std::size_t nc = lvl.cells();

            std::array<Values, 2> ck{Values(nc, 0.), Values(nc, 0.)};
            std::array<Values, 2> chv{Values(nc, 0.), Values(nc, 0.)};
            std::array<Values, 2> ceps{Values(nc, 0.), Values(nc, 0.)};
            std::array<Values, 2> cpres{Values(nc, 0.), Values(nc, 0.)};
            Values cks(nc, 0.);
            pool.parallel_for(0, cn[0], 2, [&](std::size_t I_lo, std::size_t I_hi) {
                for (std::size_t I = I_lo; I < I_hi; ++I)
                    for (std::size_t J = 0; J < cn[1]; ++J)
                        for (std::size_t K = 0; K < cn[2]; ++K) {
                            const std::size_t P = (I * cn[1] + J) * cn[2] + K;
                            double vsum = 0., k0 = 0., k1 = 0., h0 = 0., h1 = 0.;
                            double e0 = 0., e1 = 0., p0 = 0., p1 = 0., ks_acc = 0.;
                            for (std::size_t i = bounds[0][I]; i < bounds[0][I + 1]; ++i)
                                for (std::size_t j = bounds[1][J]; j < bounds[1][J + 1]; ++j)
                                    for (std::size_t k = bounds[2][K]; k < bounds[2][K + 1]; ++k) {
                                        const std::size_t p = (i * fn[1] + j) * fn[2] + k;
                                        const double vol = g.dx[i] * g.dy[j] * g.dz[k];
                                        vsum += vol;
                                        k0 += e.conductivity[0][p] * vol; k1 += e.conductivity[1][p] * vol;
                                        h0 += hv[0][p] * vol; h1 += hv[1][p] * vol;
                                        e0 += feps[0][p] * vol; e1 += feps[1][p] * vol;
                                        p0 += e.pressure[0][p] * vol; p1 += e.pressure[1][p] * vol;
                                        ks_acc += fks[p] * vol;
                                    }
                            const double iv = vsum > 0. ? 1. / vsum : 0.;
                            ck[0][P] = k0 * iv; ck[1][P] = k1 * iv;
                            chv[0][P] = h0 * iv; chv[1][P] = h1 * iv;
                            ceps[0][P] = e0 * iv; ceps[1][P] = e1 * iv;
                            cpres[0][P] = p0 * iv; cpres[1][P] = p1 * iv;
                            cks[P] = ks_acc * iv;
                        }
            });

            const auto cmass = coarsen_face_mass_fluxes(fn, lvl, e.mass, pool);

            std::array<Values, 3> ct;
            if (!prepare_coarse_temperatures(have_prev, prev_t, prev_shape, cn, input, t_lo, t_hi, ct)) return;

            Values cha(nc, 0.), chb(nc, 0.);
            auto cc = control.enthalpy;
            cc.cancel = control.cancel;
            cc.context = control.context;
            cc.reference_independent_update = true;
            cc.max_iterations = have_prev ? 15 : 30;
            cc.temperature_update_tolerance = have_prev ? 2e-2 : 1e-2;
            cc.coupled_energy_tolerance = 1e-4;
            cc.equation_energy_tolerance = 1e-4;
            cc.skip_final_heos_refresh = true;
            const EnthalpySideView ca{
                input.a.fluid, input.a.inlet_temperature, input.a.inlet_pressure, view(cpres[0]),
                view(ceps[0]), view(chv[0]), view(cmass[0][0]), view(cmass[0][1]), view(cmass[0][2]),
                input.a.direction, physics[0].energy, physics[0].conductivity,
                physics[0].conductivity == ConductivitySource::local_eos ? ArrayView<const double>{} : view(ck[0])
            };
            const EnthalpySideView cb{
                input.b.fluid, input.b.inlet_temperature, input.b.inlet_pressure, view(cpres[1]),
                view(ceps[1]), view(chv[1]), view(cmass[1][0]), view(cmass[1][1]), view(cmass[1][2]),
                input.b.direction, physics[1].energy, physics[1].conductivity,
                physics[1].conductivity == ConductivitySource::local_eos ? ArrayView<const double>{} : view(ck[1])
            };
            const EnthalpyStateView cfields{writable(cha), writable(chb), writable(ct[0]), writable(ct[1]), writable(ct[2]), true, true, true};
            const auto cres = solve_enthalpy(cg, ca, cb, view(cks), cfields, cc);
            if (cres.stop == EnthalpyStop::cancelled) throw Cancelled{};
            if (cres.stop == EnthalpyStop::converged || cres.iterations > 0) {
                prev_t = std::move(ct);
                prev_shape = cn;
                have_prev = true;
            } else {
                break;
            }
        }
        if (have_prev) finalize_prolonged_temperatures(prev_t, prev_shape, fn, t_lo, t_hi, pool, temperature);
    } catch (const Cancelled&) {
        throw;
    } catch (...) {
        // Coarse warm-start is advisory only; keep default fine-grid initial temperature on any error.
    }
}

}  // namespace tpmshx::full3d_detail
