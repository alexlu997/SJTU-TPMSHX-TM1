#include "tpmshx/model_h_3d.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

tpmshx::ArrayView<const double> cview(const std::vector<double>& a) {
    return {a.data(), a.size()};
}

tpmshx::ArrayView<double> mview(std::vector<double>& a) {
    return {a.data(), a.size()};
}

struct UniformCase3D {
    std::size_t nx, ny, nz;
    std::vector<double> dx, dy, dz;
    std::vector<double> k_a, k_b, k_ss, hv_a, hv_b;
    std::vector<double> mx_a, my_a, mz_a, mx_b, my_b, mz_b;
    std::vector<double> ta, tb, ts;
    tpmshx::Fluid fluid_a, fluid_b;
    int dir_a, dir_b;
    double t_in_a, t_in_b;
    double const_cp_a = 0.0, const_cp_b = 0.0;

    static UniformCase3D make(std::size_t nx_, std::size_t ny_, std::size_t nz_,
                              tpmshx::Fluid fa, tpmshx::Fluid fb,
                              int da, int db, double mdot_a, double mdot_b,
                              double tin_a, double tin_b, double cp_a = 0.0, double cp_b = 0.0) {
        UniformCase3D c{};
        c.nx = nx_;
        c.ny = ny_;
        c.nz = nz_;
        c.fluid_a = fa;
        c.fluid_b = fb;
        c.dir_a = da;
        c.dir_b = db;
        c.t_in_a = tin_a;
        c.t_in_b = tin_b;
        c.const_cp_a = cp_a;
        c.const_cp_b = cp_b;

        const double lx = 0.08, ly = 0.06, lz = 0.04;
        c.dx.assign(nx_, lx / static_cast<double>(nx_));
        c.dy.assign(ny_, ly / static_cast<double>(ny_));
        c.dz.assign(nz_, lz / static_cast<double>(nz_));

        const std::size_t n = nx_ * ny_ * nz_;
        c.k_a.assign(n, 0.03);
        c.k_b.assign(n, fb == tpmshx::Fluid::water ? 0.45 : 0.03);
        c.k_ss.assign(n, 4.5);
        c.hv_a.assign(n, 8.0e4);
        c.hv_b.assign(n, fb == tpmshx::Fluid::water ? 4.0e5 : 8.0e4);

        c.mx_a.assign((nx_ + 1) * ny_ * nz_, 0.0);
        c.my_a.assign(nx_ * (ny_ + 1) * nz_, 0.0);
        c.mz_a.assign(nx_ * ny_ * (nz_ + 1), 0.0);
        c.mx_b.assign((nx_ + 1) * ny_ * nz_, 0.0);
        c.my_b.assign(nx_ * (ny_ + 1) * nz_, 0.0);
        c.mz_b.assign(nx_ * ny_ * (nz_ + 1), 0.0);

        const auto fill_uniform = [&](int dir, double mdot,
                                      std::vector<double>& mx, std::vector<double>& my, std::vector<double>& mz) {
            if (dir == 0 || dir == 1) {
                const double sgn = (dir == 0) ? 1.0 : -1.0;
                const double per_face = sgn * mdot / static_cast<double>(ny_ * nz_);
                std::fill(mx.begin(), mx.end(), per_face);
            } else if (dir == 2 || dir == 3) {
                const double sgn = (dir == 2) ? 1.0 : -1.0;
                const double per_face = sgn * mdot / static_cast<double>(nx_ * nz_);
                std::fill(my.begin(), my.end(), per_face);
            } else {
                const double sgn = (dir == 4) ? 1.0 : -1.0;
                const double per_face = sgn * mdot / static_cast<double>(nx_ * ny_);
                std::fill(mz.begin(), mz.end(), per_face);
            }
        };
        fill_uniform(da, mdot_a, c.mx_a, c.my_a, c.mz_a);
        fill_uniform(db, mdot_b, c.mx_b, c.my_b, c.mz_b);

        const double t_mid = 0.5 * (tin_a + tin_b);
        c.ta.assign(n, t_mid);
        c.tb.assign(n, t_mid);
        c.ts.assign(n, t_mid);
        return c;
    }

    tpmshx::ModelHResult3D run() {
        const tpmshx::GridView grid{nx, ny, nz, cview(dx), cview(dy), cview(dz)};
        const tpmshx::ModelHFluid3D fa{
            fluid_a, cview(k_a), cview(hv_a), cview(mx_a), cview(my_a), cview(mz_a),
            {dir_a, t_in_a, {}, {}, {}}, {}, const_cp_a};
        const tpmshx::ModelHFluid3D fb{
            fluid_b, cview(k_b), cview(hv_b), cview(mx_b), cview(my_b), cview(mz_b),
            {dir_b, t_in_b, {}, {}, {}}, {}, const_cp_b};
        tpmshx::TemperatureStateView state{mview(ta), mview(tb), mview(ts)};
        tpmshx::ModelHControl3D control{};
        control.max_iterations = 40;
        control.strict_energy_balance = true;
        control.second_order_a = true;
        control.second_order_b = true;
        control.temperature_tolerance = 1e-4;
        control.q_relative_tolerance = 1e-6;
        control.energy_ratio_tolerance = 1e-9;
        return tpmshx::solve_model_h_3d(grid, fa, fb, cview(k_ss), {}, state, control);
    }
};

void test_isothermal_invariance_3d() {
    auto c = UniformCase3D::make(6, 6, 4, tpmshx::Fluid::air, tpmshx::Fluid::air,
                                 0, 1, 0.015, 0.015, 350.0, 350.0);
    const auto res = c.run();
    if (res.stop != tpmshx::TemperatureStop::converged || !res.audit_available || !res.audit.passed) {
        throw std::runtime_error("3D isothermal coupled thermal solve did not converge/pass audit");
    }
    for (std::size_t i = 0; i < c.ta.size(); ++i) {
        if (std::abs(c.ta[i] - 350.0) > 1e-9 || std::abs(c.tb[i] - 350.0) > 1e-9 || std::abs(c.ts[i] - 350.0) > 1e-9) {
            throw std::runtime_error("3D isothermal invariance violated");
        }
    }
    const double qa = res.audit.sides[0].advective_in + res.audit.sides[0].diffusion_in;
    const double qb = res.audit.sides[1].advective_in + res.audit.sides[1].diffusion_in;
    if (std::abs(qa) > 1e-9 || std::abs(qb) > 1e-9) {
        throw std::runtime_error("3D isothermal duty is nonzero");
    }
}

void test_counterflow_air_water_conservation_and_bounds_3d() {
    auto c = UniformCase3D::make(8, 8, 6, tpmshx::Fluid::air, tpmshx::Fluid::water,
                                 0, 1, 0.018, 0.08, 400.0, 300.0);
    const auto res = c.run();
    if (res.stop != tpmshx::TemperatureStop::converged || !res.audit_available || !res.audit.passed) {
        throw std::runtime_error("3D counterflow Air/Water coupled thermal solve failed audit");
    }
    if (res.total_krylov_steps == 0) {
        throw std::runtime_error("3D coupled thermal solver reported zero Krylov steps");
    }
    const double qa = res.audit.sides[0].advective_in + res.audit.sides[0].diffusion_in;
    const double qb = res.audit.sides[1].advective_in + res.audit.sides[1].diffusion_in;
    const double q_scale = std::max(std::abs(qa), std::abs(qb));
    if (!(qa > 10.0) || !(qb < -10.0)) {
        throw std::runtime_error("3D counterflow Air/Water heat duty has wrong sign or magnitude");
    }
    if (std::abs(qa + qb) / q_scale > 1e-9) {
        throw std::runtime_error("3D counterflow Air/Water violated global energy conservation");
    }
    for (std::size_t i = 0; i < c.ta.size(); ++i) {
        if (c.tb[i] < 300.0 - 1e-6 || c.ta[i] > 400.0 + 1e-6 || c.ts[i] < c.tb[i] - 1e-5 || c.ts[i] > c.ta[i] + 1e-5) {
            throw std::runtime_error("3D counterflow Air/Water violated physical temperature ordering");
        }
    }
}

void test_crossflow_constant_cp_3d() {
    auto c = UniformCase3D::make(6, 6, 4, tpmshx::Fluid::air, tpmshx::Fluid::air,
                                 0, 2, 0.012, 0.016, 420.0, 310.0, 1007.0, 1005.0);
    const auto res = c.run();
    if (res.stop != tpmshx::TemperatureStop::converged || !res.audit_available || !res.audit.passed) {
        throw std::runtime_error("3D crossflow constant-cp coupled thermal solve failed audit");
    }
    const double qa = res.audit.sides[0].advective_in + res.audit.sides[0].diffusion_in;
    const double qb = res.audit.sides[1].advective_in + res.audit.sides[1].diffusion_in;
    const double q_scale = std::max(std::abs(qa), std::abs(qb));
    if (!(qa > 10.0) || std::abs(qa + qb) / q_scale > 1e-9) {
        throw std::runtime_error("3D crossflow constant-cp violated energy conservation");
    }
}

}  // namespace

int main() {
    try {
        test_isothermal_invariance_3d();
        test_counterflow_air_water_conservation_and_bounds_3d();
        test_crossflow_constant_cp_3d();
        std::cout << "Coupled thermal 3D unit: isothermal invariance, counterflow Air/Water conservation & bounds, and crossflow constant-cp passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
