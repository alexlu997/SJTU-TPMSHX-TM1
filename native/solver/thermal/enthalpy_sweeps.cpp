#include "tpmshx/enthalpy_sweeps.hpp"
#include "tpmshx/thread_pool.hpp"
#include "thermal/energy_fv_rows.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace tpmshx {
namespace {

std::size_t product(std::size_t a, std::size_t b) {
    if (!a || !b || a > std::numeric_limits<std::size_t>::max() / b)
        throw std::invalid_argument("invalid grid extent");
    return a * b;
}

template <typename T>
void check_array(ArrayView<T> a, std::size_t size, ThreadPool* pool = nullptr) {
    if (!a.data || a.size != size)
        throw std::invalid_argument("array length does not match grid");
    if (pool && pool->thread_count() > 1 && size >= 16384) {
        const int ok = pool->parallel_reduce(
            0, size, 8192, 1,
            [&](std::size_t lo, std::size_t hi) -> int {
                for (std::size_t i = lo; i < hi; ++i)
                    if (!std::isfinite(a[i])) return 0;
                return 1;
            },
            [](int u, int v) { return u && v ? 1 : 0; });
        if (!ok) throw std::invalid_argument("nonfinite array value");
        return;
    }
    for (std::size_t i = 0; i < size; ++i)
        if (!std::isfinite(a[i]))
            throw std::invalid_argument("nonfinite array value");
}

void check_coefficient(ArrayView<const double> a, std::size_t size, bool positive, ThreadPool* pool = nullptr) {
    check_array(a, size, pool);
    if (pool && pool->thread_count() > 1 && size >= 16384) {
        const int ok = pool->parallel_reduce(
            0, size, 8192, 1,
            [&](std::size_t lo, std::size_t hi) -> int {
                for (std::size_t i = lo; i < hi; ++i)
                    if (positive ? a[i] <= 0.0 : a[i] < 0.0) return 0;
                return 1;
            },
            [](int u, int v) { return u && v ? 1 : 0; });
        if (!ok) throw std::invalid_argument("invalid physical coefficient");
        return;
    }
    for (std::size_t i = 0; i < size; ++i)
        if (positive ? a[i] <= 0.0 : a[i] < 0.0)
            throw std::invalid_argument("invalid physical coefficient");
}

std::size_t check_grid(const GridView& grid) {
    if (grid.nx == std::numeric_limits<std::size_t>::max() ||
        grid.ny == std::numeric_limits<std::size_t>::max() ||
        grid.nz == std::numeric_limits<std::size_t>::max())
        throw std::invalid_argument("invalid grid extent");
    const auto cells = product(product(grid.nx, grid.ny), grid.nz);
    check_coefficient(grid.dx, grid.nx, true);
    check_coefficient(grid.dy, grid.ny, true);
    check_coefficient(grid.dz, grid.nz, true);
    return cells;
}

void check_energy_fluid(const FluidEnergyView& f, const GridView& g, std::size_t cells,
                        bool fluid_equations, ThreadPool* pool) {
    check_array(f.h, cells, pool);
    check_array(f.temperature, cells, pool);
    check_coefficient(f.hv, cells, false, pool);
    if (fluid_equations) check_coefficient(f.conductivity, cells, false, pool);
    check_array(f.mass_x, product(product(g.nx + 1, g.ny), g.nz), pool);
    check_array(f.mass_y, product(product(g.nx, g.ny + 1), g.nz), pool);
    check_array(f.mass_z, product(product(g.nx, g.ny), g.nz + 1), pool);
    if (!std::isfinite(f.h_in)) throw std::invalid_argument("nonfinite inlet enthalpy");
}

// Evaluate inward FOU enthalpy power on the 6 exterior faces in O(N^(2/3)) time.
double inward_boundary_power(const GridView& g, ArrayView<const double> h,
                             const ArrayView<const double> (&mass)[3], double h_in) {
    double q_in = 0.;
    const std::size_t ny = g.ny, nz = g.nz;
    // Axis 0 (x = 0 and x = nx)
    for (std::size_t c : {std::size_t{0}, g.nx}) {
        for (std::size_t j = 0; j < ny; ++j) {
            for (std::size_t k = 0; k < nz; ++k) {
                const double flow = mass[0][(c * ny + j) * nz + k];
                const double upstream = flow >= 0.
                    ? (c > 0 ? h[((c - 1) * ny + j) * nz + k] : h_in)
                    : (c < g.nx ? h[(c * ny + j) * nz + k] : h_in);
                q_in += (c == 0 ? flow : -flow) * upstream;
            }
        }
    }
    // Axis 1 (y = 0 and y = ny)
    for (std::size_t c : {std::size_t{0}, ny}) {
        for (std::size_t i = 0; i < g.nx; ++i) {
            for (std::size_t k = 0; k < nz; ++k) {
                const double flow = mass[1][(i * (ny + 1) + c) * nz + k];
                const double upstream = flow >= 0.
                    ? (c > 0 ? h[(i * ny + (c - 1)) * nz + k] : h_in)
                    : (c < ny ? h[(i * ny + c) * nz + k] : h_in);
                q_in += (c == 0 ? flow : -flow) * upstream;
            }
        }
    }
    // Axis 2 (z = 0 and z = nz)
    for (std::size_t c : {std::size_t{0}, nz}) {
        for (std::size_t i = 0; i < g.nx; ++i) {
            for (std::size_t j = 0; j < ny; ++j) {
                const double flow = mass[2][(i * ny + j) * (nz + 1) + c];
                const double upstream = flow >= 0.
                    ? (c > 0 ? h[(i * ny + j) * nz + (c - 1)] : h_in)
                    : (c < nz ? h[(i * ny + j) * nz + c] : h_in);
                q_in += (c == 0 ? flow : -flow) * upstream;
            }
        }
    }
    if (!std::isfinite(q_in)) throw std::domain_error("nonfinite boundary enthalpy duty");
    return q_in;
}

}  // namespace


EnergyAudit thermal_energy_audit(const GridView& grid, const FluidEnergyView& a,
                                const FluidEnergyView& b, ArrayView<const double> ts,
                                ArrayView<const double> k_ss, ArrayView<double> ra,
                                ArrayView<double> rb, ArrayView<double> rs,
                                bool fluid_equations, ThreadPool* pool) {
    const auto cells = check_grid(grid);
    check_energy_fluid(a, grid, cells, fluid_equations, pool);
    check_energy_fluid(b, grid, cells, fluid_equations, pool);
    check_array(ts, cells, pool);
    check_coefficient(k_ss, cells, false, pool);
    for (const auto r : {ra, rb, rs})
        if (!r.data || r.size != cells)
            throw std::invalid_argument("residual array length does not match grid");
    const bool use_pool = pool && pool->thread_count() > 1 && cells >= 8192;
    EnergyAudit result{};
    result.fluid_equations_computed = fluid_equations;
    const detail::EnergyMesh mesh(grid);
    const FluidEnergyView* fluids[]{&a,&b};
    const ArrayView<double> residuals[]{ra,rb};
    double* duties[]{&result.q_a,&result.q_b};
    for(std::size_t side=0;side<2;++side) {
        const auto& fluid=*fluids[side];
        const ArrayView<const double> mass[]{fluid.mass_x,fluid.mass_y,fluid.mass_z};
        *duties[side]=inward_boundary_power(grid,fluid.h,mass,fluid.h_in);
        if(fluid_equations) {
            const detail::EnthalpyAuditPhase phase{fluid};
            auto eval_fluid = [&](std::size_t lo, std::size_t hi) {
                for(std::size_t p=lo;p<hi;++p)
                    residuals[side][p]=detail::fluid_energy_defect_row(mesh,phase,fluid.temperature,ts,p).rhs;
            };
            if (use_pool) pool->parallel_for(0, cells, 4096, eval_fluid);
            else eval_fluid(0, cells);
        }
    }
    if (!fluid_equations) {
        const auto nan = std::numeric_limits<double>::quiet_NaN();
        std::fill_n(ra.data,cells,nan);
        std::fill_n(rb.data,cells,nan);
        std::fill_n(result.fluid_abs_sum,2,nan);
        std::fill_n(result.fluid_cell_max,2,nan);
        result.equation_ratio = nan;
    }
    auto eval_solid = [&](std::size_t lo, std::size_t hi) {
        for(std::size_t p=lo;p<hi;++p)
            rs[p]=detail::solid_energy_defect_row(mesh,k_ss,a.hv,b.hv,a.temperature,b.temperature,ts,{},p).rhs;
    };
    if (use_pool) pool->parallel_for(0, cells, 4096, eval_solid);
    else eval_solid(0, cells);

    struct Norms {
        double fa0 = 0., fa1 = 0., fm0 = 0., fm1 = 0., sa = 0.;
        int finite_ok = 1;
    };
    auto scan_norms = [&](std::size_t lo, std::size_t hi) {
        Norms loc;
        for (std::size_t p = lo; p < hi; ++p) {
            const double vs = rs[p];
            if (!std::isfinite(vs) || (fluid_equations && (!std::isfinite(ra[p]) || !std::isfinite(rb[p])))) {
                loc.finite_ok = 0;
                break;
            }
            if (fluid_equations) {
                const double a0 = std::abs(ra[p]), a1 = std::abs(rb[p]);
                loc.fa0 += a0; loc.fa1 += a1;
                loc.fm0 = std::max(loc.fm0, a0);
                loc.fm1 = std::max(loc.fm1, a1);
            }
            loc.sa += std::abs(vs);
        }
        return loc;
    };
    const Norms nrm = use_pool
        ? pool->parallel_reduce(0, cells, 8192, Norms{}, scan_norms,
            [](const Norms& u, const Norms& v) {
                return Norms{u.fa0 + v.fa0, u.fa1 + v.fa1, std::max(u.fm0, v.fm0),
                             std::max(u.fm1, v.fm1), u.sa + v.sa, (u.finite_ok && v.finite_ok) ? 1 : 0};
            })
        : scan_norms(0, cells);
    if (!nrm.finite_ok) throw std::domain_error("nonfinite energy residual");
    if (fluid_equations) {
        result.fluid_abs_sum[0] = nrm.fa0; result.fluid_abs_sum[1] = nrm.fa1;
        result.fluid_cell_max[0] = nrm.fm0; result.fluid_cell_max[1] = nrm.fm1;
    }
    result.solid_abs_sum = nrm.sa;
    result.net = result.q_a + result.q_b;
    result.denominator = std::max({std::abs(result.q_a), std::abs(result.q_b), 1.});
    result.coupled_ratio = std::max(std::abs(result.net), result.solid_abs_sum) / result.denominator;
    if (fluid_equations) {
        result.equation_ratio = std::max({std::abs(result.net), result.solid_abs_sum,
            result.fluid_abs_sum[0], result.fluid_abs_sum[1]}) / result.denominator;
        for (const double x : {result.equation_ratio,result.fluid_abs_sum[0],result.fluid_abs_sum[1]})
            if (!std::isfinite(x)) throw std::domain_error("nonfinite fluid energy budget");
    }
    for (const double x : {result.q_a, result.q_b, result.net, result.solid_abs_sum,
            result.denominator, result.coupled_ratio})
        if (!std::isfinite(x)) throw std::domain_error("nonfinite energy budget");
    return result;
}
}  // namespace tpmshx
