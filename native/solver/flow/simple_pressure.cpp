#include "tpmshx/simple_pressure.hpp"
#include "tpmshx/thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace tpmshx {
namespace {

std::size_t multiply(std::size_t a, std::size_t b) {
    if (!a || !b || a > std::numeric_limits<std::size_t>::max() / b)
        throw std::invalid_argument("invalid SIMPLE grid extent");
    return a * b;
}

template <typename T>
void extent(ArrayView<T> array, std::size_t size) {
    if (array.size != size || (size != 0 && !array.data))
        throw std::invalid_argument("SIMPLE array extent does not match grid");
}

template <typename T>
void field(ArrayView<T> array, std::size_t size, int sign = 0) {
    extent(array, size);
    for (std::size_t i = 0; i < size; ++i)
        if (!std::isfinite(array[i]) || (sign == 1 && array[i] <= 0.)
                || (sign == 2 && array[i] < 0.))
            throw std::invalid_argument("invalid SIMPLE field value");
}

void mask(ArrayView<const unsigned char> array, std::size_t size) {
    extent(array, size);
    for (std::size_t i = 0; i < size; ++i)
        if (array[i] > 1) throw std::invalid_argument("SIMPLE mask must contain only zero or one");
}

std::size_t check_grid(int dimension, const GridView& g) {
    if ((dimension != 2 && dimension != 3)
            || g.nx == std::numeric_limits<std::size_t>::max()
            || g.ny == std::numeric_limits<std::size_t>::max()
            || g.nz == std::numeric_limits<std::size_t>::max())
        throw std::invalid_argument("invalid SIMPLE dimension or grid");
    const auto cells = multiply(multiply(g.nx, g.ny), g.nz);
    if (cells >= static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::invalid_argument("SIMPLE pressure grid exceeds 32-bit indices");
    field(g.dx, g.nx, 1); field(g.dy, g.ny, 1); field(g.dz, g.nz, 1);
    if (dimension == 2 && (g.nz != 1 || g.dz[0] != 1.))
        throw std::invalid_argument("2D SIMPLE requires nz=1 and unit depth");
    return cells;
}

template <typename T>
void check_faces(int dimension, const GridView& g, SimpleFacesView<T> faces, int sign = 0) {
    field(faces.u, multiply(multiply(g.nx + 1, g.ny), g.nz), sign);
    field(faces.v, multiply(multiply(g.nx, g.ny + 1), g.nz), sign);
    field(faces.w, dimension == 3 ? multiply(multiply(g.nx, g.ny), g.nz + 1) : 0, sign);
}

void check_boundary(int dimension, const GridView& g, const SimpleBoundaryView& b) {
    const auto ports = multiply(g.nx, g.nz);
    field(b.inlet_velocity, ports);
    field(b.inlet_fraction, dimension == 2 ? ports : 0, 2);
    for (std::size_t i = 0; i < b.inlet_fraction.size; ++i)
        if (b.inlet_fraction[i] > 1.) throw std::invalid_argument("inlet fraction exceeds one");
    mask(b.outlet_open, ports);
}

double finite(double value) {
    if (!std::isfinite(value)) throw std::domain_error("nonfinite SIMPLE pressure/continuity arithmetic");
    return value;
}

std::size_t cell(const GridView& g, std::size_t i, std::size_t j, std::size_t k) {
    return (i * g.ny + j) * g.nz + k;
}
std::size_t yface(const GridView& g, std::size_t i, std::size_t j, std::size_t k) {
    return (i * (g.ny + 1) + j) * g.nz + k;
}
std::size_t zface(const GridView& g, std::size_t i, std::size_t j, std::size_t k) {
    return (i * g.ny + j) * (g.nz + 1) + k;
}

void close_outlet_unchecked(int dimension, const GridView& g,
                            ArrayView<const unsigned char> outlet,
                            SimpleFacesView<double> v,
                            ArrayView<const double> rho, ArrayView<const double> eps) {
    const auto j = g.ny - 1, sx = g.ny * g.nz, sy = g.nz;
    for (std::size_t i = 0; i < g.nx; ++i) {
        for (std::size_t k = 0; k < g.nz; ++k) {
            const auto py = yface(g, i, j, k), px = cell(g, i, j, k);
            if (!outlet[i * g.nz + k]) { v.v[py + sy] = 0.; continue; }
            if (dimension == 2) {
                // Keep the 2D epsilon-ratio algebra and its evaluation order.
                const double rc = rho[px], ec = eps[px];
                const double rs = j > 0 ? .5 * (rho[px - sy] * (eps[px - sy] / ec) + rc) : rc;
                const double rw = i > 0 ? .5 * (rho[px - sx] * (eps[px - sx] / ec) + rc) : rc;
                const double re = i + 1 < g.nx ? .5 * (rc + rho[px + sx] * (eps[px + sx] / ec)) : rc;
                const double lateral = (re * v.u[px + sx] - rw * v.u[px]) * g.dy[j] / g.dx[i];
                v.v[py + sy] = finite((rs * v.v[py] - lateral) / rc);
            } else {
                const auto pz = zface(g, i, j, k);
                const double er = rho[px] * eps[px];
                const double ers = j > 0 ? .5 * std::fma(rho[px - sy], eps[px - sy], er) : er;
                const double erw = i > 0 ? .5 * std::fma(rho[px - sx], eps[px - sx], er) : er;
                const double ere = i + 1 < g.nx ? .5 * std::fma(rho[px + sx], eps[px + sx], er) : er;
                const double erb = k > 0 ? .5 * std::fma(rho[px - 1], eps[px - 1], er) : er;
                const double ert = k + 1 < g.nz ? .5 * std::fma(rho[px + 1], eps[px + 1], er) : er;
                // Match the 3D kernel's fused arithmetic and z-before-x sum.
                const double cross_x = std::fma(-erw, v.u[px], ere * v.u[px + sx])
                    * (-g.dy[j]) / g.dx[i];
                const double cross_z = std::fma(-erb, v.w[pz], ert * v.w[pz + 1])
                    * (-g.dy[j]) / g.dz[k];
                v.v[py + sy] = finite((std::fma(ers, v.v[py], cross_z) + cross_x) / er);
            }
        }
    }
}

void y_boundary_unchecked(int dimension, const GridView& g, const SimpleBoundaryView& b,
                           SimpleFacesView<double> velocity,
                           ArrayView<const double> rho, ArrayView<const double> eps) {
    for (std::size_t i = 0; i < g.nx; ++i)
        for (std::size_t k = 0; k < g.nz; ++k) {
            const auto port = i * g.nz + k;
            velocity.v[yface(g, i, 0, k)] = finite(b.inlet_velocity[port]
                * (dimension == 2 ? b.inlet_fraction[port] : 1.));
        }
    close_outlet_unchecked(dimension, g, b.outlet_open, velocity, rho, eps);
}

}  // namespace

SimplePressureAssembly::SimplePressureAssembly(int dimension, const GridView& g,
                                               ArrayView<const unsigned char> outlet)
    : dimension_(dimension), nx_(g.nx), ny_(g.ny), nz_(g.nz) {
    const auto n = check_grid(dimension, g);
    mask(outlet, multiply(g.nx, g.nz));
    system_.row_offsets.resize(n + 1);
    system_.rhs.resize(n);
    system_.pin_mask.resize(n);
    const auto add = [&](std::size_t value) { system_.columns.push_back(static_cast<int>(value)); };
    for (std::size_t i = 0; i < g.nx; ++i)
        for (std::size_t j = 0; j < g.ny; ++j)
            for (std::size_t k = 0; k < g.nz; ++k) {
                if (system_.columns.size() > static_cast<std::size_t>(std::numeric_limits<int>::max() - 7))
                    throw std::invalid_argument("SIMPLE pressure stencil exceeds 32-bit nnz");
                const auto p = cell(g, i, j, k);
                system_.row_offsets[p] = static_cast<int>(system_.columns.size());
                const bool pin = j + 1 == g.ny && outlet[i * g.nz + k];
                system_.pin_mask[p] = static_cast<unsigned char>(pin);
                // Natural sorted columns: W,S,B,center,T,N,E. Missing stencil
                // slots contribute zero to center in Python and need no entry.
                if (!pin) {
                    if (i > 0) add(p - g.ny * g.nz);
                    if (j > 0) add(p - g.nz);
                    if (dimension == 3 && k > 0) add(p - 1);
                }
                add(p);
                if (!pin) {
                    if (dimension == 3 && k + 1 < g.nz) add(p + 1);
                    if (j + 1 < g.ny) add(p + g.nz);
                    if (i + 1 < g.nx) add(p + g.ny * g.nz);
                }
            }
    system_.row_offsets[n] = static_cast<int>(system_.columns.size());
    system_.values.resize(system_.columns.size());
}

const PressureSystem& SimplePressureAssembly::assemble(const GridView& g,
        SimpleFacesView<const double> velocity, SimpleFacesView<const double> d,
        ArrayView<const double> rho_eps) {
    const auto n = check_grid(dimension_, g);
    if (g.nx != nx_ || g.ny != ny_ || g.nz != nz_)
        throw std::invalid_argument("SIMPLE assembly shape differs from cached pattern");
    check_faces(dimension_, g, velocity); check_faces(dimension_, g, d, 2);
    field(rho_eps, n, 1);
    return assemble_unchecked(g, velocity, d, rho_eps);
}

const PressureSystem& SimplePressureAssembly::assemble_unchecked(const GridView& g,
        SimpleFacesView<const double> velocity, SimpleFacesView<const double> d,
        ArrayView<const double> rho_eps, ThreadPool* pool) {
    const std::size_t sx = g.ny * g.nz, sy = g.nz;
    const double* dx = g.dx.data;
    const double* dy = g.dy.data;
    const double* dz = g.dz.data;
    const double* re = rho_eps.data;
    const double* vu = velocity.u.data;
    const double* vv = velocity.v.data;
    const double* vw = velocity.w.data;
    const double* du = d.u.data;
    const double* dv = d.v.data;
    const double* dw = d.w.data;
    double* vals = system_.values.data();
    double* rhs = system_.rhs.data();
    const int* roff = system_.row_offsets.data();
    const unsigned char* pin = system_.pin_mask.data();
    const int dim = dimension_;
    auto run_range = [&](std::size_t i_lo, std::size_t i_hi) {
        for (std::size_t i = i_lo; i < i_hi; ++i) {
            const double dxi = dx[i];
            for (std::size_t j = 0; j < g.ny; ++j) {
                const double dyj = dy[j];
                const double az = dxi * dyj;
                const std::size_t row_base = (i * g.ny + j) * sy;
                const std::size_t py_base = (i * (g.ny + 1) + j) * sy;
                const std::size_t pz_base = (i * g.ny + j) * (sy + 1);
                for (std::size_t k = 0; k < g.nz; ++k) {
                    const auto p = row_base + k;
                    auto at = static_cast<std::size_t>(roff[p]);
                    if (pin[p]) { vals[at] = 1.; rhs[p] = 0.; continue; }
                    const double dzk = dz[k];
                    const double center = re[p];
                    const double r0 = i + 1 < g.nx ? .5 * (center + re[p + sx]) : center;
                    const double r1 = i > 0 ? .5 * (re[p - sx] + center) : center;
                    const double r2 = j + 1 < g.ny ? .5 * (center + re[p + sy]) : center;
                    const double r3 = j > 0 ? .5 * (re[p - sy] + center) : center;
                    const double r4 = k + 1 < g.nz ? .5 * (center + re[p + 1]) : center;
                    const double r5 = k > 0 ? .5 * (re[p - 1] + center) : center;
                    const double ae = dyj * dzk, an = dxi * dzk;
                    const auto py = py_base + k, pz = pz_base + k;
                    const double e = i + 1 < g.nx ? (r0 * ae) * du[p + sx] : 0.;
                    const double w = i > 0 ? (r1 * ae) * du[p] : 0.;
                    const double north = j + 1 < g.ny ? (r2 * an) * dv[py + sy] : 0.;
                    const double south = j > 0 ? (r3 * an) * dv[py] : 0.;
                    const double top = dim == 3 && k + 1 < g.nz ? (r4 * az) * dw[pz + 1] : 0.;
                    const double bottom = dim == 3 && k > 0 ? (r5 * az) * dw[pz] : 0.;
                    const double diagonal = finite(((e + w) + (north + south)) + (top + bottom));
                    const bool degenerate = diagonal < 1e-30;
                    const auto put = [&](double value) { vals[at++] = degenerate ? 0. : -value; };
                    if (i > 0) put(w);
                    if (j > 0) put(south);
                    if (dim == 3 && k > 0) put(bottom);
                    vals[at++] = degenerate ? 1. : diagonal;
                    if (dim == 3 && k + 1 < g.nz) put(top);
                    if (j + 1 < g.ny) put(north);
                    if (i + 1 < g.nx) put(e);
                    if (dim == 3) {
                        const double fx = r0 * vu[p + sx] - r1 * vu[p];
                        const double fy = r2 * vv[py + sy] - r3 * vv[py];
                        const double fz = r4 * vw[pz + 1] - r5 * vw[pz];
                        rhs[p] = degenerate ? 0. : finite(-(fz * az + fy * an + fx * ae));
                    } else {
                        rhs[p] = degenerate ? 0. : finite(-(
                            (r0 * vu[p + sx] - r1 * vu[p]) * ae
                            + (r2 * vv[py + sy] - r3 * vv[py]) * an));
                    }
                }
            }
        }
    };
    if (pool && pool->thread_count() > 1 && g.nx * g.ny * g.nz >= 8192) {
        pool->parallel_for(0, g.nx, 2, run_range);
    } else {
        run_range(0, g.nx);
    }
    return system_;
}

bool SimplePressureAssembly::assemble_structured_3d_unchecked(const GridView& g,
        SimpleFacesView<const double> velocity, SimpleFacesView<const double> d,
        ArrayView<const double> rho_eps, StructuredPressure3D& out, ThreadPool* pool) const {
    const std::size_t n = g.nx * g.ny * g.nz;
    const std::size_t sx = g.ny * g.nz, sy = g.nz;
    if (dimension_ != 3 || g.nx != nx_ || g.ny != ny_ || g.nz != nz_) return false;
    if (out.nx != g.nx || out.ny != g.ny || out.nz != g.nz || out.diag.size() != n) {
        out.nx = g.nx; out.ny = g.ny; out.nz = g.nz;
        out.diag.resize(n);
        out.inv_diag.resize(n);
        out.cx.resize(n);
        out.cy.resize(n);
        out.cz.resize(n);
        out.rhs.resize(n);
        out.pin_mask = system_.pin_mask;
    }
    const double* dx = g.dx.data;
    const double* dy = g.dy.data;
    const double* dz = g.dz.data;
    const double* re = rho_eps.data;
    const double* vu = velocity.u.data;
    const double* vv = velocity.v.data;
    const double* vw = velocity.w.data;
    const double* du = d.u.data;
    const double* dv = d.v.data;
    const double* dw = d.w.data;
    const unsigned char* pin = out.pin_mask.data();
    double* diag = out.diag.data();
    double* inv_diag = out.inv_diag.data();
    double* cx = out.cx.data();
    double* cy = out.cy.data();
    double* cz = out.cz.data();
    double* rhs = out.rhs.data();

    auto run_range = [&](std::size_t i_lo, std::size_t i_hi) -> int {
        for (std::size_t i = i_lo; i < i_hi; ++i) {
            const double dxi = dx[i];
            const bool has_e = i + 1 < g.nx;
            const bool has_w = i > 0;
            for (std::size_t j = 0; j < g.ny; ++j) {
                const double dyj = dy[j];
                const double az = dxi * dyj;
                const bool has_n = j + 1 < g.ny;
                const bool has_s = j > 0;
                const std::size_t row_base = (i * g.ny + j) * sy;
                const std::size_t py_base = (i * (g.ny + 1) + j) * sy;
                const std::size_t pz_base = (i * g.ny + j) * (sy + 1);
                for (std::size_t k = 0; k < g.nz; ++k) {
                    const std::size_t p = row_base + k;
                    if (pin[p]) {
                        diag[p] = 1.;
                        inv_diag[p] = 0.;
                        cx[p] = 0.;
                        cy[p] = 0.;
                        cz[p] = 0.;
                        rhs[p] = 0.;
                        continue;
                    }
                    const double dzk = dz[k];
                    const double center = re[p];
                    const double r0 = has_e ? .5 * (center + re[p + sx]) : center;
                    const double r1 = has_w ? .5 * (re[p - sx] + center) : center;
                    const double r2 = has_n ? .5 * (center + re[p + sy]) : center;
                    const double r3 = has_s ? .5 * (re[p - sy] + center) : center;
                    const double r4 = k + 1 < g.nz ? .5 * (center + re[p + 1]) : center;
                    const double r5 = k > 0 ? .5 * (re[p - 1] + center) : center;
                    const double ae = dyj * dzk, an = dxi * dzk;
                    const std::size_t py = py_base + k, pz = pz_base + k;
                    const double e = has_e ? (r0 * ae) * du[p + sx] : 0.;
                    const double w = has_w ? (r1 * ae) * du[p] : 0.;
                    const double north = has_n ? (r2 * an) * dv[py + sy] : 0.;
                    const double south = has_s ? (r3 * an) * dv[py] : 0.;
                    const double top = k + 1 < g.nz ? (r4 * az) * dw[pz + 1] : 0.;
                    const double bottom = k > 0 ? (r5 * az) * dw[pz] : 0.;
                    const double dval = ((e + w) + (north + south)) + (top + bottom);
                    if (!std::isfinite(dval)) return -1;
                    if (dval < 1e-30 || e < 0. || w < 0. || north < 0. || south < 0. || top < 0. || bottom < 0.) {
                        return 0;
                    }
                    const double fx = r0 * vu[p + sx] - r1 * vu[p];
                    const double fy = r2 * vv[py + sy] - r3 * vv[py];
                    const double fz = r4 * vw[pz + 1] - r5 * vw[pz];
                    const double bval = -(fz * az + fy * an + fx * ae);
                    if (!std::isfinite(bval)) return -1;
                    diag[p] = dval;
                    inv_diag[p] = 1. / dval;
                    cx[p] = (has_e && !pin[p + sx]) ? e : 0.;
                    cy[p] = (has_n && !pin[p + sy]) ? north : 0.;
                    cz[p] = (k + 1 < g.nz && !pin[p + 1]) ? top : 0.;
                    rhs[p] = bval;
                }
            }
        }
        return 1;
    };
    const int status = (pool && pool->thread_count() > 1 && n >= 8192)
        ? pool->parallel_reduce(0, g.nx, 2, 1, run_range,
            [](int a, int b) { return (a < 0 || b < 0) ? -1 : ((a && b) ? 1 : 0); })
        : run_range(0, g.nx);
    if (status < 0) throw std::domain_error("nonfinite SIMPLE pressure/continuity arithmetic");
    return status == 1;
}

void close_simple_outlet(int dimension, const GridView& g,
                         ArrayView<const unsigned char> outlet, SimpleFacesView<double> velocity,
                         ArrayView<const double> rho, ArrayView<const double> eps) {
    const auto n = check_grid(dimension, g);
    check_faces(dimension, g, velocity); mask(outlet, g.nx * g.nz);
    field(rho, n, 1); field(eps, n, 1);
    close_outlet_unchecked(dimension, g, outlet, velocity, rho, eps);
}

void apply_simple_y_boundary(int dimension, const GridView& g, const SimpleBoundaryView& b,
                             SimpleFacesView<double> velocity,
                             ArrayView<const double> rho, ArrayView<const double> eps) {
    const auto n = check_grid(dimension, g);
    check_faces(dimension, g, velocity); check_boundary(dimension, g, b);
    field(rho, n, 1); field(eps, n, 1);
    y_boundary_unchecked(dimension, g, b, velocity, rho, eps);
}

void detail::correct_simple_pressure_unchecked(int dimension, const GridView& g, const SimpleBoundaryView& b,
                             ArrayView<double> pressure, ArrayView<const double> correction,
                             SimpleFacesView<double> velocity, SimpleFacesView<const double> d,
                             ArrayView<const double> rho, ArrayView<const double> eps, double alpha_p,
                             ThreadPool* pool) {
    const std::size_t sx = g.ny * g.nz, sy = g.nz;
    auto run_range = [&](std::size_t i_lo, std::size_t i_hi) {
        for (std::size_t i = i_lo; i < i_hi; ++i) {
            for (std::size_t j = 0; j < g.ny; ++j) {
                const std::size_t base = (i * g.ny + j) * sy;
                const std::size_t py_base = (i * (g.ny + 1) + j) * sy;
                const std::size_t pz_base = (i * g.ny + j) * (sy + 1);
                for (std::size_t k = 0; k < g.nz; ++k) {
                    const auto p = base + k;
                    if (!(j + 1 == g.ny && b.outlet_open[i * sy + k])) {
                        pressure[p] = finite(pressure[p] + alpha_p * correction[p]);
                    }
                    if (i > 0) {
                        velocity.u[p] = finite(velocity.u[p] + d.u[p] * (correction[p - sx] - correction[p]));
                    }
                    if (j > 0) {
                        const auto py = py_base + k;
                        velocity.v[py] = finite(velocity.v[py] + d.v[py] * (correction[p - sy] - correction[p]));
                    }
                    if (dimension == 3 && k > 0) {
                        const auto pz = pz_base + k;
                        velocity.w[pz] = finite(velocity.w[pz] + d.w[pz] * (correction[p - 1] - correction[p]));
                    }
                }
            }
        }
    };
    if (pool && pool->thread_count() > 1 && g.nx * g.ny * g.nz >= 8192) {
        pool->parallel_for(0, g.nx, 2, run_range);
    } else {
        run_range(0, g.nx);
    }
    for (std::size_t j = 0; j < g.ny; ++j)
        for (std::size_t k = 0; k < g.nz; ++k)
            velocity.u[cell(g, 0, j, k)] = velocity.u[cell(g, g.nx, j, k)] = 0.;
    if (dimension == 3)
        for (std::size_t i = 0; i < g.nx; ++i)
            for (std::size_t j = 0; j < g.ny; ++j)
                velocity.w[zface(g, i, j, 0)] = velocity.w[zface(g, i, j, g.nz)] = 0.;
    y_boundary_unchecked(dimension, g, b, velocity, rho, eps);
}

void correct_simple_pressure(int dimension, const GridView& g, const SimpleBoundaryView& b,
                             ArrayView<double> pressure, ArrayView<const double> correction,
                             SimpleFacesView<double> velocity, SimpleFacesView<const double> d,
                             ArrayView<const double> rho, ArrayView<const double> eps, double alpha_p) {
    const auto n = check_grid(dimension, g);
    check_faces(dimension, g, velocity); check_faces(dimension, g, d, 2);
    check_boundary(dimension, g, b);
    field(pressure, n); field(correction, n); field(rho, n, 1); field(eps, n, 1);
    if (!std::isfinite(alpha_p) || alpha_p < 0. || alpha_p > 1.)
        throw std::invalid_argument("invalid SIMPLE pressure relaxation");
    detail::correct_simple_pressure_unchecked(dimension, g, b, pressure, correction, velocity, d, rho, eps, alpha_p);
}

SimpleMassAudit detail::simple_mass_audit_unchecked(int dimension, const GridView& g,
                                 SimpleFacesView<const double> velocity,
                                 ArrayView<const double> rho_eps,
                                 ArrayView<const unsigned char> excluded,
                                 ThreadPool* pool) {
    const std::size_t sx = g.ny * g.nz, sy = g.nz;
    const double* dx = g.dx.data;
    const double* dy = g.dy.data;
    const double* dz = g.dz.data;
    const double* re = rho_eps.data;
    const double* vu = velocity.u.data;
    const double* vv = velocity.v.data;
    const double* vw = velocity.w.data;
    const unsigned char* ex = excluded.data;
    SimpleMassAudit result{};
    struct LocalAudit { double local_max = 0.; std::size_t counted = 0; };
    auto scan_range = [&](std::size_t i_lo, std::size_t i_hi) {
        LocalAudit loc;
        for (std::size_t i = i_lo; i < i_hi; ++i) {
            const double dxi = dx[i];
            for (std::size_t j = 0; j < g.ny; ++j) {
                const double dyj = dy[j];
                const double at = dxi * dyj;
                const std::size_t p_base = (i * g.ny + j) * sy;
                const std::size_t py_base = (i * (g.ny + 1) + j) * sy;
                const std::size_t pz_base = (i * g.ny + j) * (sy + 1);
                for (std::size_t k = 0; k < g.nz; ++k) {
                    const auto p = p_base + k;
                    if (ex[p]) continue;
                    const double dzk = dz[k];
                    const double center = re[p];
                    const double ae = dyj * dzk, an = dxi * dzk;
                    const auto py = py_base + k, pz = pz_base + k;
                    const double f0 = (i + 1 < g.nx ? .5 * (center + re[p + sx]) : center) * vu[p + sx] * ae;
                    const double f1 = (i > 0 ? .5 * (re[p - sx] + center) : center) * vu[p] * ae;
                    const double f2 = (j + 1 < g.ny ? .5 * (center + re[p + sy]) : center) * vv[py + sy] * an;
                    const double f3 = (j > 0 ? .5 * (re[p - sy] + center) : center) * vv[py] * an;
                    const double f4 = dimension == 3 ? (k + 1 < g.nz ? .5 * (center + re[p + 1]) : center) * vw[pz + 1] * at : 0.;
                    const double f5 = dimension == 3 ? (k > 0 ? .5 * (re[p - 1] + center) : center) * vw[pz] * at : 0.;
                    const double net = (f0 - f1) + (f2 - f3) + (f4 - f5);
                    const double through = std::abs(f0) + std::abs(f1) + std::abs(f2)
                        + std::abs(f3) + std::abs(f4) + std::abs(f5);
                    if (!std::isfinite(through)) throw std::domain_error("nonfinite SIMPLE pressure/continuity arithmetic");
                    if (through <= 0.) continue;
                    ++loc.counted;
                    loc.local_max = std::max(loc.local_max, std::abs(net) / through);
                }
            }
        }
        return loc;
    };
    const LocalAudit agg = (pool && pool->thread_count() > 1 && g.nx * g.ny * g.nz >= 8192)
        ? pool->parallel_reduce(0, g.nx, 2, LocalAudit{}, scan_range,
            [](const LocalAudit& a, const LocalAudit& b) {
                return LocalAudit{std::max(a.local_max, b.local_max), a.counted + b.counted};
            })
        : scan_range(0, g.nx);
    result.counted_cells = agg.counted;
    result.local_residual = agg.local_max;
    double positive = 0., negative = 0.;
    for (std::size_t i = 0; i < g.nx; ++i)
        for (std::size_t k = 0; k < g.nz; ++k) {
            const double area = dx[i] * dz[k];
            const double in = finite(re[cell(g, i, 0, k)] * vv[yface(g, i, 0, k)] * area);
            const double out = finite(re[cell(g, i, g.ny - 1, k)] * vv[yface(g, i, g.ny, k)] * area);
            result.mass_in += in; result.mass_out += out;
            if (out >= 0.) positive += out; else negative -= out;
        }
    finite(result.mass_in); finite(result.mass_out);
    const double total = finite(positive + negative);
    result.backflow_fraction = total > 0. ? negative / total : 0.;
    result.global_residual = std::abs(result.mass_in) > 1e-14
        ? finite(std::abs(result.mass_out - result.mass_in) / std::abs(result.mass_in)) : 0.;
    return result;
}

SimpleMassAudit simple_mass_audit(int dimension, const GridView& g,
                                 SimpleFacesView<const double> velocity,
                                 ArrayView<const double> rho_eps,
                                 ArrayView<const unsigned char> excluded) {
    const auto n = check_grid(dimension, g);
    check_faces(dimension, g, velocity); field(rho_eps, n, 1); mask(excluded, n);
    return detail::simple_mass_audit_unchecked(dimension, g, velocity, rho_eps, excluded);
}

SimpleLegacyMass detail::simple_legacy_mass_residual_unchecked(int dimension, const GridView& g,
        SimpleFacesView<const double> velocity, ArrayView<const double> rho_eps, ThreadPool* pool) {
    const std::size_t sx = g.ny * g.nz, sy = g.nz;
    const double* dx = g.dx.data;
    const double* dy = g.dy.data;
    const double* dz = g.dz.data;
    const double* re = rho_eps.data;
    const double* vu = velocity.u.data;
    const double* vv = velocity.v.data;
    const double* vw = velocity.w.data;
    double inlet = 0.;
    for (std::size_t i = 0; i < g.nx; ++i)
        for (std::size_t k = 0; k < g.nz; ++k)
            inlet += re[cell(g, i, 0, k)] * std::abs(vv[yface(g, i, 0, k)]) * dx[i] * dz[k];
    finite(inlet);
    SimpleLegacyMass result{0., 1.};
    if (dimension == 2) {
        if (inlet < 1e-30) return result;
        for (std::size_t j = 1; j <= g.ny; ++j) {
            double plane = 0.;
            for (std::size_t i = 0; i < g.nx; ++i) {
                const double rho = j < g.ny
                    ? .5 * (re[cell(g, i, j - 1, 0)] + re[cell(g, i, j, 0)])
                    : re[cell(g, i, g.ny - 1, 0)];
                plane += rho * vv[yface(g, i, j, 0)] * dx[i];
            }
            result.residual = std::max(result.residual, finite(std::abs(plane - inlet) / inlet));
        }
    } else {
        result.reference = inlet > 1e-12 ? inlet : 1.;
        auto scan_range = [&](std::size_t i_lo, std::size_t i_hi) {
            double local_max = 0.;
            for (std::size_t i = i_lo; i < i_hi; ++i) {
                const double dxi = dx[i];
                for (std::size_t j = 0; j < g.ny; ++j) {
                    const double dyj = dy[j];
                    const double at = dxi * dyj;
                    const std::size_t p_base = (i * g.ny + j) * sy;
                    const std::size_t py_base = (i * (g.ny + 1) + j) * sy;
                    const std::size_t pz_base = (i * g.ny + j) * (sy + 1);
                    for (std::size_t k = 0; k < g.nz; ++k) {
                        const auto p = p_base + k;
                        const double dzk = dz[k];
                        const double center = re[p];
                        const auto py = py_base + k, pz = pz_base + k;
                        const double r0 = i + 1 < g.nx ? .5 * (center + re[p + sx]) : center;
                        const double r1 = i > 0 ? .5 * (re[p - sx] + center) : center;
                        const double r2 = j + 1 < g.ny ? .5 * (center + re[p + sy]) : center;
                        const double r3 = j > 0 ? .5 * (re[p - sy] + center) : center;
                        const double r4 = k + 1 < g.nz ? .5 * (center + re[p + 1]) : center;
                        const double r5 = k > 0 ? .5 * (re[p - 1] + center) : center;
                        const double div =
                            (r0 * vu[p + sx] - r1 * vu[p]) * (dyj * dzk)
                            + (r2 * vv[py + sy] - r3 * vv[py]) * (dxi * dzk)
                            + (r4 * vw[pz + 1] - r5 * vw[pz]) * at;
                        if (!std::isfinite(div)) throw std::domain_error("nonfinite SIMPLE pressure/continuity arithmetic");
                        local_max = std::max(local_max, std::abs(div));
                    }
                }
            }
            return local_max;
        };
        result.residual = (pool && pool->thread_count() > 1 && g.nx * g.ny * g.nz >= 8192)
            ? pool->parallel_reduce(0, g.nx, 2, 0., scan_range, [](double a, double b) { return std::max(a, b); })
            : scan_range(0, g.nx);
        result.residual = finite(result.residual / result.reference);
    }
    return result;
}

SimpleLegacyMass simple_legacy_mass_residual(int dimension, const GridView& g,
        SimpleFacesView<const double> velocity, ArrayView<const double> rho_eps) {
    const auto n = check_grid(dimension, g);
    check_faces(dimension, g, velocity); field(rho_eps, n, 1);
    return detail::simple_legacy_mass_residual_unchecked(dimension, g, velocity, rho_eps);
}

void simple_face_mass_flux(int dimension, const GridView& g,
                           SimpleFacesView<const double> velocity,
                           ArrayView<const double> rho_eps, SimpleFacesView<double> mass) {
    const auto n = check_grid(dimension, g);
    check_faces(dimension, g, velocity); field(rho_eps, n, 1);
    extent(mass.u, velocity.u.size); extent(mass.v, velocity.v.size); extent(mass.w, velocity.w.size);
    for (std::size_t i = 0; i <= g.nx; ++i)
        for (std::size_t j = 0; j < g.ny; ++j)
            for (std::size_t k = 0; k < g.nz; ++k) {
                const double rho = i == 0 ? rho_eps[cell(g, 0, j, k)]
                    : (i == g.nx ? rho_eps[cell(g, i - 1, j, k)]
                       : .5 * (rho_eps[cell(g, i - 1, j, k)] + rho_eps[cell(g, i, j, k)]));
                const auto p = cell(g, i, j, k);
                // The 3D thermal owner multiplies the two widths in separate
                // NumPy operations; preserve that rounding at this handoff.
                mass.u[p] = finite(dimension == 3
                    ? ((rho * velocity.u[p]) * g.dy[j]) * g.dz[k]
                    : rho * velocity.u[p] * (g.dy[j] * g.dz[k]));
            }
    for (std::size_t i = 0; i < g.nx; ++i)
        for (std::size_t j = 0; j <= g.ny; ++j)
            for (std::size_t k = 0; k < g.nz; ++k) {
                const double rho = j == 0 ? rho_eps[cell(g, i, 0, k)]
                    : (j == g.ny ? rho_eps[cell(g, i, j - 1, k)]
                       : .5 * (rho_eps[cell(g, i, j - 1, k)] + rho_eps[cell(g, i, j, k)]));
                const auto p = yface(g, i, j, k);
                mass.v[p] = finite(dimension == 3
                    ? ((rho * velocity.v[p]) * g.dx[i]) * g.dz[k]
                    : rho * velocity.v[p] * (g.dx[i] * g.dz[k]));
            }
    if (dimension == 3)
        for (std::size_t i = 0; i < g.nx; ++i)
            for (std::size_t j = 0; j < g.ny; ++j)
                for (std::size_t k = 0; k <= g.nz; ++k) {
                    const double rho = k == 0 ? rho_eps[cell(g, i, j, 0)]
                        : (k == g.nz ? rho_eps[cell(g, i, j, k - 1)]
                           : .5 * (rho_eps[cell(g, i, j, k - 1)] + rho_eps[cell(g, i, j, k)]));
                    const auto p = zface(g, i, j, k);
                    mass.w[p] = finite(((rho * velocity.w[p]) * g.dx[i]) * g.dy[j]);
                }
}

}  // namespace tpmshx
