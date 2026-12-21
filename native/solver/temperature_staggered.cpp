#include "tpmshx/temperature_staggered.hpp"
#include "tpmshx/superlu_solve.h"
#include "tpmshx/thread_pool.hpp"
#include "structured_pressure_gmg.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>

namespace tpmshx {
namespace {
using Vector = std::vector<double>;
using Coordinate = std::array<std::size_t, 3>;
using Faces = std::array<Vector, 3>;

template <class T> ArrayView<const double> view(const T& x) { return {x.data(), x.size()}; }

std::size_t product(std::size_t a, std::size_t b) {
    if (!a || !b || a > std::numeric_limits<std::size_t>::max() / b)
        throw std::invalid_argument("invalid staggered grid extent");
    return a * b;
}

template <class T> void check(ArrayView<T> x, std::size_t n, bool finite = true) {
    if (!x.data || x.size != n) throw std::invalid_argument("staggered array extent mismatch");
    if (finite) for (std::size_t p = 0; p < n; ++p)
        if (!std::isfinite(x[p])) throw std::invalid_argument("nonfinite staggered input");
}

void coefficient(ArrayView<const double> x, std::size_t n, bool positive = false) {
    check(x, n);
    for (std::size_t p = 0; p < n; ++p) if (positive ? x[p] <= 0. : x[p] < 0.)
        throw std::invalid_argument("invalid staggered coefficient");
}

struct Mesh {
    const GridView& g;
    std::size_t n;
    Coordinate counts, strides;
    std::array<ArrayView<const double>, 3> widths;
    explicit Mesh(const GridView& grid)
        : g(grid), n(product(product(g.nx, g.ny), g.nz)),
          counts{g.nx, g.ny, g.nz}, strides{g.ny * g.nz, g.nz, 1}, widths{g.dx, g.dy, g.dz} {
        for (std::size_t axis = 0; axis < 3; ++axis) coefficient(widths[axis], counts[axis], true);
    }
    std::size_t cell(const Coordinate& c) const { return (c[0] * g.ny + c[1]) * g.nz + c[2]; }
    std::size_t face(std::size_t axis, const Coordinate& c) const {
        return (c[0] * (g.ny + (axis == 1)) + c[1]) * (g.nz + (axis == 2)) + c[2];
    }
    std::size_t face_size(std::size_t axis) const { return product(n / counts[axis], counts[axis] + 1); }
    Coordinate point(std::size_t p) const { return {p / (g.ny * g.nz), (p / g.nz) % g.ny, p % g.nz}; }
    std::size_t neighbor(const Coordinate& c, std::size_t f) const {
        const auto p = cell(c), axis = f / 2;
        if (f % 2 == 0) return c[axis] > 0 ? p - strides[axis] : p;
        return c[axis] + 1 < counts[axis] ? p + strides[axis] : p;
    }
    double area(std::size_t axis, const Coordinate& c) const {
        return axis == 0 ? g.dy[c[1]] * g.dz[c[2]]
            : (axis == 1 ? g.dx[c[0]] * g.dz[c[2]] : g.dx[c[0]] * g.dy[c[1]]);
    }
    double divergence(const Faces& faces, const Coordinate& c) const {
        Coordinate e = c, north = c, t = c; ++e[0]; ++north[1]; ++t[2];
        return (faces[0][face(0, e)] - faces[0][face(0, c)])
            + (faces[1][face(1, north)] - faces[1][face(1, c)])
            + (faces[2][face(2, t)] - faces[2][face(2, c)]);
    }
};

struct Laplacian {
    std::vector<int> rows, columns;
    Vector values;
    explicit Laplacian(const Mesh& mesh) {
        if (mesh.n > static_cast<std::size_t>((std::numeric_limits<int>::max() - 1) / 9))
            throw std::invalid_argument("MAC grid exceeds native sparse index capacity");
        rows.reserve(mesh.n + 1);
        rows.push_back(0);
        for (std::size_t p = 0; p < mesh.n; ++p) {
            const auto c = mesh.point(p);
            std::array<int, 7> adjacent{};
            std::size_t cnt = 0;
            for (std::size_t f = 0; f < 6; ++f) {
                const auto nb = mesh.neighbor(c, f);
                if (nb != p) adjacent[cnt++] = static_cast<int>(nb);
            }
            const auto degree = cnt;
            adjacent[cnt++] = static_cast<int>(p);
            std::sort(adjacent.begin(), adjacent.begin() + static_cast<std::ptrdiff_t>(cnt));
            for (std::size_t q = 0; q < cnt; ++q) {
                const int column = adjacent[q];
                columns.push_back(column);
                values.push_back(column == static_cast<int>(p) ? static_cast<double>(degree) : -1.0);
            }
            rows.push_back(static_cast<int>(columns.size()));
        }
    }
    void multiply(const Vector& x, Vector& out) const {
        for (std::size_t p = 0; p + 1 < rows.size(); ++p) {
            double sum = 0.;
            for (int j = rows[p]; j < rows[p + 1]; ++j)
                sum += values[static_cast<std::size_t>(j)] * x[static_cast<std::size_t>(columns[static_cast<std::size_t>(j)])];
            out[p] = sum;
        }
    }
};

Vector bordered(const Laplacian& lap, ArrayView<const double> rhs) {
    const auto n = rhs.size;
    std::vector<int> rows{0}, columns, pc(n + 1), pr(n + 1);
    Vector values, x(n + 1, 0.);
    for (std::size_t i = 0; i < n; ++i) {
        for (int j = lap.rows[i]; j < lap.rows[i + 1]; ++j) {
            columns.push_back(lap.columns[static_cast<std::size_t>(j)]);
            values.push_back(lap.values[static_cast<std::size_t>(j)]);
        }
        columns.push_back(static_cast<int>(n));
        values.push_back(1.);
        rows.push_back(static_cast<int>(columns.size()));
        x[i] = rhs[i];
    }
    for (std::size_t i = 0; i < n; ++i) { columns.push_back(static_cast<int>(i)); values.push_back(1.); }
    rows.push_back(static_cast<int>(columns.size()));
    tpmshx_superlu_result result{};
    const int status = tpmshx_superlu_solve_csr(static_cast<int>(n + 1), static_cast<int>(values.size()),
        rows.data(), columns.data(), values.data(), x.data(), pc.data(), pr.data(), &result);
    if (status != TPMSHX_SUPERLU_OK || result.info != 0)
        throw std::runtime_error("MAC bordered SuperLU failed: " + std::to_string(status) + "/" + std::to_string(result.info) + " " + result.message);
    x.resize(n);
    const double mean = std::accumulate(x.begin(), x.end(), 0.0) / static_cast<double>(n);
    for (double& value : x) {
        value -= mean;
        if (!std::isfinite(value)) throw std::domain_error("nonfinite MAC bordered potential");
    }
    return x;
}

double dot(const Vector& a, const Vector& b) {
    return std::inner_product(a.begin(), a.end(), b.begin(), 0.0);
}

// Build pinned SPD unit-weight graph Laplacian (pin cell 0 -> phi[0] = 0).
PressureSystem build_pinned_laplacian(const Mesh& mesh) {
    PressureSystem sys;
    const std::size_t n = mesh.n;
    sys.row_offsets.resize(n + 1);
    sys.rhs.assign(n, 0.);
    sys.pin_mask.assign(n, 0);
    sys.pin_mask[0] = 1;
    sys.columns.reserve(n * 7);
    sys.values.reserve(n * 7);
    for (std::size_t p = 0; p < n; ++p) {
        sys.row_offsets[p] = static_cast<int>(sys.columns.size());
        if (p == 0) {
            sys.columns.push_back(0);
            sys.values.push_back(1.);
            continue;
        }
        const auto c = mesh.point(p);
        std::array<int, 7> adj{};
        std::size_t cnt = 0;
        for (std::size_t f = 0; f < 6; ++f) {
            const auto nb = mesh.neighbor(c, f);
            if (nb != p) adj[cnt++] = static_cast<int>(nb);
        }
        const auto degree = cnt;
        adj[cnt++] = static_cast<int>(p);
        std::sort(adj.begin(), adj.begin() + static_cast<std::ptrdiff_t>(cnt));
        for (std::size_t q = 0; q < cnt; ++q) {
            const int col = adj[q];
            if (col == 0) continue;  // Pinned column eliminated (x[0] = 0).
            sys.columns.push_back(col);
            sys.values.push_back(col == static_cast<int>(p) ? static_cast<double>(degree) : -1.);
        }
    }
    sys.row_offsets[n] = static_cast<int>(sys.columns.size());
    return sys;
}

}  // namespace

struct StaggeredTemperatureDriver::Impl {
    Coordinate shape{};
    PressureSystem pinned_sys;
    pressure_gmg::StructuredPressureGmg gmg;
    ThreadPool pool{1};

    void ensure_gmg(const Mesh& mesh, std::size_t cpu_threads) {
        if (cpu_threads > 1 && mesh.n >= 16384) pool.resize(cpu_threads);
        if (shape == mesh.counts && gmg.valid()) return;
        shape = mesh.counts;
        pinned_sys = build_pinned_laplacian(mesh);
        if (!gmg.build(pinned_sys, mesh.g.nx, mesh.g.ny, mesh.g.nz, pool)) {
            gmg.clear();
        }
    }

    MacProjectionResult project(const GridView& grid,
        ArrayView<const double> epsilon, ArrayView<const double> rho_cp,
        const std::array<ArrayView<const double>, 3>& velocity,
        std::size_t cpu_threads) {
        const Mesh mesh(grid);
        coefficient(epsilon, mesh.n);
        coefficient(rho_cp, mesh.n, true);
        MacProjectionResult result;
        Faces capacity, flux;
        for (std::size_t axis = 0; axis < 3; ++axis) {
            check(velocity[axis], mesh.face_size(axis));
            result.velocity[axis].assign(velocity[axis].data, velocity[axis].data + velocity[axis].size);
            capacity[axis].resize(velocity[axis].size);
            flux[axis].resize(velocity[axis].size);
            auto extent = mesh.counts; ++extent[axis];
            for (std::size_t i = 0; i < extent[0]; ++i) for (std::size_t j = 0; j < extent[1]; ++j)
                for (std::size_t k = 0; k < extent[2]; ++k) {
                    const Coordinate c{i, j, k};
                    const auto pos = c[axis], count = mesh.counts[axis], p = mesh.face(axis, c);
                    auto lo = c, hi = c;
                    lo[axis] = pos == 0 ? 0 : pos - 1;
                    hi[axis] = std::min(pos, count - 1);
                    const auto l = mesh.cell(lo), r = mesh.cell(hi);
                    const double coef = pos > 0 && pos < count
                        ? .5 * (epsilon[l] * rho_cp[l] + epsilon[r] * rho_cp[r])
                        : epsilon[l] * rho_cp[l];
                    capacity[axis][p] = coef * mesh.area(axis, c);
                    flux[axis][p] = coef * velocity[axis][p] * mesh.area(axis, c);
                    if (!std::isfinite(flux[axis][p])) throw std::domain_error("nonfinite MAC input flux");
                }
        }
        Vector rhs(mesh.n);
        double scale = 1e-300, maximum = 0.;
        for (const auto& axis : flux) for (double f : axis) scale = std::max(scale, std::abs(f));
        for (std::size_t p = 0; p < mesh.n; ++p) {
            rhs[p] = mesh.divergence(flux, mesh.point(p));
            maximum = std::max(maximum, std::abs(rhs[p]));
        }
        result.potential.assign(mesh.n, 0.);
        result.info.rhs_mean = std::accumulate(rhs.begin(), rhs.end(), 0.0) / static_cast<double>(mesh.n);
        if (maximum <= 1e-9 * scale) { result.info.skipped = true; return result; }

        Vector b = rhs;
        for (double& v : b) v -= result.info.rhs_mean;
        const double b_norm = std::sqrt(dot(b, b));
        bool converged = (b_norm == 0.);

        if (!converged && mesh.n >= 256) {
            ensure_gmg(mesh, cpu_threads);
            if (gmg.valid()) {
                pinned_sys.rhs = b;
                pinned_sys.rhs[0] = 0.;
                auto pcg = gmg.solve_pcg(pinned_sys, 1e-10, 200, pool, false);
                result.info.cg_iterations = pcg.iterations;
                if (pcg.converged && pcg.x.size() == mesh.n) {
                    const double mean = std::accumulate(pcg.x.begin(), pcg.x.end(), 0.0) / static_cast<double>(mesh.n);
                    for (double& v : pcg.x) v -= mean;
                    // Verify true Neumann residual L*phi - b directly on the unweighted graph Laplacian.
                    double res_sq = 0.;
                    for (std::size_t p = 0; p < mesh.n; ++p) {
                        const auto c = mesh.point(p);
                        double lp = 0.;
                        for (std::size_t f = 0; f < 6; ++f) {
                            const auto nb = mesh.neighbor(c, f);
                            if (nb != p) lp += pcg.x[p] - pcg.x[nb];
                        }
                        const double d = lp - b[p];
                        res_sq += d * d;
                    }
                    const double rel = std::sqrt(res_sq) / b_norm;
                    if (std::isfinite(rel) && rel <= 1e-9) {
                        result.potential = std::move(pcg.x);
                        result.info.residual_relative = rel;
                        converged = true;
                    }
                }
            }
        }

        if (!converged) {
            const Laplacian lap(mesh);
            result.info.used_bordered_lu = true;
            result.potential = bordered(lap, view(rhs));
            Vector q(mesh.n);
            lap.multiply(result.potential, q);
            for (std::size_t j = 0; j < mesh.n; ++j) q[j] -= b[j];
            result.info.residual_relative = b_norm > 0. ? std::sqrt(dot(q, q)) / b_norm : std::sqrt(dot(q, q));
        }

        for (std::size_t axis = 0; axis < 3; ++axis) {
            auto extent = mesh.counts;
            for (std::size_t i = 0; i < extent[0]; ++i) for (std::size_t j = 0; j < extent[1]; ++j)
                for (std::size_t k = 0; k < extent[2]; ++k) {
                    const Coordinate c{i, j, k};
                    if (c[axis] == 0) continue;
                    const auto pcell = mesh.cell(c), f = mesh.face(axis, c);
                    result.velocity[axis][f] += (result.potential[pcell] - result.potential[pcell - mesh.strides[axis]])
                        / (capacity[axis][f] + 1e-30);
                    if (!std::isfinite(result.velocity[axis][f]))
                        throw std::domain_error("nonfinite MAC projected velocity");
                }
        }
        return result;
    }
};

StaggeredTemperatureDriver::StaggeredTemperatureDriver() : impl_(std::make_unique<Impl>()) {}
StaggeredTemperatureDriver::~StaggeredTemperatureDriver() = default;

Vector solve_mac_neumann_bordered(const GridView& grid, ArrayView<const double> divergence) {
    const Mesh mesh(grid);
    check(divergence, mesh.n);
    return bordered(Laplacian(mesh), divergence);
}

MacProjectionResult StaggeredTemperatureDriver::project_capacity_faces(const GridView& grid,
    ArrayView<const double> epsilon, ArrayView<const double> rho_cp,
    const std::array<ArrayView<const double>, 3>& velocity, std::size_t cpu_threads) {
    return impl_->project(grid, epsilon, rho_cp, velocity, cpu_threads);
}

}  // namespace tpmshx
