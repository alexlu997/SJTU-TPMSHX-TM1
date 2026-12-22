#include "thermal/enthalpy_jacobian.hpp"
#include "thermal/energy_fv_rows.hpp"
#include "tpmshx/conservative_energy.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace tpmshx::enthalpy_detail {
namespace {

struct EnthalpyFaceDeriv {
    int count = 0;
    std::array<std::size_t, 2> cells{};
    std::array<double, 2> weights{};
};

std::size_t face_idx_3d(const GridView& g, std::size_t axis,
                        std::size_t i, std::size_t j, std::size_t k) noexcept {
    return (i * (g.ny + (axis == 1)) + j) * (g.nz + (axis == 2)) + k;
}

// Active-branch dh_f / dh_k derivative matching conservative_energy.cpp's
// enthalpy_gradients + enthalpy_sou_correction + inward_boundary_power.
EnthalpyFaceDeriv reconstruct_enthalpy_face_deriv(
    const detail::EnergyMesh& mesh,
    const std::array<ArrayView<const double>, 3>& mass,
    ArrayView<const double> h,
    double h_in,
    std::size_t axis,
    const std::array<std::size_t, 3>& fc,
    double m) noexcept {
    EnthalpyFaceDeriv out;
    const std::size_t pos = fc[axis];
    const std::size_t count = mesh.count[axis];
    if ((pos == 0 && m > 0.) || (pos == count && m < 0.)) {
        return out;  // Prescribed inlet enthalpy h_in -> zero derivative.
    }
    const std::size_t u = (m >= 0.) ? (pos == 0 ? 0 : pos - 1) : std::min(pos, count - 1);
    auto uc = fc;
    uc[axis] = u;
    const std::size_t up_cell = uc[0] * mesh.stride[0] + uc[1] * mesh.stride[1] + uc[2];
    if (count == 1) {
        out.count = 1;
        out.cells[0] = up_cell;
        out.weights[0] = 1.;
        return out;
    }

    const auto width = mesh.width[axis];
    const double d = width[u];
    const double offset = (m >= 0. ? 0.5 : -0.5) * d;
    const std::size_t stride = mesh.stride[axis];

    bool have_left = false, left_inlet = false;
    bool have_right = false, right_inlet = false;
    double left = 0., right = 0., dm = 0., dp = 0.;

    if (u > 0) {
        dm = 0.5 * (d + width[u - 1]);
        left = (h[up_cell] - h[up_cell - stride]) / dm;
        have_left = true;
    } else {
        const std::size_t fl = face_idx_3d(mesh.g, axis, uc[0], uc[1], uc[2]);
        if (mass[axis][fl] > 0.) {
            dm = 0.5 * d;
            left = (h[up_cell] - h_in) / dm;
            have_left = true;
            left_inlet = true;
        }
    }
    if (u + 1 < count) {
        dp = 0.5 * (d + width[u + 1]);
        right = (h[up_cell + stride] - h[up_cell]) / dp;
        have_right = true;
    } else {
        const std::size_t fh = face_idx_3d(mesh.g, axis, uc[0], uc[1], uc[2]) + stride;
        if (mass[axis][fh] < 0.) {
            dp = 0.5 * d;
            right = (h_in - h[up_cell]) / dp;
            have_right = true;
            right_inlet = true;
        }
    }

    int branch = 0;  // 0=zero grad, 1=left, 2=right
    if (have_left && have_right) {
        if ((left > 0. && right > 0.) || (left < 0. && right < 0.)) {
            branch = (std::abs(left) <= std::abs(right)) ? 1 : 2;
        }
    } else if (have_left) {
        branch = 1;
    } else if (have_right) {
        branch = 2;
    }

    if (branch == 0) {
        out.count = 1;
        out.cells[0] = up_cell;
        out.weights[0] = 1.;
    } else if (branch == 1) {
        const double s = offset / dm;
        if (left_inlet) {
            out.count = 1;
            out.cells[0] = up_cell;
            out.weights[0] = 1. + s;
        } else {
            out.count = 2;
            out.cells[0] = up_cell;
            out.weights[0] = 1. + s;
            out.cells[1] = up_cell - stride;
            out.weights[1] = -s;
        }
    } else {
        const double s = offset / dp;
        if (right_inlet) {
            out.count = 1;
            out.cells[0] = up_cell;
            out.weights[0] = 1. - s;
        } else {
            out.count = 2;
            out.cells[0] = up_cell;
            out.weights[0] = 1. - s;
            out.cells[1] = up_cell + stride;
            out.weights[1] = s;
        }
    }
    return out;
}

}  // namespace

void build_enthalpy_jacobian_pattern(
    const GridView& grid,
    const std::array<EnthalpyJacobianSide, 2>& sides,
    Eigen::SparseMatrix<double, Eigen::RowMajor>& jacobian,
    ThreadPool& pool) {
    const std::size_t n = grid.nx * grid.ny * grid.nz;
    const int dof = static_cast<int>(3 * n);
    const detail::EnergyMesh mesh(grid);
    const std::size_t est_per_cell = grid.nz > 1 ? 36U : 24U;
    jacobian.resize(dof, dof);

    auto fill_cell_cols = [&](std::size_t p, std::array<std::array<int, 48>, 3>& cols, std::array<int, 3>& cnts) {
        const auto c = mesh.coord(p);
        const int base = static_cast<int>(3 * p);
        auto add_col = [](std::array<int, 48>& buf, int& cnt, int col) {
            for (int i = 0; i < cnt; ++i) if (buf[static_cast<std::size_t>(i)] == col) return;
            buf[static_cast<std::size_t>(cnt++)] = col;
        };
        for (int s = 0; s < 2; ++s) {
            int cnt = 0;
            const int row = base + s;
            add_col(cols[static_cast<std::size_t>(s)], cnt, row);
            add_col(cols[static_cast<std::size_t>(s)], cnt, base + 2);
            for (std::size_t ax = 0; ax < 3; ++ax) {
                if (mesh.inside(c, ax, -1)) add_col(cols[static_cast<std::size_t>(s)], cnt, static_cast<int>(3 * mesh.neighbor(p, ax, -1)) + s);
                if (mesh.inside(c, ax, 1)) add_col(cols[static_cast<std::size_t>(s)], cnt, static_cast<int>(3 * mesh.neighbor(p, ax, 1)) + s);
            }
            const auto& mass = sides[static_cast<std::size_t>(s)].mass;
            for (std::size_t ax = 0; ax < 3; ++ax) {
                const std::size_t count = mesh.count[ax];
                for (std::size_t sf = 0; sf < 2; ++sf) {
                    auto fc = c;
                    fc[ax] = c[ax] + sf;
                    const double m = mass[ax][face_idx_3d(grid, ax, fc[0], fc[1], fc[2])];
                    if (m == 0.) continue;
                    const std::size_t pos = fc[ax];
                    if ((pos == 0 && m > 0.) || (pos == count && m < 0.)) continue;
                    const std::size_t u = (m >= 0.) ? (pos == 0 ? 0 : pos - 1) : std::min(pos, count - 1);
                    auto uc = fc;
                    uc[ax] = u;
                    const std::size_t up_cell = uc[0] * mesh.stride[0] + uc[1] * mesh.stride[1] + uc[2];
                    add_col(cols[static_cast<std::size_t>(s)], cnt, static_cast<int>(3 * up_cell) + s);
                    if (u > 0) add_col(cols[static_cast<std::size_t>(s)], cnt, static_cast<int>(3 * (up_cell - mesh.stride[ax])) + s);
                    if (u + 1 < count) add_col(cols[static_cast<std::size_t>(s)], cnt, static_cast<int>(3 * (up_cell + mesh.stride[ax])) + s);
                }
            }
            std::sort(cols[static_cast<std::size_t>(s)].begin(), cols[static_cast<std::size_t>(s)].begin() + cnt);
            cnts[static_cast<std::size_t>(s)] = cnt;
        }
        int cnt = 0;
        add_col(cols[2], cnt, base + 0);
        add_col(cols[2], cnt, base + 1);
        add_col(cols[2], cnt, base + 2);
        for (std::size_t ax = 0; ax < 3; ++ax) {
            if (mesh.inside(c, ax, -1)) add_col(cols[2], cnt, static_cast<int>(3 * mesh.neighbor(p, ax, -1)) + 2);
            if (mesh.inside(c, ax, 1)) add_col(cols[2], cnt, static_cast<int>(3 * mesh.neighbor(p, ax, 1)) + 2);
        }
        std::sort(cols[2].begin(), cols[2].begin() + cnt);
        cnts[2] = cnt;
    };

    if (pool.thread_count() > 1 && n >= 8192) {
        std::vector<int> row_counts(static_cast<std::size_t>(dof), 0);
        pool.parallel_for(0, n, 2048, [&](std::size_t lo, std::size_t hi) {
            std::array<std::array<int, 48>, 3> cols{};
            std::array<int, 3> cnts{};
            for (std::size_t p = lo; p < hi; ++p) {
                fill_cell_cols(p, cols, cnts);
                row_counts[3 * p + 0] = cnts[0];
                row_counts[3 * p + 1] = cnts[1];
                row_counts[3 * p + 2] = cnts[2];
            }
        });
        int running = 0;
        int* outer = jacobian.outerIndexPtr();
        for (int r = 0; r < dof; ++r) {
            outer[r] = running;
            running += row_counts[static_cast<std::size_t>(r)];
        }
        outer[dof] = running;
        jacobian.resizeNonZeros(running);
        int* inner = jacobian.innerIndexPtr();
        double* vals = jacobian.valuePtr();
        pool.parallel_for(0, n, 2048, [&](std::size_t lo, std::size_t hi) {
            std::array<std::array<int, 48>, 3> cols{};
            std::array<int, 3> cnts{};
            for (std::size_t p = lo; p < hi; ++p) {
                fill_cell_cols(p, cols, cnts);
                for (int s = 0; s < 3; ++s) {
                    const int pos = outer[3 * p + static_cast<std::size_t>(s)];
                    const int cnt = cnts[static_cast<std::size_t>(s)];
                    for (int q = 0; q < cnt; ++q) {
                        inner[pos + q] = cols[static_cast<std::size_t>(s)][static_cast<std::size_t>(q)];
                        vals[pos + q] = 0.;
                    }
                }
            }
        });
    } else {
        jacobian.reserve(static_cast<Eigen::Index>(est_per_cell * n));
        std::array<std::array<int, 48>, 3> cols{};
        std::array<int, 3> cnts{};
        for (std::size_t p = 0; p < n; ++p) {
            fill_cell_cols(p, cols, cnts);
            for (int s = 0; s < 3; ++s) {
                const int row = static_cast<int>(3 * p) + s;
                jacobian.startVec(row);
                for (int q = 0; q < cnts[static_cast<std::size_t>(s)]; ++q) {
                    jacobian.insertBackByOuterInner(row, cols[static_cast<std::size_t>(s)][static_cast<std::size_t>(q)]) = 0.;
                }
            }
        }
        jacobian.finalize();
        jacobian.makeCompressed();
    }
}

void assemble_enthalpy_jacobian(
    const GridView& grid,
    const std::array<EnthalpyJacobianSide, 2>& sides,
    ArrayView<const double> k_ss,
    bool second_order,
    Eigen::SparseMatrix<double, Eigen::RowMajor>& jacobian,
    ThreadPool& pool) {
    const std::size_t n = grid.nx * grid.ny * grid.nz;
    const detail::EnergyMesh mesh(grid);
    const int* outer = jacobian.outerIndexPtr();
    const int* inner = jacobian.innerIndexPtr();
    double* vals = jacobian.valuePtr();

    auto add_val = [&](int row, int col, double v) {
        const int begin = outer[row], end = outer[row + 1];
        const int* it = std::lower_bound(inner + begin, inner + end, col);
        vals[it - inner] += v;
    };

    auto run_slabs = [&](std::size_t i_lo, std::size_t i_hi) {
        for (std::size_t i = i_lo; i < i_hi; ++i) {
            for (std::size_t j = 0; j < grid.ny; ++j) {
                for (std::size_t k = 0; k < grid.nz; ++k) {
                    const std::array<std::size_t, 3> c{i, j, k};
                    const std::size_t p = (i * grid.ny + j) * grid.nz + k;
                    const double vol = mesh.volume(c);
                    const double ha = sides[0].hv[p] * vol;
                    const double hb = sides[1].hv[p] * vol;
                    const int base = static_cast<int>(3 * p);

                    std::fill(vals + outer[base], vals + outer[base + 3], 0.);

                    for (int s = 0; s < 2; ++s) {
                        const int row = base + s;
                        const auto& sd = sides[static_cast<std::size_t>(s)];
                        const double exch = (s == 0) ? ha : hb;
                        const auto diff = detail::energy_diffusion(mesh, sd.k, p);
                        double diag = exch;
                        for (std::size_t ax = 0; ax < 3; ++ax) {
                            for (int sign : {-1, 1}) {
                                const double G = diff.face[2 * ax + (sign > 0)];
                                if (G != 0. && mesh.inside(c, ax, sign)) {
                                    diag += G;
                                    add_val(row, static_cast<int>(3 * mesh.neighbor(p, ax, sign)) + s, -G);
                                }
                            }
                        }
                        add_val(row, row, diag);
                        if (exch != 0.) add_val(row, base + 2, -exch);

                        for (std::size_t ax = 0; ax < 3; ++ax) {
                            const std::size_t count = mesh.count[ax];
                            for (std::size_t sf = 0; sf < 2; ++sf) {
                                auto fc = c;
                                fc[ax] = c[ax] + sf;
                                const double m = sd.mass[ax][face_idx_3d(grid, ax, fc[0], fc[1], fc[2])];
                                if (m == 0.) continue;
                                const double out_sign = (sf == 1) ? 1. : -1.;
                                if (second_order) {
                                    const auto fd = reconstruct_enthalpy_face_deriv(mesh, sd.mass, sd.h, sd.hin, ax, fc, m);
                                    for (int q = 0; q < fd.count; ++q) {
                                        const std::size_t col_cell = fd.cells[static_cast<std::size_t>(q)];
                                        const double contrib = out_sign * m * fd.weights[static_cast<std::size_t>(q)] * sd.cp[col_cell];
                                        add_val(row, static_cast<int>(3 * col_cell) + s, contrib);
                                    }
                                } else {
                                    const std::size_t pos = fc[ax];
                                    if ((pos == 0 && m > 0.) || (pos == count && m < 0.)) continue;
                                    const std::size_t u = (m >= 0.) ? (pos == 0 ? 0 : pos - 1) : std::min(pos, count - 1);
                                    auto uc = fc;
                                    uc[ax] = u;
                                    const std::size_t up_cell = uc[0] * mesh.stride[0] + uc[1] * mesh.stride[1] + uc[2];
                                    add_val(row, static_cast<int>(3 * up_cell) + s, out_sign * m * sd.cp[up_cell]);
                                }
                            }
                        }
                    }

                    const int rs_row = base + 2;
                    const auto sdiff = detail::energy_diffusion(mesh, k_ss, p);
                    double sdiag = ha + hb;
                    for (std::size_t ax = 0; ax < 3; ++ax) {
                        for (int sign : {-1, 1}) {
                            const double G = sdiff.face[2 * ax + (sign > 0)];
                            if (G != 0. && mesh.inside(c, ax, sign)) {
                                sdiag += G;
                                add_val(rs_row, static_cast<int>(3 * mesh.neighbor(p, ax, sign)) + 2, -G);
                            }
                        }
                    }
                    add_val(rs_row, rs_row, sdiag);
                    if (ha != 0.) add_val(rs_row, base + 0, -ha);
                    if (hb != 0.) add_val(rs_row, base + 1, -hb);
                }
            }
        }
    };
    if (pool.thread_count() > 1 && n >= 8192) pool.parallel_for(0, grid.nx, 2, run_slabs);
    else run_slabs(0, grid.nx);
}

}  // namespace tpmshx::enthalpy_detail
