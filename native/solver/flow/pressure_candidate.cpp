#include "tpmshx/pressure_candidate.hpp"
#include "tpmshx/superlu_solve.h"
#include "tpmshx/thread_pool.hpp"
#include "linalg/classical_amg.hpp"
#include "flow/structured_pressure_gmg.hpp"

#include <Eigen/SparseCholesky>
#include <Eigen/SparseCore>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace tpmshx {
namespace {
using Clock = std::chrono::steady_clock;
constexpr double direct_residual_tolerance = 1e-10;
constexpr double pin_tolerance = 1e-10;
constexpr std::size_t minimum_amg_cells = 480, maximum_strict_amg_cells = 2000;
constexpr std::size_t iteration_limit = 200;

double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now()-start).count();
}

double norm(const std::vector<double>& x) {
    double sum = 0.;
    for (const auto v : x) sum += v * v;
    if (std::isfinite(sum) && sum > 0.) {
        const double r = std::sqrt(sum);
        if (std::isfinite(r)) return r;
    }
    // Overflow/underflow-safe fallback.
    double max_abs = 0.;
    for (const auto v : x) {
        if (!std::isfinite(v)) throw std::domain_error("nonfinite pressure vector norm");
        max_abs = std::max(max_abs, std::abs(v));
    }
    if (max_abs == 0.) return 0.;
    double scaled = 0.;
    const double inv = 1. / max_abs;
    for (const auto v : x) {
        const double s = v * inv;
        scaled += s * s;
    }
    const double result = max_abs * std::sqrt(scaled);
    if (!std::isfinite(result)) throw std::domain_error("nonfinite pressure vector norm");
    return result;
}

std::vector<double> validate(const PressureSystem& a, const PressureControl& control) {
    const auto n = a.rhs.size(), nnz = a.values.size();
    if (!n || n > static_cast<std::size_t>(std::numeric_limits<int>::max())
        || nnz > static_cast<std::size_t>(std::numeric_limits<int>::max())
        || a.row_offsets.size() != n+1 || a.columns.size() != nnz
        || a.pin_mask.size() != n || a.row_offsets.front() != 0
        || a.row_offsets.back() != static_cast<int>(nnz))
        throw std::invalid_argument("invalid pressure CSR extents");
    if ((control.dimension != 2 && control.dimension != 3)
        || !std::isfinite(control.relative_tolerance)
        || control.relative_tolerance < 1e-7 || control.relative_tolerance > 1e-3
        || !std::isfinite(control.diagonal_drift_threshold)
        || control.diagonal_drift_threshold < 0.)
        throw std::invalid_argument("invalid pressure controls");
    std::vector<double> diagonal;
    diagonal.reserve(n);
    bool have_pin = false;
    for (std::size_t row = 0; row < n; ++row) {
        const int begin = a.row_offsets[row], end = a.row_offsets[row+1];
        if (begin < 0 || end <= begin || end > static_cast<int>(nnz)
            || !std::isfinite(a.rhs[row]) || a.pin_mask[row] > 1)
            throw std::invalid_argument("invalid pressure CSR row, rhs or pin mask");
        int previous = -1;
        double d = 0.;
        bool unit = true;
        for (int k = begin; k < end; ++k) {
            const auto col = a.columns[k];
            const auto value = a.values[k];
            if (col <= previous || col < 0 || col >= static_cast<int>(n) || !std::isfinite(value))
                throw std::invalid_argument("pressure CSR must be finite, sorted and duplicate-free");
            previous = col;
            if (col == static_cast<int>(row)) d = value;
            else if (value != 0.) unit = false;
        }
        if (!(d > 0.)) throw std::invalid_argument("pressure diagonal must be positive");
        if (a.pin_mask[row]) {
            have_pin = true;
            if (!unit || d != 1. || a.rhs[row] != 0.)
                throw std::invalid_argument("pressure pin must be an original unit row with zero rhs");
        } else {
            diagonal.push_back(d);
        }
    }
    if (!have_pin) throw std::invalid_argument("pressure correction requires a recorded Dirichlet pin");
    return diagonal;
}

void audit(const PressureSystem& a, const std::vector<double>& x, PressureResult& result,
           ThreadPool* pool = nullptr) {
    const std::size_t n = a.rhs.size();
    result.pin_max_abs = 0.;
    double res_sq = 0., rhs_sq = 0.;
    if (pool && pool->thread_count() > 1 && n >= 8192) {
        struct Acc { double res_sq = 0., rhs_sq = 0., pin_max = 0.; int nonfinite = 0; };
        const Acc tot = pool->parallel_reduce(
            0, n, 4096, Acc{},
            [&](std::size_t lo, std::size_t hi) {
                Acc loc;
                const int* roff = a.row_offsets.data();
                const int* cols = a.columns.data();
                const double* vals = a.values.data();
                const double* rhs = a.rhs.data();
                const double* xp = x.data();
                const unsigned char* pin = a.pin_mask.data();
                for (std::size_t row = lo; row < hi; ++row) {
                    const double xr = xp[row];
                    if (!std::isfinite(xr)) { loc.nonfinite = 1; return loc; }
                    double product = 0.;
                    const int begin = roff[row], end = roff[row + 1];
                    for (int k = begin; k < end; ++k) product += vals[k] * xp[cols[k]];
                    const double b = rhs[row];
                    const double r = product - b;
                    loc.res_sq += r * r;
                    loc.rhs_sq += b * b;
                    if (pin[row]) loc.pin_max = std::max(loc.pin_max, std::abs(xr));
                }
                return loc;
            },
            [](const Acc& u, const Acc& v) {
                return Acc{u.res_sq + v.res_sq, u.rhs_sq + v.rhs_sq,
                           std::max(u.pin_max, v.pin_max), u.nonfinite | v.nonfinite};
            });
        if (tot.nonfinite) throw std::domain_error("nonfinite pressure solution");
        res_sq = tot.res_sq;
        rhs_sq = tot.rhs_sq;
        result.pin_max_abs = tot.pin_max;
    } else {
        for (std::size_t row = 0; row < n; ++row) {
            const double xr = x[row];
            if (!std::isfinite(xr)) throw std::domain_error("nonfinite pressure solution");
            double product = 0.;
            const int begin = a.row_offsets[row], end = a.row_offsets[row + 1];
            for (int k = begin; k < end; ++k)
                product += a.values[k] * x[a.columns[k]];
            const double b = a.rhs[row];
            const double r = product - b;
            res_sq += r * r;
            rhs_sq += b * b;
            if (a.pin_mask[row]) result.pin_max_abs = std::max(result.pin_max_abs, std::abs(xr));
        }
    }
    if (std::isfinite(res_sq) && std::isfinite(rhs_sq) && (res_sq > 0. || rhs_sq > 0.)) {
        result.absolute_residual = std::sqrt(res_sq);
        const double bnorm = std::sqrt(rhs_sq);
        result.relative_residual = bnorm == 0. ? result.absolute_residual : result.absolute_residual / bnorm;
        if (std::isfinite(result.relative_residual)) return;
    }
    // Overflow/underflow-safe fallback for extreme scales.
    std::vector<double> residual(n);
    for (std::size_t row = 0; row < n; ++row) {
        double product = 0.;
        for (int k = a.row_offsets[row]; k < a.row_offsets[row + 1]; ++k)
            product += a.values[k] * x[a.columns[k]];
        residual[row] = product - a.rhs[row];
    }
    result.absolute_residual = norm(residual);
    const double bnorm = norm(a.rhs);
    result.relative_residual = bnorm == 0. ? result.absolute_residual : result.absolute_residual / bnorm;
    if (!std::isfinite(result.relative_residual)) throw std::domain_error("nonfinite original pressure residual");
}

struct DirectOrdering {
    // A restored stream computes this order again from its current graph and pins.
    std::vector<int> row_offsets, columns;
    std::vector<unsigned char> pins;
    std::vector<int> permutation;
};

// Cached symbolic + numeric SPD sparse Cholesky (SimplicialLDLT) for 2D and small 3D
// pressure Poisson matrices. Eliminates pin columns (where x[pin] = 0) so the matrix
// is strictly symmetric positive definite with the exact same solution.
struct SymmetricDirectCache {
    using SparseCol = Eigen::SparseMatrix<double, Eigen::ColMajor, int>;
    std::vector<int> row_offsets, columns;
    std::vector<unsigned char> pins;
    bool pattern_valid = false;
    bool symmetric = false;
    // Lower-triangular CSC pattern mapping: for each CSC entry k, src_idx[k] is the
    // index into PressureSystem::values (and peer_idx[k] is the upper-triangle transpose
    // entry to verify symmetry, or -1 for diagonal entries).
    SparseCol mat;
    std::vector<int> src_idx;
    std::vector<int> peer_idx;
    Eigen::SimplicialLDLT<SparseCol, Eigen::Lower> ldlt;

    bool try_solve(const PressureSystem& a, PressureResult& result) {
        const auto started = Clock::now();
        const int n = static_cast<int>(a.rhs.size());
        const bool same_pattern = pattern_valid
            && row_offsets == a.row_offsets
            && columns == a.columns
            && pins == a.pin_mask;
        if (!same_pattern) {
            pattern_valid = false;
            symmetric = false;
            // Build CSC lower-triangular structure (row >= col) omitting pin columns (since x[pin]=0).
            std::vector<int> col_counts(static_cast<std::size_t>(n), 0);
            for (int row = 0; row < n; ++row) {
                if (a.pin_mask[row]) {
                    ++col_counts[row];
                    continue;
                }
                for (int k = a.row_offsets[row]; k < a.row_offsets[row + 1]; ++k) {
                    const int col = a.columns[k];
                    if (col > row) break;
                    if (col < row && a.pin_mask[col]) continue;
                    ++col_counts[col];
                }
            }
            mat.resize(n, n);
            int total_nnz = 0;
            int* outer = mat.outerIndexPtr();
            for (int c = 0; c < n; ++c) {
                outer[c] = total_nnz;
                total_nnz += col_counts[c];
            }
            outer[n] = total_nnz;
            mat.resizeNonZeros(total_nnz);
            int* inner = mat.innerIndexPtr();
            double* values = mat.valuePtr();
            src_idx.assign(static_cast<std::size_t>(total_nnz), -1);
            peer_idx.assign(static_cast<std::size_t>(total_nnz), -1);
            std::vector<int> col_pos(outer, outer + n);
            bool struct_sym = true;
            for (int row = 0; row < n && struct_sym; ++row) {
                if (a.pin_mask[row]) {
                    const int pos = col_pos[row]++;
                    inner[pos] = row;
                    values[pos] = 1.;
                    for (int k = a.row_offsets[row]; k < a.row_offsets[row + 1]; ++k) {
                        if (a.columns[k] == row) { src_idx[pos] = k; break; }
                    }
                    continue;
                }
                for (int k = a.row_offsets[row]; k < a.row_offsets[row + 1]; ++k) {
                    const int col = a.columns[k];
                    if (col > row) break;
                    if (col < row && a.pin_mask[col]) continue;
                    const int pos = col_pos[col]++;
                    inner[pos] = row;
                    values[pos] = a.values[k];
                    src_idx[pos] = k;
                    if (col < row) {
                        // Locate symmetric peer A(col, row) in row `col`.
                        const int* cbegin = a.columns.data() + a.row_offsets[col];
                        const int* cend = a.columns.data() + a.row_offsets[col + 1];
                        const int* it = std::lower_bound(cbegin, cend, row);
                        if (it == cend || *it != row) {
                            struct_sym = false;
                            break;
                        }
                        peer_idx[pos] = static_cast<int>(it - a.columns.data());
                    }
                }
            }
            // Verify no extra upper entries without a lower peer (excluding pin columns).
            if (struct_sym) {
                for (int row = 0; row < n && struct_sym; ++row) {
                    if (a.pin_mask[row]) continue;
                    for (int k = a.row_offsets[row]; k < a.row_offsets[row + 1]; ++k) {
                        const int col = a.columns[k];
                        if (col <= row || a.pin_mask[col]) continue;
                        const int* cbegin = a.columns.data() + a.row_offsets[col];
                        const int* cend = a.columns.data() + a.row_offsets[col + 1];
                        const int* it = std::lower_bound(cbegin, cend, row);
                        if (it == cend || *it != row) {
                            struct_sym = false;
                            break;
                        }
                    }
                }
            }
            row_offsets = a.row_offsets;
            columns = a.columns;
            pins = a.pin_mask;
            pattern_valid = true;
            symmetric = struct_sym;
            if (!symmetric) return false;
            ldlt.analyzePattern(mat);
            if (ldlt.info() != Eigen::Success) {
                symmetric = false;
                return false;
            }
        }
        if (!symmetric) return false;

        // Update numeric values and verify numerical symmetry.
        double* vals = mat.valuePtr();
        const std::size_t nnz = src_idx.size();
        for (std::size_t k = 0; k < nnz; ++k) {
            const double v = a.values[src_idx[k]];
            const int peer = peer_idx[k];
            if (peer >= 0) {
                const double vp = a.values[peer];
                if (std::abs(v - vp) > 1e-12 * std::max({std::abs(v), std::abs(vp), 1.})) {
                    return false;
                }
            }
            vals[k] = v;
        }
        ldlt.factorize(mat);
        if (ldlt.info() != Eigen::Success) return false;
        const Eigen::Map<const Eigen::VectorXd> rhs(a.rhs.data(), n);
        const Eigen::VectorXd sol = ldlt.solve(rhs);
        if (ldlt.info() != Eigen::Success || !sol.allFinite()) return false;
        result.solve_seconds += seconds(started);
        std::vector<double> x(sol.data(), sol.data() + n);
        audit(a, x, result);
        if (result.relative_residual <= direct_residual_tolerance && result.pin_max_abs <= pin_tolerance) {
            result.success = true;
            result.exit = "solved";
            result.x = std::move(x);
            return true;
        }
        return false;
    }
};

void direct(const PressureSystem& a, PressureResult& result, DirectOrdering& order) {
    const auto started = Clock::now();
    const int n = static_cast<int>(a.rhs.size()), nnz = static_cast<int>(a.values.size());
    std::vector<int> perm_c(n), perm_r(n);
    std::vector<double> values = a.values, x = a.rhs;
    const bool reuse = order.row_offsets == a.row_offsets && order.columns == a.columns && order.pins == a.pin_mask;
    std::vector<int> computed(reuse ? 0 : n);
    const tpmshx_superlu_colamd colamd{reuse ? order.permutation.data() : nullptr,
                                       reuse ? nullptr : computed.data()};
    // Every potentially aborting library call is inside one pure C region;
    // errors return normally to this C++ frame, preserving vector lifetimes.
    tpmshx_superlu_result linear{};
    // spsolve receives CSR in the Python SIMPLE owner. Retain SuperLU's
    // SLU_NR/transpose route, whose rounding can affect the SOU branch history.
    const int status = tpmshx_superlu_solve_csr_colamd(n,nnz,a.row_offsets.data(),a.columns.data(),values.data(),
        x.data(),perm_c.data(),perm_r.data(),&colamd,&linear);
    result.solve_seconds += seconds(started);
    const int info = linear.info;
    result.superlu_info = info;
    if (status != TPMSHX_SUPERLU_OK) {
        result.exit = status == TPMSHX_SUPERLU_ALLOCATION
            ? "superlu_allocation_failure" : "superlu_abort";
        result.detail = linear.message;
        return;
    }
    if (info != 0) {
        result.exit = info < 0 ? "superlu_invalid_argument"
            : (info <= n ? "singular" : "superlu_allocation_failure");
        return;
    }
    audit(a,x,result);
    result.success = result.relative_residual <= direct_residual_tolerance && result.pin_max_abs <= pin_tolerance;
    result.exit = result.success ? "solved" : "direct_residual_failure";
    if (result.success) {
        if (!reuse) order = {a.row_offsets,a.columns,a.pin_mask,std::move(computed)};
        result.x = std::move(x);
    }
}

}  // namespace

struct PressureCandidate::Impl {
    DirectOrdering direct_order;
    SymmetricDirectCache sym_direct;
    std::unique_ptr<classical_detail::ClassicalAmg> hierarchy;
    pressure_gmg::StructuredPressureGmg gmg;
    std::optional<PressureSystem> gmg_construction;
    ThreadPool pool{1};
    std::vector<int> row_offsets, columns;
    std::vector<unsigned char> pins;
    std::vector<double> diagonal;
    std::vector<double> structured_diagonal;
    std::size_t structured_nx = 0, structured_ny = 0, structured_nz = 0;
    bool structured_gmg_active = false;
    // Cached pattern validation metadata for O(n) diagonal extraction on repeated solves.
    std::vector<int> validated_row_offsets, validated_columns;
    std::vector<unsigned char> validated_pins;
    std::vector<int> validated_diag_pos;
    std::vector<int> validated_free_rows;
    bool validated_matches_gmg = false;
    std::size_t rebuild_count = 0;
};

PressureCandidate::PressureCandidate() : impl_(std::make_unique<Impl>()) {}
PressureCandidate::~PressureCandidate() = default;

void PressureCandidate::copy_live_from(const PressureCandidate& other) {
    const auto& source = *other.impl_;
    auto copy = std::make_unique<Impl>();
    copy->direct_order = source.direct_order;
    copy->row_offsets = source.row_offsets;
    copy->columns = source.columns;
    copy->pins = source.pins;
    copy->diagonal = source.diagonal;
    copy->rebuild_count = source.rebuild_count;
    if (source.hierarchy)
        copy->hierarchy = std::make_unique<classical_detail::ClassicalAmg>(*source.hierarchy);
    copy->gmg_construction = source.gmg_construction;
    if (!copy->gmg_construction && source.structured_gmg_active && source.gmg.valid()) {
        copy->gmg_construction = source.gmg.export_fine_build_csr();
    }
    impl_ = std::move(copy);
}

PressureState PressureCandidate::snapshot() const {
    PressureState state;
    state.rebuild_count=impl_->rebuild_count;
    if (impl_->hierarchy) {
        state.construction=impl_->hierarchy->construction_system();
        state.construction->pin_mask=impl_->pins;
    } else if (impl_->gmg_construction) {
        state.construction=*impl_->gmg_construction;
    } else if (impl_->structured_gmg_active && impl_->gmg.valid()) {
        state.construction=impl_->gmg.export_fine_build_csr();
    }
    return state;
}

void PressureCandidate::restore(const PressureState& state) {
    auto restored=std::make_unique<Impl>();
    if (state.construction) {
        const auto& a=*state.construction;
        if (a.rhs.size()<minimum_amg_cells || !state.rebuild_count
            || state.rebuild_count==std::numeric_limits<std::size_t>::max())
            throw std::invalid_argument("invalid saved pressure hierarchy state");
        restored->diagonal=validate(a,PressureControl{});
        if (std::any_of(a.rhs.begin(),a.rhs.end(),[](double value){return value!=0.;}))
            throw std::invalid_argument("saved pressure construction RHS must be zero");
        restored->hierarchy=std::make_unique<classical_detail::ClassicalAmg>(a);
        restored->row_offsets=a.row_offsets;
        restored->columns=a.columns;
        restored->pins=a.pin_mask;
        restored->rebuild_count=state.rebuild_count;
    } else if (state.rebuild_count) {
        throw std::invalid_argument("saved pressure rebuild count has no hierarchy");
    }
    impl_=std::move(restored);
}

PressureResult PressureCandidate::solve_structured_3d(
        const StructuredPressure3D& s, const PressureControl& control) {
    PressureResult result;
    result.rebuild_count = impl_->rebuild_count;
    const std::size_t n = s.nx * s.ny * s.nz;
    if (control.dimension != 3 || n <= maximum_strict_amg_cells
        || s.diag.size() != n || s.rhs.size() != n || s.pin_mask.size() != n
        || !std::isfinite(control.relative_tolerance)
        || control.relative_tolerance < 1e-7 || control.relative_tolerance > 5e-2
        || !std::isfinite(control.diagonal_drift_threshold)
        || control.diagonal_drift_threshold < 0.) {
        return result;
    }
    ThreadPool& active_pool = control.external_pool ? *control.external_pool : impl_->pool;
    if (!control.external_pool) {
        impl_->pool.resize(std::max<std::size_t>(1, control.cpu_threads));
    }
    const bool use_pool = active_pool.thread_count() > 1 && n >= 16384;

    bool need_rebuild = !impl_->structured_gmg_active
        || !impl_->gmg.valid()
        || impl_->structured_nx != s.nx
        || impl_->structured_ny != s.ny
        || impl_->structured_nz != s.nz
        || control.force_rebuild;
    if (!need_rebuild && control.diagonal_drift_threshold > 0.
        && impl_->structured_diagonal.size() == n) {
        struct Drift { double diff_sq = 0., prev_sq = 0.; };
        auto scan = [&](std::size_t lo, std::size_t hi) {
            Drift loc;
            const double* cur = s.diag.data();
            const double* prev = impl_->structured_diagonal.data();
            const unsigned char* pin = s.pin_mask.data();
            for (std::size_t i = lo; i < hi; ++i) {
                if (pin[i]) continue;
                const double d = cur[i] - prev[i];
                loc.diff_sq += d * d;
                loc.prev_sq += prev[i] * prev[i];
            }
            return loc;
        };
        const Drift total = use_pool
            ? active_pool.parallel_reduce(0, n, 8192, Drift{}, scan,
                [](Drift u, Drift v) { return Drift{u.diff_sq + v.diff_sq, u.prev_sq + v.prev_sq}; })
            : scan(0, n);
        if (total.prev_sq > 0.) result.diagonal_drift = std::sqrt(total.diff_sq / total.prev_sq);
        if (result.diagonal_drift > control.diagonal_drift_threshold) {
            result.rebuild_reason = "active_diagonal_drift";
            need_rebuild = true;
        }
    } else if (need_rebuild) {
        result.rebuild_reason = !impl_->gmg.valid() ? "cold"
            : (control.force_rebuild ? "caller_cadence" : "pattern_or_pins_changed");
    }

    if (need_rebuild) {
        const auto b0 = Clock::now();
        if (!impl_->gmg.build_structured(s, active_pool)) {
            impl_->structured_gmg_active = false;
            return result;
        }
        impl_->hierarchy.reset();
        impl_->gmg_construction.reset();
        impl_->validated_matches_gmg = false;
        impl_->structured_nx = s.nx;
        impl_->structured_ny = s.ny;
        impl_->structured_nz = s.nz;
        impl_->structured_diagonal = s.diag;
        impl_->structured_gmg_active = true;
        result.rebuild_count = ++impl_->rebuild_count;
        result.build_seconds = seconds(b0);
    }

    const auto s0 = Clock::now();
    auto pcg = impl_->gmg.solve_pcg_structured(s, control.relative_tolerance, 150, active_pool);
    result.iterations = pcg.iterations;
    result.hierarchy_bytes = impl_->gmg.bytes();
    result.solve_seconds = seconds(s0);
    if (pcg.converged && !pcg.x.empty()) {
        result.absolute_residual = pcg.absolute_residual;
        result.relative_residual = pcg.relative_residual;
        result.pin_max_abs = pcg.pin_max_abs;
        result.iterative_relative_residual = result.relative_residual;
        if (std::isfinite(result.relative_residual)
            && result.relative_residual <= control.relative_tolerance
            && result.pin_max_abs <= pin_tolerance) {
            result.method = "structured_gmg_pcg";
            result.success = true;
            result.exit = result.amg_exit = "solved";
            result.x = std::move(pcg.x);
            return result;
        }
    }
    impl_->gmg.clear();
    impl_->structured_gmg_active = false;
    return result;
}

PressureResult PressureCandidate::solve(const PressureSystem& a, const PressureControl& control) {
    const auto n = a.rhs.size();
    ThreadPool& active_pool = control.external_pool ? *control.external_pool : impl_->pool;
    if (!control.external_pool && control.dimension == 3 && n >= minimum_amg_cells && control.cpu_threads > 1) {
        impl_->pool.resize(control.cpu_threads);
    }
    const bool use_pool = active_pool.thread_count() > 1 && n >= 16384;
    auto eq_int_vec = [&](const std::vector<int>& u, const std::vector<int>& v) -> bool {
        if (u.size() != v.size()) return false;
        if (!use_pool || u.size() < 32768) return u == v;
        return active_pool.parallel_reduce(
            0, u.size(), 16384, 1,
            [&](std::size_t lo, std::size_t hi) -> int {
                return std::equal(u.data() + lo, u.data() + hi, v.data() + lo) ? 1 : 0;
            },
            [](int x, int y) { return x && y ? 1 : 0; }) != 0;
    };
    auto eq_u8_vec = [&](const std::vector<unsigned char>& u, const std::vector<unsigned char>& v) -> bool {
        if (u.size() != v.size()) return false;
        if (!use_pool || u.size() < 32768) return u == v;
        return active_pool.parallel_reduce(
            0, u.size(), 16384, 1,
            [&](std::size_t lo, std::size_t hi) -> int {
                return std::equal(u.data() + lo, u.data() + hi, v.data() + lo) ? 1 : 0;
            },
            [](int x, int y) { return x && y ? 1 : 0; }) != 0;
    };
    std::vector<double> current_diagonal;
    const bool same_validated = !impl_->validated_diag_pos.empty()
        && impl_->validated_diag_pos.size() == n
        && a.values.size() == a.columns.size()
        && eq_int_vec(impl_->validated_row_offsets, a.row_offsets)
        && eq_int_vec(impl_->validated_columns, a.columns)
        && eq_u8_vec(impl_->validated_pins, a.pin_mask);
    if (same_validated) {
        if ((control.dimension != 2 && control.dimension != 3)
            || !std::isfinite(control.relative_tolerance)
            || control.relative_tolerance < 1e-7 || control.relative_tolerance > 1e-3
            || !std::isfinite(control.diagonal_drift_threshold)
            || control.diagonal_drift_threshold < 0.)
            throw std::invalid_argument("invalid pressure controls");
        if (use_pool) {
            const int vals_ok = active_pool.parallel_reduce(
                0, a.values.size(), 16384, 1,
                [&](std::size_t lo, std::size_t hi) -> int {
                    for (std::size_t k = lo; k < hi; ++k)
                        if (!std::isfinite(a.values[k])) return 0;
                    return 1;
                },
                [](int x, int y) { return x && y ? 1 : 0; });
            if (!vals_ok) throw std::invalid_argument("pressure CSR must be finite, sorted and duplicate-free");
            const int row_err = active_pool.parallel_reduce(
                0, n, 4096, 0,
                [&](std::size_t lo, std::size_t hi) -> int {
                    for (std::size_t row = lo; row < hi; ++row) {
                        const double d = a.values[impl_->validated_diag_pos[row]];
                        if (!std::isfinite(a.rhs[row])) return 1;
                        if (!(d > 0.)) return 2;
                        if (a.pin_mask[row]) {
                            bool unit = (d == 1. && a.rhs[row] == 0.);
                            for (int k = a.row_offsets[row]; unit && k < a.row_offsets[row + 1]; ++k)
                                if (k != impl_->validated_diag_pos[row] && a.values[k] != 0.) unit = false;
                            if (!unit) return 3;
                        }
                    }
                    return 0;
                },
                [](int x, int y) { return x ? x : y; });
            if (row_err == 1) throw std::invalid_argument("invalid pressure CSR row, rhs or pin mask");
            if (row_err == 2) throw std::invalid_argument("pressure diagonal must be positive");
            if (row_err == 3) throw std::invalid_argument("pressure pin must be an original unit row with zero rhs");
            current_diagonal.resize(impl_->validated_free_rows.size());
            active_pool.parallel_for(0, impl_->validated_free_rows.size(), 8192, [&](std::size_t lo, std::size_t hi) {
                for (std::size_t i = lo; i < hi; ++i) {
                    const int row = impl_->validated_free_rows[i];
                    current_diagonal[i] = a.values[impl_->validated_diag_pos[static_cast<std::size_t>(row)]];
                }
            });
        } else {
            for (const double v : a.values)
                if (!std::isfinite(v)) throw std::invalid_argument("pressure CSR must be finite, sorted and duplicate-free");
            current_diagonal.reserve(n);
            for (std::size_t row = 0; row < n; ++row) {
                const double d = a.values[impl_->validated_diag_pos[row]];
                if (!std::isfinite(a.rhs[row]))
                    throw std::invalid_argument("invalid pressure CSR row, rhs or pin mask");
                if (!(d > 0.)) throw std::invalid_argument("pressure diagonal must be positive");
                if (a.pin_mask[row]) {
                    bool unit = (d == 1. && a.rhs[row] == 0.);
                    for (int k = a.row_offsets[row]; unit && k < a.row_offsets[row + 1]; ++k)
                        if (k != impl_->validated_diag_pos[row] && a.values[k] != 0.) unit = false;
                    if (!unit)
                        throw std::invalid_argument("pressure pin must be an original unit row with zero rhs");
                } else {
                    current_diagonal.push_back(d);
                }
            }
        }
    } else {
        current_diagonal = validate(a, control);
        impl_->validated_row_offsets = a.row_offsets;
        impl_->validated_columns = a.columns;
        impl_->validated_pins = a.pin_mask;
        impl_->validated_diag_pos.resize(n);
        impl_->validated_free_rows.clear();
        impl_->validated_free_rows.reserve(n);
        for (std::size_t row = 0; row < n; ++row) {
            const int begin = a.row_offsets[row], end = a.row_offsets[row + 1];
            const int* it = std::lower_bound(a.columns.data() + begin, a.columns.data() + end, static_cast<int>(row));
            impl_->validated_diag_pos[row] = static_cast<int>(it - a.columns.data());
            if (!a.pin_mask[row]) impl_->validated_free_rows.push_back(static_cast<int>(row));
        }
        impl_->validated_matches_gmg = false;
    }
    PressureResult result;
    result.rebuild_count = impl_->rebuild_count;
    if (control.dimension == 2 || n < minimum_amg_cells) {
        if (impl_->sym_direct.try_solve(a, result)) {
            result.method = "simplicial_ldlt";
            return result;
        }
        result.method = "superlu_colamd";
        direct(a,result,impl_->direct_order);
        return result;
    }
    result.method = "pyamg_classical_bicgstab";
    const bool strict = n <= maximum_strict_amg_cells;
    const double tolerance = strict ? direct_residual_tolerance : control.relative_tolerance;
    const auto started = Clock::now();
    // Fast path for structured 3D grids (> 2,000 cells): parallel anisotropic
    // Galerkin geometric multigrid + PCG. Falls back seamlessly to ClassicalAmg
    // and SuperLU if matrix structure is non-7-point or PCG fails to converge.
    if (!strict && control.nx > 0 && control.ny > 0 && control.nz > 0
        && control.nx * control.ny * control.nz == n) {
        if (!control.external_pool) {
            impl_->pool.resize(std::max<std::size_t>(1, control.cpu_threads));
        }
        const bool same_gmg_pattern = same_validated && impl_->validated_matches_gmg;
        bool need_rebuild = !impl_->gmg.valid()
            || (!same_gmg_pattern
                && (!eq_int_vec(impl_->row_offsets, a.row_offsets)
                    || !eq_int_vec(impl_->columns, a.columns)
                    || !eq_u8_vec(impl_->pins, a.pin_mask)))
            || control.force_rebuild;
        if (!need_rebuild && control.diagonal_drift_threshold > 0. && impl_->diagonal.size() == current_diagonal.size()) {
            struct Drift { double diff_sq = 0., prev_sq = 0.; };
            auto scan = [&](std::size_t lo, std::size_t hi) {
                Drift loc;
                for (std::size_t i = lo; i < hi; ++i) {
                    const double d = current_diagonal[i] - impl_->diagonal[i];
                    loc.diff_sq += d * d;
                    loc.prev_sq += impl_->diagonal[i] * impl_->diagonal[i];
                }
                return loc;
            };
            const Drift total = use_pool
                ? active_pool.parallel_reduce(0, current_diagonal.size(), 8192, Drift{}, scan,
                    [](Drift u, Drift v) { return Drift{u.diff_sq + v.diff_sq, u.prev_sq + v.prev_sq}; })
                : scan(0, current_diagonal.size());
            if (total.prev_sq > 0.) result.diagonal_drift = std::sqrt(total.diff_sq / total.prev_sq);
            if (result.diagonal_drift > control.diagonal_drift_threshold) {
                result.rebuild_reason = "active_diagonal_drift";
                need_rebuild = true;
            }
        } else if (need_rebuild) {
            result.rebuild_reason = !impl_->gmg.valid() ? "cold"
                : (control.force_rebuild ? "caller_cadence" : "pattern_or_pins_changed");
        }
        bool gmg_ok = true;
        if (need_rebuild) {
            const auto b0 = Clock::now();
            gmg_ok = impl_->gmg.build(a, control.nx, control.ny, control.nz, active_pool);
            if (gmg_ok) {
                impl_->hierarchy.reset();
                impl_->gmg_construction = PressureSystem{a.row_offsets, a.columns, a.values,
                    std::vector<double>(n, 0.), a.pin_mask};
                impl_->row_offsets = a.row_offsets;
                impl_->columns = a.columns;
                impl_->pins = a.pin_mask;
                impl_->diagonal = current_diagonal;
                impl_->validated_matches_gmg = true;
                impl_->structured_gmg_active = false;
                result.rebuild_count = ++impl_->rebuild_count;
                result.build_seconds = seconds(b0);
            }
        } else {
            gmg_ok = impl_->gmg.update_fine_operator(a, active_pool);
        }
        if (gmg_ok) {
            const auto s0 = Clock::now();
            auto pcg = impl_->gmg.solve_pcg(a, tolerance, 150, active_pool, !need_rebuild);
            result.iterations = pcg.iterations;
            result.hierarchy_bytes = impl_->gmg.bytes();
            result.solve_seconds = seconds(s0);
            if (pcg.converged && !pcg.x.empty()) {
                result.absolute_residual = pcg.absolute_residual;
                result.relative_residual = pcg.relative_residual;
                result.pin_max_abs = pcg.pin_max_abs;
                result.iterative_relative_residual = result.relative_residual;
                if (std::isfinite(result.relative_residual)
                    && result.relative_residual <= tolerance
                    && result.pin_max_abs <= pin_tolerance) {
                    result.method = "structured_gmg_pcg";
                    result.success = true;
                    result.exit = result.amg_exit = "solved";
                    result.x = std::move(pcg.x);
                    return result;
                }
            }
            impl_->gmg.clear();
            impl_->validated_matches_gmg = false;
            result.rebuild_reason.clear();
        }
    }
    try {
        solve_amg(a,control,current_diagonal,tolerance,result);
    } catch (const std::domain_error& error) {
        if (!strict) throw;
        result.amg_exit = "nonfinite_arithmetic";
        result.detail = error.what();
        result.solve_seconds = seconds(started) - result.build_seconds;
    }
    if (!result.success) {
        result.method = "superlu_after_amg";
        direct(a,result,impl_->direct_order);
    }
    return result;
}

void PressureCandidate::solve_amg(const PressureSystem& a, const PressureControl& control,
                                 const std::vector<double>& current_diagonal, double tolerance,
                                 PressureResult& result) {
    const auto n = a.rhs.size();
    if (!impl_->hierarchy) result.rebuild_reason = "cold";
    else if (impl_->row_offsets != a.row_offsets || impl_->columns != a.columns || impl_->pins != a.pin_mask)
        result.rebuild_reason = "pattern_or_pins_changed";
    else if (control.force_rebuild) result.rebuild_reason = "caller_cadence";
    else if (control.diagonal_drift_threshold > 0.) {
        std::vector<double> difference(current_diagonal.size());
        for (std::size_t i = 0; i < difference.size(); ++i) difference[i] = current_diagonal[i]-impl_->diagonal[i];
        const double previous = norm(impl_->diagonal);
        if (previous > 0.) result.diagonal_drift = norm(difference)/previous;
        if (result.diagonal_drift > control.diagonal_drift_threshold) result.rebuild_reason = "active_diagonal_drift";
    }
    if (!result.rebuild_reason.empty()) {
        const auto started = Clock::now();
        auto hierarchy = std::make_unique<classical_detail::ClassicalAmg>(a);
        impl_->hierarchy = std::move(hierarchy);
        impl_->row_offsets = a.row_offsets;
        impl_->columns = a.columns;
        impl_->pins = a.pin_mask;
        impl_->diagonal = current_diagonal;
        result.rebuild_count = ++impl_->rebuild_count;
        result.build_seconds = seconds(started);
    }
    result.hierarchy_bytes = impl_->hierarchy->bytes();
    const double rhs_norm=norm(a.rhs);
    if (rhs_norm == 0.) {
        result.x.assign(n,0.);
        audit(a,result.x,result);
        result.success = true;
        result.exit = result.amg_exit = "zero_rhs";
        return;
    }
    const auto started = Clock::now();
    result.rhs_scale=1.;
    auto attempt=impl_->hierarchy->solve(a,a.rhs,tolerance,iteration_limit);
    result.iterations=attempt.iterations;
    if(attempt.info<0) {
        // Original owner retries only an actual SciPy eps^2 breakdown, using
        // the same hierarchy and relative tolerance on an L2-normalized RHS.
        result.rhs_scale=rhs_norm;
        std::vector<double> scaled_rhs(n);
        for(std::size_t i=0;i<n;++i)scaled_rhs[i]=a.rhs[i]/rhs_norm;
        attempt=impl_->hierarchy->solve(a,scaled_rhs,tolerance,iteration_limit);
        result.iterations+=attempt.iterations;
        for(double& value:attempt.x)value*=rhs_norm;
    }
    audit(a,attempt.x,result);
    result.iterative_relative_residual=result.relative_residual;
    result.success=attempt.info==0 && result.relative_residual<=tolerance && result.pin_max_abs<=pin_tolerance;
    result.amg_exit=result.success?"solved":attempt.info<0?"breakdown":attempt.info>0?"max_iterations":"original_residual_failure";
    if(attempt.info<0)result.detail="SciPy-compatible BiCGStab breakdown info="+std::to_string(attempt.info);
    result.hierarchy_bytes=impl_->hierarchy->bytes();
    result.solve_seconds = seconds(started);
    if (result.success) {
        result.exit = "solved";
        result.x = std::move(attempt.x);
    }
}
}  // namespace tpmshx
