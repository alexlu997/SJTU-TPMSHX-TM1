#pragma once

#include "thermal/temperature_faces.hpp"

#include <Eigen/IterativeLinearSolvers>
#include <unsupported/Eigen/IterativeSolvers>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace tpmshx::detail {

// Natural-order ILUT wrapper skipping costly AMD reordering on structured 2D Quick grids.
class QuickNaturalIlut : public Eigen::IncompleteLUT<double, int> {
public:
    void set_natural_ordering(int size) {
        m_P.setIdentity(size);
        m_Pinv.setIdentity(size);
        m_analysisIsOk = true;
        m_factorizationIsOk = false;
        m_isInitialized = true;
    }
};

using QuickTemperatureMatrix = Eigen::SparseMatrix<double, Eigen::RowMajor, int>;
using QuickTemperatureGMRES = Eigen::GMRES<QuickTemperatureMatrix, QuickNaturalIlut>;

inline double quick_fast_norm(const Eigen::VectorXd& v) {
    const double nrm = v.norm();
    if (std::isfinite(nrm) && nrm > 0.) return nrm;
    return v.stableNorm();
}

// Eigen stops on the preconditioned residual. Recompute the defect in the original
// equations after each solve, and share one Krylov budget across all corrections.
inline bool quick_temperature_correction_try(const QuickTemperatureMatrix& jacobian,
        QuickTemperatureGMRES& solver, const Eigen::VectorXd& rhs,
        Eigen::VectorXd& out_result, std::size_t& steps) {
    constexpr Eigen::Index max_steps = 120;
    constexpr double true_residual_limit = 1e-8;
    const double magnitude = quick_fast_norm(rhs);
    if (!std::isfinite(magnitude)) throw std::domain_error("nonfinite coupled thermal balance");
    steps = 0;
    if (magnitude == 0.) {
        out_result = Eigen::VectorXd::Zero(rhs.size());
        return true;
    }

    const Eigen::VectorXd unit_rhs = rhs / magnitude;
    Eigen::VectorXd residual = unit_rhs;
    Eigen::VectorXd result = Eigen::VectorXd::Zero(rhs.size());
    Eigen::Index iterations = 0;
    double defect = 1.;
    while (iterations < max_steps) {
        solver.setMaxIterations(max_steps - iterations);
        const Eigen::VectorXd correction = solver.solve(residual / defect);
        if (solver.info() != Eigen::Success || !correction.allFinite()) {
            steps = static_cast<std::size_t>(iterations);
            return false;
        }
        iterations += solver.iterations();
        result += defect * correction;
        residual.noalias() = unit_rhs - jacobian * result;
        const double next_defect = quick_fast_norm(residual);
        if (!std::isfinite(next_defect) || next_defect >= defect) break;
        if (next_defect <= true_residual_limit) {
            result *= magnitude;
            if (!result.allFinite()) throw std::domain_error("nonfinite coupled thermal correction");
            steps = static_cast<std::size_t>(iterations);
            out_result = std::move(result);
            return true;
        }
        if (solver.iterations() == 0) break;
        defect = next_defect;
    }
    steps = static_cast<std::size_t>(iterations);
    return false;
}

// Material properties and face capacities are fixed for one Quick property pass.
// Only the active hot-side minmod slopes can change the Jacobian in that pass.
class QuickCoupledTemperature {
    struct Face {
        std::size_t cell, axis;
        double capacity;
        TemperatureFaceCorrection selected{};
    };

    QuickTemperatureMatrix first_order_, active_;
    std::vector<Face> faces_;
    QuickTemperatureGMRES solver_;
    std::size_t last_linear_iterations_ = 0;
    std::size_t factorizations_ = 0;
    bool factor_stale_ = true;

    double& coefficient(int row, int column) {
        const int* indices = active_.innerIndexPtr();
        const int* end = indices + active_.outerIndexPtr()[row + 1];
        const int* entry = std::lower_bound(indices + active_.outerIndexPtr()[row], end, column);
        if (entry == end || *entry != column) throw std::logic_error("missing coupled face derivative entry");
        return active_.valuePtr()[entry - indices];
    }

    void factorize_active() {
        solver_.preconditioner().set_natural_ordering(static_cast<int>(active_.rows()));
        solver_.factorize(active_);
        if (solver_.info() != Eigen::Success)
            throw std::domain_error("coupled active temperature ILUT factorization failed");
        ++factorizations_;
        factor_stale_ = false;
    }

    bool update_jacobian(const EnergyMesh& mesh, ArrayView<const double> hot) {
        bool changed = factorizations_ == 0;
        for (auto& face : faces_) {
            const auto next = temperature_face_correction<true>(mesh, face.axis, face.cell, face.capacity, hot);
            if (!std::isfinite(next.derivative)) throw std::domain_error("nonfinite coupled face derivative");
            const auto& previous = face.selected;
            if (next.derivative != previous.derivative || next.low != previous.low || next.high != previous.high)
                changed = true;
            face.selected = next;
        }
        if (!changed) return false;
        std::copy_n(first_order_.valuePtr(), first_order_.nonZeros(), active_.valuePtr());
        for (const auto& face : faces_) {
            const auto& slope = face.selected;
            if (slope.derivative == 0.) continue;
            const int left = index(face.cell, 0);
            const int right = index(mesh.neighbor(face.cell, face.axis, 1), 0);
            const int low = index(slope.low, 0);
            const int high = index(slope.high, 0);
            // The face power leaves the left cell and enters the right cell.
            coefficient(left, high) += slope.derivative;
            coefficient(left, low) -= slope.derivative;
            coefficient(right, high) -= slope.derivative;
            coefficient(right, low) += slope.derivative;
        }
        factor_stale_ = true;
        return true;
    }

public:
    static int index(std::size_t cell, int phase) { return static_cast<int>(3 * cell) + phase; }
    std::size_t factorizations() const { return factorizations_; }
    std::size_t last_linear_iterations() const { return last_linear_iterations_; }

    // The GMRES solver holds a reference to this object's active matrix.
    QuickCoupledTemperature(const QuickCoupledTemperature&) = delete;
    QuickCoupledTemperature& operator=(const QuickCoupledTemperature&) = delete;
    QuickCoupledTemperature(QuickCoupledTemperature&&) = delete;
    QuickCoupledTemperature& operator=(QuickCoupledTemperature&&) = delete;

    QuickCoupledTemperature(const EnergyMesh& mesh, const EnergyPhase& a, const EnergyPhase& b,
                            ArrayView<const double> ks) {
        const auto cells = mesh.cells();
        if (cells > static_cast<std::size_t>(std::numeric_limits<int>::max() / 3))
            throw std::length_error("coupled Quick temperature grid is too large");
        const int count = static_cast<int>(3 * cells);
        const std::vector<double> zeros(cells, 0.);
        const ArrayView<const double> zero{zeros.data(), zeros.size()};
        std::vector<Eigen::Triplet<double, int>> terms;
        terms.reserve(24 * cells);
        for (std::size_t cell = 0; cell < cells; ++cell) {
            const auto coord = mesh.coord(cell);
            const auto volume = mesh.volume(coord);
            const EnergyRow rows[]{fluid_energy_row(mesh, a, zero, zero, cell),
                                   fluid_energy_row(mesh, b, zero, zero, cell),
                                   solid_energy_row(mesh, ks, a.hv, b.hv, zero, zero, zero, {}, cell)};
            for (int phase = 0; phase < 3; ++phase) {
                const auto& row = rows[phase];
                const int id = index(cell, phase);
                terms.emplace_back(id, id, row.diagonal);
                for (std::size_t axis = 0; axis < 3; ++axis) {
                    for (int sign : {-1, 1}) {
                        if (!mesh.inside(coord, axis, sign)) continue;
                        const double neighbor = row.neighbor[2 * axis + (sign > 0)];
                        if (neighbor != 0.)
                            terms.emplace_back(id, index(mesh.neighbor(cell, axis, sign), phase), -neighbor);
                    }
                }
            }
            const double ha = a.hv[cell] * volume;
            const double hb = b.hv[cell] * volume;
            terms.emplace_back(index(cell, 0), index(cell, 2), -ha);
            terms.emplace_back(index(cell, 1), index(cell, 2), -hb);
            terms.emplace_back(index(cell, 2), index(cell, 0), -ha);
            terms.emplace_back(index(cell, 2), index(cell, 1), -hb);
            // Reserve both possible slope stencils before symbolic analysis.
            for (std::size_t axis = 0; axis < 3; ++axis) {
                if (mesh.count[axis] < 3 || !mesh.inside(coord, axis, 1)) continue;
                const double capacity = a.faces.capacity[axis][mesh.face(axis, cell, 1)];
                if (capacity == 0.) continue;
                faces_.push_back({cell, axis, capacity});
                const auto position = coord[axis], stride = mesh.stride[axis];
                const auto line = cell - position * stride;
                const auto first = position == 0 ? 0U : position - 1;
                const auto last = std::min(mesh.count[axis] - 1, position + 2);
                for (auto j = first; j <= last; ++j) {
                    const int column = index(line + j * stride, 0);
                    terms.emplace_back(index(cell, 0), column, 0.);
                    terms.emplace_back(index(cell + stride, 0), column, 0.);
                }
            }
        }
        first_order_.resize(count, count);
        first_order_.setFromTriplets(terms.begin(), terms.end());
        first_order_.makeCompressed();
        active_ = first_order_;
        solver_.preconditioner().setDroptol(1e-3);
        solver_.preconditioner().setFillfactor(2);
        solver_.preconditioner().set_natural_ordering(count);
        solver_.set_restart(std::min(20, count));
        solver_.setTolerance(1e-9);
    }

    Eigen::VectorXd increment(const EnergyMesh& mesh, ArrayView<const double> hot, const PhysicalHeatLedger& balance) {
        update_jacobian(mesh, hot);
        if (factorizations_ == 0 || (factor_stale_ && last_linear_iterations_ > 25)) {
            factorize_active();
        }
        const auto cells = balance.residual[0].size();
        Eigen::VectorXd rhs(static_cast<int>(3 * cells));
        for (std::size_t cell = 0; cell < cells; ++cell)
            for (int phase = 0; phase < 3; ++phase) rhs[index(cell, phase)] = balance.residual[phase][cell];
        Eigen::VectorXd result;
        if (quick_temperature_correction_try(active_, solver_, rhs, result, last_linear_iterations_)) {
            return result;
        }
        if (factor_stale_) {
            factorize_active();
            if (quick_temperature_correction_try(active_, solver_, rhs, result, last_linear_iterations_)) {
                return result;
            }
        }
        throw std::domain_error("coupled Quick temperature linear residual exceeded its limit");
    }
};

}  // namespace tpmshx::detail
