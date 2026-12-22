#pragma once

#include "tpmshx/geometry.hpp"
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace tpmshx::geometry {

enum class LatticePhase : std::uint32_t {
    fluid_a = 0,
    fluid_b = 1,
    solid = 2,
};

struct LatticeSurfaceLimits {
    std::size_t max_sample_points = 4'000'000;
    std::size_t max_vertices = 2'500'000;
    std::size_t max_triangles = 4'000'000;
    // Raw Marching Cubes extraction caps (0 derives a safe 2x pre-weld budget).
    std::size_t max_raw_vertices = 0;
    std::size_t max_raw_triangles = 0;
};

struct LatticeSurface {
    // Tightly packed C-order float32 positions in meters (length = 3 * vertex_count).
    std::vector<float> positions;
    // Tightly packed C-order unit outward float32 normals (length = 3 * vertex_count).
    std::vector<float> normals;
    // Tightly packed 0-based outward CCW uint32 triangle indices (length = 3 * triangle_count).
    std::vector<std::uint32_t> indices;
    std::size_t vertex_count = 0;
    std::size_t triangle_count = 0;
};

// Extract a closed, crease-preserving TPMS phase surface in meters using the
// native signed_wall_grid and Lewiner marching_cubes kernels.
LatticeSurface extract_lattice_surface(
    Topology topology,
    double cell_mm,
    const std::array<double, 3>& box_mm,
    const Shape& sample_shape,
    ArrayView<const double> walls_mm,
    ArrayView<const double> delta,
    LatticePhase phase,
    LatticeSurfaceLimits limits = {},
    const std::atomic<bool>* cancel = nullptr);

}  // namespace tpmshx::geometry
