#include "tpmshx/lattice_surface.hpp"
#include "marching_cubes.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace tpmshx::geometry {
namespace {

using Vec3d = std::array<double, 3>;

void check_cancel(const std::atomic<bool>* cancel) {
    if (cancel && cancel->load(std::memory_order_relaxed)) {
        throw std::runtime_error("lattice surface extraction cancelled");
    }
}

std::size_t checked_sample_count(const Shape& shape, std::size_t max_points) {
    std::size_t count = 1;
    for (const auto n : shape) {
        if (n < 2) {
            throw std::invalid_argument("each box axis needs at least two samples");
        }
        if (count > std::numeric_limits<std::size_t>::max() / n) {
            throw std::length_error("lattice sample count exceeds limit");
        }
        count *= n;
    }
    if (count > max_points) {
        throw std::length_error("lattice sample count exceeds limit");
    }
    return count;
}

bool crosses_zero(const std::vector<float>& field) {
    if (field.empty()) return false;
    float lo = field[0];
    float hi = field[0];
    for (const float v : field) {
        if (std::isnan(v)) return false;
        lo = std::min(lo, v);
        hi = std::max(hi, v);
    }
    return lo <= 0.0f && hi > 0.0f;
}

Vec3d cross_product(const Vec3d& a, const Vec3d& b) {
    return {
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    };
}

double dot_product(const Vec3d& a, const Vec3d& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

Vec3d fallback_wall_normal(const std::vector<float>& field, const Shape& shape,
                           const std::array<double, 3>& spacing,
                           const std::array<float, 3>& index_pos, bool flip) {
    const auto sample = [&](std::size_t i, std::size_t j, std::size_t k) -> double {
        return static_cast<double>(field[(i * shape[1] + j) * shape[2] + k]);
    };
    std::array<std::size_t, 3> idx{};
    for (std::size_t d = 0; d < 3; ++d) {
        const long long raw = static_cast<long long>(std::llround(static_cast<double>(index_pos[d])));
        const long long clamped = std::clamp<long long>(raw, 0, static_cast<long long>(shape[d] - 1));
        idx[d] = static_cast<std::size_t>(clamped);
    }
    Vec3d grad{};
    for (std::size_t d = 0; d < 3; ++d) {
        auto lo = idx;
        auto hi = idx;
        if (lo[d] > 0) --lo[d];
        if (hi[d] + 1 < shape[d]) ++hi[d];
        const double denom = static_cast<double>(hi[d] - lo[d]) * spacing[d];
        grad[d] = denom > 0.0 ? (sample(hi[0], hi[1], hi[2]) - sample(lo[0], lo[1], lo[2])) / denom : 0.0;
    }
    // marching_cubes::mesh normal points along +grad(field); flip reverses to -grad(field).
    const double sign = flip ? -1.0 : 1.0;
    Vec3d n{sign * grad[0], sign * grad[1], sign * grad[2]};
    const double len = std::sqrt(dot_product(n, n));
    if (len > 1e-30 && std::isfinite(len)) {
        return {n[0] / len, n[1] / len, n[2] / len};
    }
    return {0.0, 0.0, 1.0};
}

float perturb_near_zero(double value, float eps) {
    // Keep exact sign (> 0 vs <= 0) while bounding edge denominators away from
    // zero by an ULP-safe margin so walls and caps never snap onto grid nodes.
    const float v = static_cast<float>(value);
    if (v > 0.0f) return v < eps ? eps : v;
    return v > -eps ? -eps : v;
}

float compute_ulp_eps(const Shape& shape, double max_abs_field, double min_wall_gap) {
    const float max_idx = static_cast<float>(std::max({shape[0], shape[1], shape[2]}));
    const double ulp_idx = static_cast<double>(
        std::nextafter(max_idx, std::numeric_limits<float>::infinity()) - max_idx);
    const double scale = std::max(1.0, max_abs_field);
    double eps = std::max(1e-5, 32.0 * ulp_idx * scale);
    if (min_wall_gap > 0.0 && std::isfinite(min_wall_gap)) {
        eps = std::min(eps, 0.25 * min_wall_gap);
    }
    return static_cast<float>(eps);
}

std::uint32_t float_bits(float v) {
    if (v == 0.0f) v = 0.0f;  // Canonicalize -0.0f to +0.0f.
    std::uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

using PosKey = std::tuple<std::uint32_t, std::uint32_t, std::uint32_t>;

void append_wall_piece(
    const marching_cubes::Mesh& raw,
    const std::vector<float>& field,
    const Shape& shape,
    const std::array<double, 3>& box_m,
    const std::array<double, 3>& spacing,
    bool flip,
    const LatticeSurfaceLimits& limits,
    LatticeSurface& out) {
    const std::size_t raw_v = raw.vertices.size();
    if (raw_v == 0 || raw.faces.empty()) return;

    const double min_step = std::min({spacing[0], spacing[1], spacing[2]});
    const double area_eps2 = std::pow(1e-12 * min_step * min_step, 2.0);

    // Round to final float32 wire coordinates first and weld exact coincident
    // positions within this wall so vertex normals and areas match wire output.
    std::map<PosKey, std::uint32_t> pos_map;
    std::vector<std::uint32_t> raw_to_welded(raw_v);
    std::vector<std::array<float, 3>> welded_pos;
    std::vector<std::array<float, 3>> welded_idx_pos;
    welded_pos.reserve(raw_v);
    welded_idx_pos.reserve(raw_v);

    for (std::size_t i = 0; i < raw_v; ++i) {
        std::array<float, 3> p{};
        for (std::size_t d = 0; d < 3; ++d) {
            float fcoord;
            if (raw.vertices[i][d] <= 0.0f) {
                fcoord = 0.0f;
            } else if (raw.vertices[i][d] >= static_cast<float>(shape[d] - 1)) {
                fcoord = static_cast<float>(box_m[d]);
            } else {
                const double coord = static_cast<double>(raw.vertices[i][d]) * spacing[d];
                fcoord = static_cast<float>(std::clamp(coord, 0.0, box_m[d]));
            }
            if (!std::isfinite(fcoord)) {
                throw std::invalid_argument("lattice vertex coordinates overflow float32");
            }
            if (fcoord == 0.0f) fcoord = 0.0f;
            p[d] = fcoord;
        }
        const PosKey key{float_bits(p[0]), float_bits(p[1]), float_bits(p[2])};
        auto [it, inserted] = pos_map.emplace(key, static_cast<std::uint32_t>(welded_pos.size()));
        if (inserted) {
            welded_pos.push_back(p);
            welded_idx_pos.push_back(raw.vertices[i]);
        }
        raw_to_welded[i] = it->second;
    }

    const std::size_t wv = welded_pos.size();
    std::vector<Vec3d> accum(wv, {0.0, 0.0, 0.0});
    std::vector<std::uint8_t> used(wv, 0);
    std::vector<std::array<std::uint32_t, 3>> kept_faces;
    kept_faces.reserve(raw.faces.size());

    for (const auto& f : raw.faces) {
        const std::uint32_t i0 = raw_to_welded[static_cast<std::size_t>(f[0])];
        const std::uint32_t i1 = raw_to_welded[static_cast<std::size_t>(flip ? f[2] : f[1])];
        const std::uint32_t i2 = raw_to_welded[static_cast<std::size_t>(flip ? f[1] : f[2])];
        if (i0 == i1 || i1 == i2 || i2 == i0) continue;
        const Vec3d p0{welded_pos[i0][0], welded_pos[i0][1], welded_pos[i0][2]};
        const Vec3d p1{welded_pos[i1][0], welded_pos[i1][1], welded_pos[i1][2]};
        const Vec3d p2{welded_pos[i2][0], welded_pos[i2][1], welded_pos[i2][2]};
        const Vec3d e1{p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
        const Vec3d e2{p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
        const Vec3d c = cross_product(e1, e2);
        const double norm2 = dot_product(c, c);
        if (!(norm2 > area_eps2) || !std::isfinite(norm2)) continue;
        for (const auto idx : {i0, i1, i2}) {
            accum[idx][0] += c[0];
            accum[idx][1] += c[1];
            accum[idx][2] += c[2];
            used[idx] = 1;
        }
        kept_faces.push_back({i0, i1, i2});
    }
    if (kept_faces.empty()) return;

    std::vector<std::uint32_t> remap(wv, 0);
    std::size_t new_v = 0;
    for (std::size_t i = 0; i < wv; ++i) {
        if (used[i]) ++new_v;
    }
    if (out.vertex_count + new_v > limits.max_vertices
        || out.vertex_count + new_v > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())
        || out.triangle_count + kept_faces.size() > limits.max_triangles) {
        throw std::length_error("lattice mesh vertex or triangle count exceeds limit");
    }

    const auto base_vertex = static_cast<std::uint32_t>(out.vertex_count);
    out.positions.reserve((out.vertex_count + new_v) * 3);
    out.normals.reserve((out.vertex_count + new_v) * 3);
    out.indices.reserve((out.triangle_count + kept_faces.size()) * 3);

    std::uint32_t next_id = base_vertex;
    for (std::size_t i = 0; i < wv; ++i) {
        if (!used[i]) continue;
        remap[i] = next_id++;
        out.positions.push_back(welded_pos[i][0]);
        out.positions.push_back(welded_pos[i][1]);
        out.positions.push_back(welded_pos[i][2]);
        const double len = std::sqrt(dot_product(accum[i], accum[i]));
        Vec3d n;
        if (len > 1e-30 && std::isfinite(len)) {
            n = {accum[i][0] / len, accum[i][1] / len, accum[i][2] / len};
        } else {
            n = fallback_wall_normal(field, shape, spacing, welded_idx_pos[i], flip);
        }
        out.normals.push_back(static_cast<float>(n[0]));
        out.normals.push_back(static_cast<float>(n[1]));
        out.normals.push_back(static_cast<float>(n[2]));
    }
    for (const auto& f : kept_faces) {
        out.indices.push_back(remap[f[0]]);
        out.indices.push_back(remap[f[1]]);
        out.indices.push_back(remap[f[2]]);
    }
    out.vertex_count += new_v;
    out.triangle_count += kept_faces.size();
}

void append_cap_piece(
    const marching_cubes::Mesh& raw,
    const Shape& shape,
    std::size_t axis,
    int side,
    const std::array<double, 3>& box_m,
    const std::array<double, 3>& spacing,
    bool flip,
    const LatticeSurfaceLimits& limits,
    LatticeSurface& out) {
    const std::size_t raw_v = raw.vertices.size();
    if (raw_v == 0 || raw.faces.empty()) return;

    const float face_coord = static_cast<float>(side == 0 ? 0.0 : box_m[axis]);
    if (!std::isfinite(face_coord)) {
        throw std::invalid_argument("lattice cap coordinates overflow float32");
    }
    Vec3d n_out{0.0, 0.0, 0.0};
    n_out[axis] = side == 0 ? -1.0 : 1.0;

    double trans_area = 1.0;
    for (std::size_t d = 0; d < 3; ++d) {
        if (d != axis) trans_area *= spacing[d];
    }
    const double area_eps = 1e-12 * trans_area;

    // Weld exact coincident float32 cap positions on this face while staying
    // independent from wall vertices to preserve 90-degree crease normals.
    std::map<PosKey, std::uint32_t> pos_map;
    std::vector<std::uint32_t> raw_to_welded(raw_v);
    std::vector<std::array<float, 3>> welded_pos;
    welded_pos.reserve(raw_v);

    for (std::size_t i = 0; i < raw_v; ++i) {
        std::array<float, 3> p{};
        for (std::size_t d = 0; d < 3; ++d) {
            if (d == axis) {
                p[d] = face_coord == 0.0f ? 0.0f : face_coord;
            } else {
                float fcoord;
                if (raw.vertices[i][d] <= 0.0f) {
                    fcoord = 0.0f;
                } else if (raw.vertices[i][d] >= static_cast<float>(shape[d] - 1)) {
                    fcoord = static_cast<float>(box_m[d]);
                } else {
                    const double coord = static_cast<double>(raw.vertices[i][d]) * spacing[d];
                    fcoord = static_cast<float>(std::clamp(coord, 0.0, box_m[d]));
                }
                if (!std::isfinite(fcoord)) {
                    throw std::invalid_argument("lattice cap coordinates overflow float32");
                }
                if (fcoord == 0.0f) fcoord = 0.0f;
                p[d] = fcoord;
            }
        }
        const PosKey key{float_bits(p[0]), float_bits(p[1]), float_bits(p[2])};
        auto [it, inserted] = pos_map.emplace(key, static_cast<std::uint32_t>(welded_pos.size()));
        if (inserted) {
            welded_pos.push_back(p);
        }
        raw_to_welded[i] = it->second;
    }

    const std::size_t wv = welded_pos.size();
    std::vector<std::uint8_t> used(wv, 0);
    std::vector<std::array<std::uint32_t, 3>> kept_faces;
    kept_faces.reserve(raw.faces.size());

    for (const auto& f : raw.faces) {
        const std::uint32_t i0 = raw_to_welded[static_cast<std::size_t>(f[0])];
        const std::uint32_t i1 = raw_to_welded[static_cast<std::size_t>(flip ? f[2] : f[1])];
        const std::uint32_t i2 = raw_to_welded[static_cast<std::size_t>(flip ? f[1] : f[2])];
        if (i0 == i1 || i1 == i2 || i2 == i0) continue;
        const Vec3d p0{welded_pos[i0][0], welded_pos[i0][1], welded_pos[i0][2]};
        const Vec3d p1{welded_pos[i1][0], welded_pos[i1][1], welded_pos[i1][2]};
        const Vec3d p2{welded_pos[i2][0], welded_pos[i2][1], welded_pos[i2][2]};
        const Vec3d e1{p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
        const Vec3d e2{p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
        const double signed_double_area = dot_product(cross_product(e1, e2), n_out);
        if (!(signed_double_area > area_eps) || !std::isfinite(signed_double_area)) continue;
        used[i0] = used[i1] = used[i2] = 1;
        kept_faces.push_back({i0, i1, i2});
    }
    if (kept_faces.empty()) return;

    std::vector<std::uint32_t> remap(wv, 0);
    std::size_t new_v = 0;
    for (std::size_t i = 0; i < wv; ++i) {
        if (used[i]) ++new_v;
    }
    if (out.vertex_count + new_v > limits.max_vertices
        || out.vertex_count + new_v > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())
        || out.triangle_count + kept_faces.size() > limits.max_triangles) {
        throw std::length_error("lattice mesh vertex or triangle count exceeds limit");
    }

    const auto base_vertex = static_cast<std::uint32_t>(out.vertex_count);
    out.positions.reserve((out.vertex_count + new_v) * 3);
    out.normals.reserve((out.vertex_count + new_v) * 3);
    out.indices.reserve((out.triangle_count + kept_faces.size()) * 3);

    const float nx = static_cast<float>(n_out[0]);
    const float ny = static_cast<float>(n_out[1]);
    const float nz = static_cast<float>(n_out[2]);
    std::uint32_t next_id = base_vertex;
    for (std::size_t i = 0; i < wv; ++i) {
        if (!used[i]) continue;
        remap[i] = next_id++;
        out.positions.push_back(welded_pos[i][0]);
        out.positions.push_back(welded_pos[i][1]);
        out.positions.push_back(welded_pos[i][2]);
        out.normals.push_back(nx);
        out.normals.push_back(ny);
        out.normals.push_back(nz);
    }
    for (const auto& f : kept_faces) {
        out.indices.push_back(remap[f[0]]);
        out.indices.push_back(remap[f[1]]);
        out.indices.push_back(remap[f[2]]);
    }
    out.vertex_count += new_v;
    out.triangle_count += kept_faces.size();
}

std::vector<float> build_cap_volume(
    const Shape& shape,
    std::size_t axis,
    int side,
    const std::vector<float>& layer0_field,
    const std::vector<float>* layer1_field,
    float layer1_constant) {
    Shape cap_shape = shape;
    cap_shape[axis] = 2;
    const std::size_t slice_index = side == 0 ? 0 : shape[axis] - 1;
    std::vector<float> vol(cap_shape[0] * cap_shape[1] * cap_shape[2]);

    for (std::size_t i = 0; i < cap_shape[0]; ++i) {
        for (std::size_t j = 0; j < cap_shape[1]; ++j) {
            for (std::size_t k = 0; k < cap_shape[2]; ++k) {
                const std::size_t layer = axis == 0 ? i : (axis == 1 ? j : k);
                const std::size_t si = axis == 0 ? slice_index : i;
                const std::size_t sj = axis == 1 ? slice_index : j;
                const std::size_t sk = axis == 2 ? slice_index : k;
                const std::size_t src = (si * shape[1] + sj) * shape[2] + sk;
                const std::size_t dst = (i * cap_shape[1] + j) * cap_shape[2] + k;
                if (layer == 0) {
                    vol[dst] = layer0_field[src];
                } else {
                    vol[dst] = layer1_field != nullptr ? (*layer1_field)[src] : layer1_constant;
                }
            }
        }
    }
    return vol;
}

}  // namespace

LatticeSurface extract_lattice_surface(
    Topology topology,
    double cell_mm,
    const std::array<double, 3>& box_mm,
    const Shape& sample_shape,
    ArrayView<const double> walls_mm,
    ArrayView<const double> delta,
    LatticePhase phase,
    LatticeSurfaceLimits limits,
    const std::atomic<bool>* cancel) {
    check_cancel(cancel);
    const std::size_t count = checked_sample_count(sample_shape, limits.max_sample_points);

    std::vector<double> phi(count), lower(count), upper(count);
    signed_wall_grid(topology, cell_mm, box_mm, sample_shape, walls_mm, delta,
                     {phi.data(), phi.size()}, {lower.data(), lower.size()}, {upper.data(), upper.size()});
    check_cancel(cancel);

    double max_abs_field = 1.0;
    double min_wall_gap = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < count; ++i) {
        max_abs_field = std::max(max_abs_field, std::max(std::fabs(phi[i] - lower[i]), std::fabs(phi[i] - upper[i])));
        const double gap = upper[i] - lower[i];
        if (gap > 0.0) min_wall_gap = std::min(min_wall_gap, gap);
    }
    const float eps = compute_ulp_eps(sample_shape, max_abs_field, min_wall_gap);

    std::vector<float> f_low;
    std::vector<float> f_high;
    if (phase != LatticePhase::fluid_b) {
        f_low.resize(count);
        for (std::size_t i = 0; i < count; ++i) {
            f_low[i] = perturb_near_zero(phi[i] - lower[i], eps);
        }
    }
    if (phase != LatticePhase::fluid_a) {
        f_high.resize(count);
        for (std::size_t i = 0; i < count; ++i) {
            f_high[i] = perturb_near_zero(phi[i] - upper[i], eps);
        }
    }
    // Release double-precision scratch buffers before running Marching Cubes.
    phi.clear(); phi.shrink_to_fit();
    lower.clear(); lower.shrink_to_fit();
    upper.clear(); upper.shrink_to_fit();

    const std::array<double, 3> box_m{box_mm[0] * 1e-3, box_mm[1] * 1e-3, box_mm[2] * 1e-3};
    const std::array<double, 3> spacing{
        box_m[0] / static_cast<double>(sample_shape[0] - 1),
        box_m[1] / static_cast<double>(sample_shape[1] - 1),
        box_m[2] / static_cast<double>(sample_shape[2] - 1),
    };

    const std::size_t raw_v_cap = limits.max_raw_vertices
        ? limits.max_raw_vertices
        : (limits.max_vertices > std::numeric_limits<std::size_t>::max() / 2
               ? std::numeric_limits<std::size_t>::max()
               : limits.max_vertices * 2);
    const std::size_t raw_t_cap = limits.max_raw_triangles
        ? limits.max_raw_triangles
        : (limits.max_triangles > std::numeric_limits<std::size_t>::max() / 2
               ? std::numeric_limits<std::size_t>::max()
               : limits.max_triangles * 2);
    std::size_t raw_v_used = 0;
    std::size_t raw_t_used = 0;

    auto extract_bounded = [&](const std::vector<float>& vol, const Shape& sh) -> marching_cubes::Mesh {
        if (raw_v_used >= raw_v_cap || raw_t_used >= raw_t_cap) {
            throw std::length_error("marching cubes raw vertex or triangle budget exhausted");
        }
        const marching_cubes::MeshBounds bounds{raw_v_cap - raw_v_used, raw_t_cap - raw_t_used, cancel};
        auto raw = marching_cubes::mesh_bounded(vol.data(), sh[0], sh[1], sh[2], 0.0, bounds);
        raw_v_used += raw.vertices.size();
        raw_t_used += raw.faces.size();
        return raw;
    };

    LatticeSurface out;

    // 1. Interior TPMS wall surfaces (separate lower/upper extraction for solid phase S).
    // marching_cubes::mesh produces outward CCW winding along +grad(field).
    if (phase == LatticePhase::fluid_a) {
        check_cancel(cancel);
        if (crosses_zero(f_low)) {
            const auto raw = extract_bounded(f_low, sample_shape);
            append_wall_piece(raw, f_low, sample_shape, box_m, spacing, /*flip=*/false, limits, out);
        }
    } else if (phase == LatticePhase::fluid_b) {
        check_cancel(cancel);
        if (crosses_zero(f_high)) {
            const auto raw = extract_bounded(f_high, sample_shape);
            append_wall_piece(raw, f_high, sample_shape, box_m, spacing, /*flip=*/true, limits, out);
        }
    } else {
        check_cancel(cancel);
        if (crosses_zero(f_low)) {
            const auto raw_lo = extract_bounded(f_low, sample_shape);
            append_wall_piece(raw_lo, f_low, sample_shape, box_m, spacing, /*flip=*/true, limits, out);
        }
        check_cancel(cancel);
        if (crosses_zero(f_high)) {
            const auto raw_hi = extract_bounded(f_high, sample_shape);
            append_wall_piece(raw_hi, f_high, sample_shape, box_m, spacing, /*flip=*/false, limits, out);
        }
    }

    // 2. Six planar domain-boundary caps with exact outward normals and independent vertices.
    const std::vector<float>& cap_layer0 = phase == LatticePhase::fluid_b ? f_high : f_low;
    const std::vector<float>* cap_layer1 = phase == LatticePhase::solid ? &f_high : nullptr;
    const float cap_const1 = phase == LatticePhase::fluid_a ? 1.0f : -1.0f;

    for (std::size_t axis = 0; axis < 3; ++axis) {
        Shape cap_shape = sample_shape;
        cap_shape[axis] = 2;
        for (int side = 0; side < 2; ++side) {
            check_cancel(cancel);
            const auto cap_vol = build_cap_volume(sample_shape, axis, side, cap_layer0, cap_layer1, cap_const1);
            if (!crosses_zero(cap_vol)) continue;
            const auto raw_cap = extract_bounded(cap_vol, cap_shape);
            const bool cap_flip = phase == LatticePhase::fluid_a ? (side == 0) : (side == 1);
            append_cap_piece(raw_cap, sample_shape, axis, side, box_m, spacing, cap_flip, limits, out);
        }
    }

    return out;
}

}  // namespace tpmshx::geometry
