// Independent checks of the geometry, grid, zone and field kernels.
#include "tpmshx/asym_geometry.hpp"
#include "tpmshx/geometry.hpp"
#include "tpmshx/grid.hpp"
#include "tpmshx/model_coefficients.hpp"
#include "tpmshx/zones.hpp"
#include "../../native/geometry/field_continuous.hpp"
#include "../../native/geometry/field_lut.hpp"
#include "../../native/geometry/field_sigmoid.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace g = tpmshx::geometry;
namespace a = tpmshx::geometry::asym;
namespace f = tpmshx::fields;
using tpmshx::ArrayView;
using tpmshx::Topology;

void check(bool passed, const char* message) {
    if (!passed) throw std::runtime_error(message);
}

template<class Operation>
void invalid(Operation operation, const char* expected) {
    try { operation(); }
    catch (const std::invalid_argument& error) {
        check(std::string(error.what()) == expected, "incorrect invalid-model reason");
        return;
    }
    throw std::runtime_error("invalid model was accepted");
}

template<class Error, class Operation>
void rejects(Operation operation, const char* message) {
    try { operation(); }
    catch (const Error&) { return; }
    throw std::runtime_error(message);
}

ArrayView<const double> view(const std::vector<double>& values) {
    return {values.data(), values.size()};
}

bool all_equal(const std::vector<double>& values, double expected) {
    return std::all_of(values.begin(), values.end(), [&](double value) { return value == expected; });
}

// Count the inclusive solid voxels and the solid-to-fluid faces with a direct scan.
void check_counts(Topology topology, std::size_t n) {
    const auto phi = g::phi_grid(topology, n);
    const auto index = g::PhiIndex::from_topology(topology, n);
    check(index.phi() == phi, "indexed phi differs from the generated grid");
    std::vector<double> ordered(phi.size());
    std::transform(phi.begin(), phi.end(), ordered.begin(), [](double value) { return std::fabs(value); });
    std::sort(ordered.begin(), ordered.end());
    std::vector<double> thresholds{-1., 0.};
    const std::size_t step = std::max<std::size_t>(1, ordered.size() / 23);
    for (std::size_t i = 0; i < ordered.size(); i += step) thresholds.push_back(ordered[i]);
    thresholds.push_back(ordered.back());
    thresholds.push_back(ordered.back() + 1.);
    for (const double threshold : thresholds) {
        std::vector<bool> solid(phi.size());
        std::size_t occupied = 0;
        for (std::size_t i = 0; i < phi.size(); ++i) {
            solid[i] = std::fabs(phi[i]) <= threshold;
            occupied += solid[i] ? 1 : 0;
        }
        std::int64_t faces = 0;
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j)
                for (std::size_t k = 0; k < n; ++k) {
                    const std::size_t here = (i * n + j) * n + k;
                    if (i + 1 < n && solid[here] != solid[here + n * n]) ++faces;
                    if (j + 1 < n && solid[here] != solid[here + n]) ++faces;
                    if (k + 1 < n && solid[here] != solid[here + 1]) ++faces;
                }
        const auto counts = index.counts(threshold);
        check(counts.occupied == occupied && counts.faces == faces && counts.voxels == phi.size(),
              "indexed counts differ from the direct voxel scan");
    }
}

// Apply the sigma 2 Gaussian as one direct two-dimensional sum with half-sample reflection.
std::vector<double> gaussian_reference(const std::vector<double>& input, std::size_t nx, std::size_t ny) {
    std::array<double, 17> weights{};
    double total = 0.;
    for (int offset = -8; offset <= 8; ++offset) {
        weights[static_cast<std::size_t>(offset + 8)] = std::exp(-.5 * offset * offset / 4.);
        total += weights[static_cast<std::size_t>(offset + 8)];
    }
    for (auto& weight : weights) weight /= total;
    const auto reflect = [](long long position, std::size_t count) {
        const long long period = 2 * static_cast<long long>(count);
        const long long folded = ((position % period) + period) % period;
        return static_cast<std::size_t>(folded < static_cast<long long>(count) ? folded : period - 1 - folded);
    };
    std::vector<double> result(input.size());
    for (std::size_t x = 0; x < nx; ++x)
        for (std::size_t y = 0; y < ny; ++y) {
            double sum = 0.;
            for (int i = -8; i <= 8; ++i)
                for (int j = -8; j <= 8; ++j) {
                    const auto row = reflect(static_cast<long long>(x) + i, nx);
                    const auto column = reflect(static_cast<long long>(y) + j, ny);
                    sum += weights[static_cast<std::size_t>(i + 8)] * weights[static_cast<std::size_t>(j + 8)]
                        * input[row * ny + column];
                }
            result[x * ny + y] = sum;
        }
    return result;
}

void check_gaussian() {
    const std::array<std::pair<std::size_t, std::size_t>, 7> shapes{{
        {1, 1}, {1, 2}, {2, 1}, {2, 3}, {7, 5}, {17, 19}, {33, 21}}};
    for (const auto& [nx, ny] : shapes)
        for (int pattern = 0; pattern < 3; ++pattern) {
            std::vector<double> values(nx * ny, pattern == 0 ? .37 : 0.);
            if (pattern == 1) values[ny - 1] = 1.;
            if (pattern == 2)
                for (std::size_t i = 0; i < values.size(); ++i)
                    values[i] = std::sin(1.7 * static_cast<double>(i) + .3) + .17 * static_cast<double>(i / ny);
            const auto actual = tpmshx::zones::gaussian_sigma2(values, nx, ny);
            const auto expected = gaussian_reference(values, nx, ny);
            for (std::size_t i = 0; i < values.size(); ++i)
                check(std::fabs(actual[i] - expected[i]) <= 1e-13, "Gaussian differs from the direct reference");
        }
}

void check_fields() {
    const auto widths = tpmshx::grid::uniform(3, .03);
    check(widths.size() == 3, "uniform grid count changed");
    for (const double width : widths) check(std::fabs(width - .01) < 1e-16, "uniform width changed");
    const std::vector<tpmshx::zones::Bounds> rows{{0., 1., 0., 1.}};
    const auto ids = tpmshx::zones::assign(1, 2, 2, 1, 1., rows, nullptr, nullptr);
    check(ids == std::vector<std::int32_t>(4, 0), "single rectangle zone ids changed");
    // Each row gives cross1, stream, cross2, the solver-to-real permutation and the reverse flag.
    const std::array<std::array<std::int32_t, 7>, 6> axis_rows{{
        {1, 0, 2, 1, 0, 2, 0}, {1, 0, 2, 1, 0, 2, 1}, {0, 1, 2, 0, 1, 2, 0},
        {0, 1, 2, 0, 1, 2, 1}, {0, 2, 1, 0, 2, 1, 0}, {0, 2, 1, 0, 2, 1, 1}}};
    for (std::int32_t direction = 0; direction < 6; ++direction)
        check(tpmshx::grid::axis_map(direction) == axis_rows[direction], "port axis map changed");

    const std::vector<double> axes{0., 1.}, values(4, 2.);
    const f::XYFit fit(axes.data(), 2, axes.data(), 2, values.data(), values.size(), 1, 1);
    const std::vector<double> constant(4, 2.);
    check(fit.sample(values.data(), values.size(), axes.data(), 2, axes.data(), 2, 1., 3.) == constant,
          "constant XY fit changed");
    const double midpoint = .5;
    const std::array<std::size_t, 2> counts{1, 2}, samples{2, 2};
    const std::array<const double*, 2> controls{&midpoint, axes.data()}, points{axes.data(), axes.data()};
    check(f::sample_tensor(2, counts.data(), controls.data(), values.data(), 2, 3, samples.data(),
                           points.data(), 1., 3.) == constant, "constant tensor sample changed");

    const std::vector<double> table{0., 2., 1., 3.};
    f::validate_lut_axes(axes.data(), 2, axes.data(), 2);
    const f::LUTView lut{axes.data(), axes.data(), table.data(), table.data(), 2, 2, 4, 1u, 1u};
    const auto sampled = f::sample_lut(lut, &midpoint, &midpoint, 1);
    check(sampled[0] == std::vector<double>{1.5} && sampled[1] == std::vector<double>{1.5},
          "bilinear LUT midpoint changed");

    const double zero = 0., point = 1.5;
    const auto centre = f::sigmoid_values(&zero, 1, 0., 1.);
    check(centre.values == std::vector<double>{.5} && centre.exp_overflow == std::vector<std::uint32_t>{0u},
          "sigmoid centre changed");
    // The exponent is clipped to -50 before exp.
    const auto clipped = f::sigmoid_values(&point, 1, .5, -.02);
    check(clipped.values == std::vector<double>{1. / (1. + std::exp(50.))}
          && clipped.exp_overflow == std::vector<std::uint32_t>{0u}, "sigmoid exponent clip changed");
}

void check_standard(const g::PhiIndex& index) {
    const auto diamond = g::calibration(Topology::diamond);
    const std::vector<double> cells{7., 8.}, walls{.4, .3};
    const auto rows = g::standard_material_geometry_batch(index, diamond, view(cells), view(walls), 16., .5);
    check(rows.size() == 2, "standard batch row count changed");
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto& field = rows[i].geometry;
        check(field.epsilon > 0. && field.epsilon < 1., "standard porosity is outside (0, 1)");
        check(field.epsilon_a == .5 * field.epsilon && field.epsilon_b == field.epsilon_a, "side porosity changed");
        check(field.area_density > 0. && field.hydraulic_diameter == 4. * field.epsilon_a / field.area_density,
              "standard hydraulic diameter changed");
        check(rows[i].solid_conductivity == .5 * (1. - field.epsilon) * 16., "solid conductivity changed");
        const auto scalar = g::standard_geometry(index, diamond, cells[i], walls[i]);
        check(scalar.epsilon == field.epsilon && scalar.epsilon_a == field.epsilon_a
              && scalar.epsilon_b == field.epsilon_b && scalar.area_density == field.area_density
              && scalar.hydraulic_diameter == field.hydraulic_diameter, "scalar and batch geometry differ");
        const auto raw = g::raw_geometry(index, diamond, cells[i], walls[i]);
        check(raw.epsilon == field.epsilon && raw.area_density == field.area_density, "raw and standard geometry differ");
    }
    rejects<std::invalid_argument>([&] { g::standard_geometry(index, diamond, 7., -1.); },
                                   "negative wall was accepted");
    check(g::standard_material_geometry_batch(index, diamond, {nullptr, 0}, {nullptr, 0}, 16.).empty(),
          "empty standard batch returned rows");

    const auto coarse = g::PhiIndex::from_topology(Topology::diamond, 1);
    const auto raw = g::raw_geometry(coarse, diamond, 7., .4);
    check(raw.epsilon == 0. && raw.area_density == 0., "coarse raw geometry changed");
    rejects<std::invalid_argument>([&] {
        g::standard_material_geometry_batch(coarse, diamond, {cells.data(), 1}, {walls.data(), 1}, 16.);
    }, "degenerate coarse node was accepted");

    const auto minimum = g::minimum_solid_geometry(index, diamond, {4., 8.}, {.3, .6});
    check(minimum.cell_mm == 8. && minimum.wall_mm == .3 && minimum.epsilon > 0., "standard minimum changed");
    const auto phi = g::phi_grid(Topology::diamond, 32);
    check(std::isfinite(phi.front()) && std::isfinite(phi.back()), "phi grid is not finite");
}

void check_materials() {
    const auto gyroid = g::calibration(Topology::gyroid).solid_tortuosity;
    const std::vector<double> epsilon{.7, .4}, area{1e-30, 1200.};
    const auto chi = g::effective_chi(gyroid, view(epsilon), .25);
    const auto conductivity = g::solid_conductivity(gyroid, view(epsilon), 16., .25);
    for (std::size_t i = 0; i < epsilon.size(); ++i) {
        check(chi[i] == .25 && conductivity[i] == .25 * (1. - epsilon[i]) * 16., "material override changed");
        const auto lut = g::lut_geometry(gyroid, epsilon[i], area[i], 16., .25);
        const auto& field = lut.material.geometry;
        check(field.epsilon == epsilon[i] && field.epsilon_a == epsilon[i] / 2. && field.epsilon_b == field.epsilon_a,
              "LUT porosity changed");
        check(field.area_density == area[i] && field.hydraulic_diameter == 2. * epsilon[i] / (area[i] + 1e-30),
              "LUT hydraulic diameter changed");
        check(lut.material.solid_conductivity == conductivity[i] && lut.hydraulic_radius == field.hydraulic_diameter / 2.,
              "LUT material order changed");
    }

    const auto table = g::Co2GeometryTable::from_generated(Topology::gyroid);
    const std::vector<double> cells{7., 8.}, walls{.4, .3};
    for (const auto& row : table.evaluate_batch(view(cells), view(walls), 16., .5)) {
        const auto& field = row.geometry;
        check(field.epsilon > 0. && field.epsilon_a == field.epsilon / 2. && field.area_density > 0.
              && field.hydraulic_diameter > 0., "CO2 geometry row changed");
    }
    check(table.evaluate_batch({nullptr, 0}, {nullptr, 0}, 16.).empty(), "empty CO2 batch returned rows");
    const std::vector<double> outside{7., 9.};
    rejects<std::invalid_argument>([&] { table.evaluate_batch(view(outside), view(walls), 16.); },
                                   "CO2 cell outside the table was accepted");
    const auto minimum = table.minimum_solid_geometry({4., 8.}, {.3, .6});
    check(minimum.cell_mm >= 4. && minimum.cell_mm <= 8. && minimum.wall_mm >= .3 && minimum.wall_mm <= .6,
          "CO2 minimum is outside its bounds");
    for (const double wall : walls) check(g::hydraulic_radius(wall) == wall / 2., "hydraulic radius changed");
}

void check_sides(const g::PhiIndex& index) {
    const auto diamond = g::calibration(Topology::diamond);
    const double threshold = g::level_set_threshold(diamond.level_set, .4 / 7.);
    check(threshold > 0. && g::level_set_threshold(diamond.level_set, .3 / 8.) > 0., "level-set threshold changed");

    const std::array<double, 3> box{7. / 4., 5., 3.};
    const std::vector<double> wall{.4}, deltas{-.2, -.1, 0., .1, .2, .3, .4, .5};
    std::vector<double> samples(8), lower(8), upper(8);
    g::signed_wall_grid(Topology::diamond, 7., box, {2, 2, 2}, view(wall), view(deltas),
                        {samples.data(), 8}, {lower.data(), 8}, {upper.data(), 8});
    check(samples[0] == 0. && std::fabs(samples[4] - 1.) < 1e-15, "signed wall phase changed");
    for (std::size_t i = 0; i < deltas.size(); ++i)
        check(lower[i] == deltas[i] - threshold && upper[i] == deltas[i] + threshold, "signed wall limits changed");
    const char* half_cell = "Wall thickness must satisfy 2*t < L, with usable pore space";
    const double below = std::nextafter(3.5, 0.);
    const double above = std::nextafter(3.5, 4.);
    const std::vector<double> cell_seven{7.};
    const std::vector<double> wall_below{below}, wall_equal{3.5}, wall_above{above};
    g::validate_standard_dimensions(view(cell_seven), view(wall_below));
    invalid([&] { g::validate_standard_dimensions(view(cell_seven), view(wall_equal)); }, half_cell);
    invalid([&] { g::validate_standard_dimensions(view(cell_seven), view(wall_above)); }, half_cell);
    g::signed_wall_grid(Topology::diamond, 7., box, {2, 2, 2}, view(wall_below), {deltas.data(), 1},
                        {samples.data(), 8}, {lower.data(), 8}, {upper.data(), 8});
    std::fill(samples.begin(), samples.end(), -77.);
    std::fill(lower.begin(), lower.end(), -77.);
    std::fill(upper.begin(), upper.end(), -77.);
    std::vector<double> local(8, .4);
    for (const double rejected : {3.5, above}) {
        local[7] = rejected;
        invalid([&] {
            g::signed_wall_grid(Topology::diamond, 7., box, {2, 2, 2}, view(local), {deltas.data(), 1},
                                {samples.data(), 8}, {lower.data(), 8}, {upper.data(), 8});
        }, half_cell);
    }
    check(all_equal(samples, -77.) && all_equal(lower, -77.) && all_equal(upper, -77.),
          "failed signed wall grid changed its outputs");

    const auto phi = g::phi_grid(Topology::diamond, 32);
    const g::Shape shape{32, 32, 32};
    const auto offset = a::double_levels(threshold, .3), reference = a::double_levels(threshold, 0.);
    const auto porosity = a::eps_sides(view(phi), offset);
    check(porosity.a > porosity.b && porosity.total == porosity.a + porosity.b, "side porosity order changed");
    const auto area = a::a0_sides(view(phi), shape, offset, .007, 32., 1.553);
    check(area[0] > 0. && area[1] > 0., "side area is not positive");
    const auto diameter = a::dh_sides(view(phi), shape, offset, .007, 32., 1.553);
    check(diameter[0] == 4. * porosity.a / area[0], "side hydraulic diameter changed");
    check(a::wall_thickness(view(phi), shape, offset, .007, 32., 1.553) > 0., "wall thickness is not positive");

    const auto raw = a::prepare_sides(view(phi), shape, offset, reference, false, .007, 32., 1.553);
    const auto prepared = a::prepare_from_index(index, diamond, 7., .4, .3);
    check(prepared.sides.has_value() && prepared.split_a > .5 && prepared.split_a == raw.split_a,
          "indexed and raw side preparation differ");
    check(a::split_from_index(index, diamond, 7., .4, .3) == prepared.split_a, "indexed split differs");
    // Each side holds the voxel area and the marching-cubes diameter at the offset and at zero offset.
    const auto mc_diameter = a::dh_sides(view(phi), shape, offset, .007, 32., 1.553, true);
    const auto reference_area = a::a0_sides(view(phi), shape, reference, .007, 32., 1.553);
    const auto reference_diameter = a::dh_sides(view(phi), shape, reference, .007, 32., 1.553, true);
    check(mc_diameter[0] != diameter[0] && reference_area[0] != area[0], "side reference values are not distinct");
    for (std::size_t side = 0; side < 2; ++side) {
        const auto& left = (*prepared.sides)[side];
        const auto& right = (*raw.sides)[side];
        check(right.area == area[side] && right.diameter == mc_diameter[side]
              && right.reference_area == reference_area[side]
              && right.reference_diameter == reference_diameter[side], "raw side field columns changed");
        check(left.area == right.area && left.diameter == right.diameter && left.reference_area == right.reference_area
              && left.reference_diameter == right.reference_diameter, "indexed and raw side fields differ");
    }
    const auto zero = a::prepare_from_index(index, diamond, 7., .4, 0.);
    check(zero.split_a == .5 && !zero.sides, "zero offset prepared side fields");

    const auto from_sides = a::dh_from_sides(.4, .2, 0., 500.);
    check(from_sides[0] == 0. && std::fabs(from_sides[1] - .0016) < 1e-18, "side diameter from areas changed");
    check(std::fabs(a::wall_thickness_from_sides(.7, 1000., 2000.) - .0002) < 1e-18, "wall from sides changed");
    const std::vector<double> epsilon{.7, .4};
    const auto split = a::split_porosity(view(epsilon), .25);
    check(split.a[0] == epsilon[0] * .25 && split.b[0] == epsilon[0] * .75, "porosity split changed");

    const auto empty_levels = a::double_levels(1., 0.);
    const auto empty = a::eps_sides({nullptr, 0}, empty_levels);
    check(std::isnan(empty.a) && std::isnan(empty.b) && std::isnan(empty.total), "empty side porosity is not NaN");
    const auto empty_prepared = a::prepare_sides({nullptr, 0}, {0, 2, 2}, empty_levels, empty_levels, true, 0., 0., 0.);
    check(empty_prepared.split_a == .5 && !empty_prepared.sides, "empty side preparation changed");
    const std::vector<double> solid(8, 0.);
    rejects<std::domain_error>([&] { a::split_a(view(solid), a::double_levels(1., .2), false); },
                               "all-solid split was accepted");
}

int main() {
    try {
        const g::PhiIndex index({2, 2, 2}, {0., 1., 1., 1., 1., 1., 1., 2.});
        const std::array<double, 5> levels{-1., 0., .5, 1., 2.};
        const std::array<std::size_t, 5> occupied{0, 1, 1, 7, 8};
        const std::array<std::int64_t, 5> faces{0, 3, 3, 3, 0};
        for (std::size_t i = 0; i < levels.size(); ++i) {
            const auto counts = index.counts(levels[i]);
            check(counts.occupied == occupied[i] && counts.faces == faces[i], "inclusive face count changed");
        }
        auto model = g::calibration(tpmshx::Topology::diamond);
        model.level_set = {-1., 0.};
        invalid([&] { g::minimum_solid_geometry(index, model, {4., 8.}, {.3, .6}); },
                "The level-set model does not certify monotone solid volume");

        std::vector<g::Co2GeometryNode> nodes;
        for (const auto& row : tpmshx::model_coefficients::co2_geometry_nodes[0])
            nodes.push_back({row[0], row[1], row[2], row[3], row[4]});
        for (auto& node : nodes)
            node.epsilon_single = node.cell_mm == 6. && node.wall_mm == .4 ? .45 : .2;
        const g::Co2GeometryTable table(nodes, g::calibration(tpmshx::Topology::diamond).solid_tortuosity);
        const auto minimum = table.minimum_solid_geometry({5.2, 7.8}, {.33, .57});
        check(minimum.cell_mm == 6. && minimum.wall_mm == .4 && minimum.epsilon == .9,
              "CO2 minimum missed an interior node");
        nodes.push_back(nodes.front());
        invalid([&] { g::Co2GeometryTable duplicate(nodes, model.solid_tortuosity); },
                "CO2 geometry requires a complete, unique 5 by 4 grid");
        const auto empty = g::lut_geometry(model.solid_tortuosity, 0., 0., 16.);
        check(empty.material.geometry.hydraulic_diameter == 0. && empty.hydraulic_radius == 0.,
              "empty LUT node did not retain zero diameter");

        for (const auto topology : {Topology::diamond, Topology::gyroid}) check_counts(topology, 13);
        const auto diamond = g::PhiIndex::from_topology(Topology::diamond, 32);
        check_standard(diamond);
        check_materials();
        check_sides(diamond);
        check_gaussian();
        check_fields();
        std::cout << "geometry kernel checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
