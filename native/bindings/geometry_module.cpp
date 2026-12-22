#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "common/ndarray.hpp"
#include "tpmshx/asym_geometry.hpp"
#include "tpmshx/geometry.hpp"
#include "tpmshx/grid.hpp"
#include "tpmshx/lattice_surface.hpp"
#include "tpmshx/zones.hpp"
#include "../geometry/field_continuous.hpp"
#include "../geometry/field_sigmoid.hpp"

namespace tpmshx::bindings {
using namespace nb::literals;
namespace g = geometry;
namespace a = geometry::asym;
namespace f = fields;

using Phi = nb::ndarray<nb::numpy, const double, nb::ndim<3>, nb::c_contig, nb::device::cpu>;
using Ids = nb::ndarray<nb::numpy, std::int32_t, nb::c_contig, nb::device::cpu>;
using Window = std::array<std::optional<double>, 4>;
using PortValue = std::tuple<std::int32_t, bool, std::array<Window, 2>>;

// The status numbers are the catalog codes of the geometry and field operation families.
enum class Family { geometry, field };

template<Family family, class Work> nb::tuple call(Work&& work) {
    using Value = std::invoke_result_t<Work&>;
    using Stored = std::conditional_t<std::is_void_v<Value>, bool, Value>;
    std::optional<Stored> value;
    int status = 0;
    std::string message;
    {
        nb::gil_scoped_release release;
        try {
            if constexpr (std::is_void_v<Value>) {
                work();
                value.emplace(true);
            } else {
                value.emplace(work());
            }
        } catch (const std::invalid_argument& error) {
            status = 1;
            message = error.what();
        } catch (const std::length_error& error) {
            status = family == Family::geometry ? 4 : 3;
            message = error.what();
        } catch (const std::domain_error& error) {
            status = family == Family::geometry ? 2 : 3;
            message = error.what();
        } catch (const std::bad_alloc& error) {
            status = family == Family::field ? 2 : 3;
            message = family == Family::field ? "field allocation failed" : error.what();
        } catch (const std::exception& error) {
            status = 3;
            message = error.what();
        }
    }
    if (status) return nb::make_tuple(status, message, nb::none());
    if constexpr (std::is_void_v<Value>) return nb::make_tuple(0, message, nb::none());
    else return nb::make_tuple(0, message, nb::cast(std::move(*value)));
}

ArrayView<const double> view(const Input& input) { return {input.data(), input.size()}; }
ArrayView<double> view(const Output& output) { return {output.data(), output.size()}; }
std::vector<double> values(const Input& input) { return {input.data(), input.data() + input.size()}; }

// Python allocates each output with the extent that the kernel returns.
template<class Range, class Target> void fill(const Range& source, const Target& target) {
    if (static_cast<std::size_t>(source.size()) != target.size())
        throw std::invalid_argument("native geometry output element count is incorrect");
    std::copy(source.begin(), source.end(), target.data());
}

// A C-contiguous NumPy view can have unaligned element storage. Check it before the first read.
const Input& aligned(const Input& input, const char* message) {
    if (input.size() && reinterpret_cast<std::uintptr_t>(input.data()) % alignof(double))
        throw std::invalid_argument(message);
    return input;
}

const Input& grid_input(const Input& input) {
    return aligned(input, "grid buffer address or alignment is invalid");
}

const Input& field_input(const Input& input) {
    return aligned(input, "field buffer address, range or alignment is invalid");
}

void same_count(const Input& first, const Input& second) {
    if (first.size() != second.size()) throw std::invalid_argument("geometry input element counts differ");
}

Topology topology(std::uint32_t code) {
    switch (code) {
    case 0: return Topology::diamond;
    case 1: return Topology::gyroid;
    default: throw std::invalid_argument("TPMS geometry supports Diamond and Gyroid only");
    }
}

g::LatticePhase lattice_phase(std::uint32_t code) {
    switch (code) {
    case 0: return g::LatticePhase::fluid_a;
    case 1: return g::LatticePhase::fluid_b;
    case 2: return g::LatticePhase::solid;
    default: throw std::invalid_argument("TPMS lattice phase must be A, B, or S");
    }
}

template<class T>
nb::ndarray<nb::numpy, T, nb::shape<-1, 3>, nb::c_contig> take_vec_n3(std::vector<T>&& values, std::size_t rows) {
    std::size_t dims[2] = {rows, 3};
    if (rows == 0) {
        return nb::ndarray<nb::numpy, T, nb::shape<-1, 3>, nb::c_contig>(nullptr, 2, dims, nb::handle());
    }
    auto* owned = new std::vector<T>(std::move(values));
    nb::capsule owner(owned, [](void* ptr) noexcept { delete static_cast<std::vector<T>*>(ptr); });
    return nb::ndarray<nb::numpy, T, nb::shape<-1, 3>, nb::c_contig>(owned->data(), 2, dims, owner);
}

struct Index {
    g::PhiIndex value;
    Topology topology;
};

g::Calibration model(const Index& index, std::uint32_t code) {
    const auto selected = topology(code);
    if (index.topology != selected) throw std::invalid_argument("geometry index and requested topology disagree");
    return g::calibration(selected);
}

g::Shape shape(const Phi& phi) { return {phi.shape(0), phi.shape(1), phi.shape(2)}; }

bool marching_cubes(std::int64_t method) {
    if (method != 0 && method != 1)
        throw std::invalid_argument("geometry area method must be voxel or marching cubes");
    return method == 1;
}

std::array<double, 6> material_row(const g::MaterialGeometry& value) {
    const auto& field = value.geometry;
    return {field.epsilon, field.epsilon_a, field.epsilon_b, field.area_density,
            field.hydraulic_diameter, value.solid_conductivity};
}

void fill_rows(const std::vector<g::MaterialGeometry>& rows, const Output& target) {
    std::vector<double> local;
    local.reserve(rows.size() * 6);
    for (const auto& row : rows) {
        const auto values = material_row(row);
        local.insert(local.end(), values.begin(), values.end());
    }
    fill(local, target);
}

void fill_minimum(const g::MinimumGeometry& value, const Output& target) {
    fill(std::array<double, 3>{value.cell_mm, value.wall_mm, value.epsilon}, target);
}

grid::Port port(const PortValue& value) {
    grid::Port result{std::get<0>(value), std::get<1>(value), {}};
    for (std::size_t i = 0; i < 2; ++i) {
        const auto& window = std::get<2>(value)[i];
        auto& end = result.ends[i];
        end.center = window[0];
        end.width = window[1];
        end.center2 = window[2];
        end.width2 = window[3];
    }
    return result;
}

std::vector<grid::Port> ports(const std::vector<PortValue>& values) {
    std::vector<grid::Port> result;
    result.reserve(values.size());
    for (const auto& value : values) result.push_back(port(value));
    return result;
}

template<class... Arguments, class Function>
void geometry_entry(nb::module_& module, const char* name, Function function) {
    module.def(name, [function](Arguments... arguments) {
        return call<Family::geometry>([&] { return function(arguments...); });
    });
}

void bind_cells(nb::module_& module) {
    nb::class_<Index>(module, "PhiIndex");
    module.def("index_create", [](std::uint32_t code, std::size_t n) {
        return call<Family::geometry>([&] {
            const auto selected = topology(code);
            return std::make_unique<Index>(Index{g::PhiIndex::from_topology(selected, n), selected});
        });
    }, "code"_a.noconvert(), "n"_a.noconvert());
    module.def("phi_grid", [](std::uint32_t code, std::size_t n, const Output& out) {
        return call<Family::geometry>([&] {
            const auto selected = topology(code);
            if (!n) throw std::invalid_argument("geometry resolution N must be positive");
            fill(g::phi_grid(selected, n), out);
        });
    }, "code"_a.noconvert(), "n"_a.noconvert(), "out"_a.noconvert());
    module.def("signed_wall_grid", [](std::uint32_t code, double cell, const std::array<double, 3>& box,
                                      const std::array<std::size_t, 3>& samples, const Input& walls,
                                      const Input& delta, const Output& phi, const Output& lower,
                                      const Output& upper) {
        return call<Family::geometry>([&] {
            g::signed_wall_grid(topology(code), cell, box, samples, view(walls), view(delta),
                                view(phi), view(lower), view(upper));
        });
    }, "code"_a.noconvert(), "cell"_a, "box"_a, "samples"_a.noconvert(), "walls"_a.noconvert(), "delta"_a.noconvert(),
       "phi"_a.noconvert(), "lower"_a.noconvert(), "upper"_a.noconvert());
    module.def("lattice_surface", [](std::uint32_t code, double cell, const std::array<double, 3>& box,
                                     const std::array<std::size_t, 3>& samples, const Input& walls,
                                     const Input& delta, std::uint32_t phase,
                                     std::size_t max_sample_points, std::size_t max_vertices,
                                     std::size_t max_triangles) {
        std::optional<g::LatticeSurface> surface;
        int status = 0;
        std::string message;
        const auto walls_view = view(walls);
        const auto delta_view = view(delta);
        {
            nb::gil_scoped_release release;
            try {
                g::LatticeSurfaceLimits limits{max_sample_points, max_vertices, max_triangles};
                surface.emplace(g::extract_lattice_surface(
                    topology(code), cell, box, samples, walls_view, delta_view,
                    lattice_phase(phase), limits, nullptr));
            } catch (const std::invalid_argument& error) {
                status = 1;
                message = error.what();
            } catch (const std::length_error& error) {
                status = 4;
                message = error.what();
            } catch (const std::domain_error& error) {
                status = 2;
                message = error.what();
            } catch (const std::exception& error) {
                status = 3;
                message = error.what();
            }
        }
        if (status) return nb::make_tuple(status, message, nb::none());
        auto positions = take_vec_n3<float>(std::move(surface->positions), surface->vertex_count);
        auto normals = take_vec_n3<float>(std::move(surface->normals), surface->vertex_count);
        auto indices = take_vec_n3<std::uint32_t>(std::move(surface->indices), surface->triangle_count);
        return nb::make_tuple(0, message, nb::make_tuple(positions, normals, indices));
    }, "code"_a.noconvert(), "cell"_a, "box"_a, "samples"_a.noconvert(), "walls"_a.noconvert(), "delta"_a.noconvert(),
       "phase"_a.noconvert(), "max_sample_points"_a.noconvert(), "max_vertices"_a.noconvert(),
       "max_triangles"_a.noconvert());
    module.def("threshold_batch", [](std::uint32_t code, const Input& ratios, const Output& out) {
        return call<Family::geometry>([&] {
            const auto calibration = g::calibration(topology(code));
            std::vector<double> local(ratios.size());
            for (std::size_t i = 0; i < local.size(); ++i)
                local[i] = g::level_set_threshold(calibration.level_set, ratios.data()[i]);
            fill(local, out);
        });
    }, "code"_a.noconvert(), "ratios"_a.noconvert(), "out"_a.noconvert());
    module.def("hydraulic_radius_batch", [](const Input& diameter, const Output& out) {
        return call<Family::geometry>([&] {
            std::vector<double> local(diameter.size());
            for (std::size_t i = 0; i < local.size(); ++i) local[i] = g::hydraulic_radius(diameter.data()[i]);
            fill(local, out);
        });
    }, "diameter"_a.noconvert(), "out"_a.noconvert());
    module.def("validate_standard_dimensions", [](const Input& cells, const Input& walls) {
        return call<Family::geometry>([&] {
            same_count(cells, walls);
            g::validate_standard_dimensions(view(cells), view(walls));
        });
    }, "cells"_a.noconvert(), "walls"_a.noconvert());
    module.def("standard_batch", [](const Index& index, std::uint32_t code, const Input& cells,
                                    const Input& walls, double conductivity,
                                    std::optional<double> chi, const Output& out) {
        return call<Family::geometry>([&] {
            same_count(cells, walls);
            fill_rows(g::standard_material_geometry_batch(index.value, model(index, code), view(cells),
                                                          view(walls), conductivity, chi), out);
        });
    }, "index"_a, "code"_a.noconvert(), "cells"_a.noconvert(), "walls"_a.noconvert(), "conductivity"_a,
       "chi"_a.none(), "out"_a.noconvert());
    module.def("chi_batch", [](std::uint32_t code, const Input& epsilon, std::optional<double> chi,
                               const Output& out) {
        return call<Family::geometry>([&] {
            const auto calibration = g::calibration(topology(code));
            fill(g::effective_chi(calibration.solid_tortuosity, view(epsilon), chi), out);
        });
    }, "code"_a.noconvert(), "epsilon"_a.noconvert(), "chi"_a.none(), "out"_a.noconvert());
    module.def("material_batch", [](std::uint32_t code, const Input& epsilon, double conductivity,
                                    std::optional<double> chi, const Output& out) {
        return call<Family::geometry>([&] {
            const auto calibration = g::calibration(topology(code));
            const auto values = view(epsilon);
            const auto effective = g::effective_chi(calibration.solid_tortuosity, values, chi);
            const auto solid = g::solid_conductivity(calibration.solid_tortuosity, values, conductivity, chi);
            std::vector<double> local;
            local.reserve(2 * effective.size());
            for (std::size_t i = 0; i < effective.size(); ++i) {
                local.push_back(effective[i]);
                local.push_back(solid[i]);
            }
            fill(local, out);
        });
    }, "code"_a.noconvert(), "epsilon"_a.noconvert(), "conductivity"_a, "chi"_a.none(), "out"_a.noconvert());
    module.def("lut_batch", [](std::uint32_t code, const Input& epsilon, const Input& area,
                               double conductivity, std::optional<double> chi, const Output& out) {
        return call<Family::geometry>([&] {
            const auto calibration = g::calibration(topology(code));
            same_count(epsilon, area);
            std::vector<double> local;
            local.reserve(7 * epsilon.size());
            for (std::size_t i = 0; i < epsilon.size(); ++i) {
                const auto value = g::lut_geometry(calibration.solid_tortuosity, epsilon.data()[i],
                                                   area.data()[i], conductivity, chi);
                const auto row = material_row(value.material);
                local.insert(local.end(), row.begin(), row.end());
                local.push_back(value.hydraulic_radius);
            }
            fill(local, out);
        });
    }, "code"_a.noconvert(), "epsilon"_a.noconvert(), "area"_a.noconvert(), "conductivity"_a, "chi"_a.none(),
       "out"_a.noconvert());
    module.def("standard_minimum", [](const Index& index, std::uint32_t code, const g::Bounds& cells,
                                      const g::Bounds& walls, const Output& out) {
        return call<Family::geometry>([&] {
            fill_minimum(g::minimum_solid_geometry(index.value, model(index, code), cells, walls), out);
        });
    }, "index"_a, "code"_a.noconvert(), "cells"_a, "walls"_a, "out"_a.noconvert());
    module.def("co2_batch", [](std::uint32_t code, const Input& cells, const Input& walls, double conductivity,
                               std::optional<double> chi, const Output& out) {
        return call<Family::geometry>([&] {
            same_count(cells, walls);
            const auto table = g::Co2GeometryTable::from_generated(topology(code));
            fill_rows(table.evaluate_batch(view(cells), view(walls), conductivity, chi), out);
        });
    }, "code"_a.noconvert(), "cells"_a.noconvert(), "walls"_a.noconvert(), "conductivity"_a, "chi"_a.none(),
       "out"_a.noconvert());
    module.def("co2_minimum", [](std::uint32_t code, const g::Bounds& cells, const g::Bounds& walls,
                                 std::optional<double> chi, const Output& out) {
        return call<Family::geometry>([&] {
            const auto table = g::Co2GeometryTable::from_generated(topology(code));
            fill_minimum(table.minimum_solid_geometry(cells, walls, chi), out);
        });
    }, "code"_a.noconvert(), "cells"_a, "walls"_a, "chi"_a.none(), "out"_a.noconvert());
}

void bind_sides(nb::module_& module) {
    module.def("eps_sides", [](const Input& phi, double lower, double upper, const Output& out) {
        return call<Family::geometry>([&] {
            const auto value = a::eps_sides(view(phi), {lower, upper});
            fill(std::array<double, 3>{value.a, value.b, value.total}, out);
        });
    }, "phi"_a.noconvert(), "lower"_a, "upper"_a, "out"_a.noconvert());
    for (const auto name : {"area_sides", "dh_sides"}) {
        const bool diameter = std::string(name) == "dh_sides";
        module.def(name, [diameter](const Phi& phi, double lower, double upper, double length, double n,
                                    double correction, std::int64_t method, const Output& out) {
            return call<Family::geometry>([&] {
                const bool mc = marching_cubes(method);
                const auto dimensions = shape(phi);
                const a::Levels levels{lower, upper};
                const ArrayView<const double> values{phi.data(), phi.size()};
                if (diameter) fill(a::dh_sides(values, dimensions, levels, length, n, correction, mc), out);
                else if (mc) fill(a::a0_sides_mc(values, dimensions, levels, length, n), out);
                else fill(a::a0_sides(values, dimensions, levels, length, n, correction), out);
            });
        }, "phi"_a.noconvert(), "lower"_a, "upper"_a, "length"_a, "n"_a, "correction"_a, "method"_a.noconvert(),
           "out"_a.noconvert());
    }
    module.def("dh_from_sides", [](double epsilon_a, double epsilon_b, double area_a, double area_b,
                                   const Output& out) {
        return call<Family::geometry>([&] { fill(a::dh_from_sides(epsilon_a, epsilon_b, area_a, area_b), out); });
    }, "epsilon_a"_a, "epsilon_b"_a, "area_a"_a, "area_b"_a, "out"_a.noconvert());
    module.def("wall_thickness", [](const Phi& phi, double lower, double upper, double length, double n,
                                    double correction) {
        return call<Family::geometry>([&] {
            return a::wall_thickness({phi.data(), phi.size()}, shape(phi), {lower, upper}, length, n, correction);
        });
    }, "phi"_a.noconvert(), "lower"_a, "upper"_a, "length"_a, "n"_a, "correction"_a);
    geometry_entry<double, double, double>(module, "wall_from_sides", a::wall_thickness_from_sides);
}

void bind_zones(nb::module_& module) {
    module.def("zone_ids", [](std::uint32_t kind, std::size_t nx, std::size_t ny, int axis, double domain,
                              const std::vector<zones::Bounds>& rows, const std::optional<Input>& dx,
                              const std::optional<Input>& dy, const Ids& out) {
        return call<Family::geometry>([&] {
            std::optional<zones::Values> widths_x, widths_y;
            if (dx) widths_x = values(*dx);
            if (dy) widths_y = values(*dy);
            fill(zones::assign(kind, nx, ny, axis, domain, rows, widths_x ? &*widths_x : nullptr,
                               widths_y ? &*widths_y : nullptr), out);
        });
    }, "kind"_a.noconvert(), "nx"_a.noconvert(), "ny"_a.noconvert(), "axis"_a.noconvert(), "domain"_a, "rows"_a, "dx"_a.noconvert().none(),
       "dy"_a.noconvert().none(), "out"_a.noconvert());
}

void bind_grid(nb::module_& module) {
    geometry_entry<const std::vector<double>&, double, double>(module, "grid_adaptive", grid::adaptive_grid);
    geometry_entry<double, const std::vector<double>&>(module, "grid_aligned_filter", grid::aligned_filter);
    module.def("grid_aligned", [](std::size_t count, const std::vector<double>& bounds, const Output& out) {
        return call<Family::geometry>([&] { fill(grid::aligned(count, bounds).widths, out); });
    }, "count"_a.noconvert(), "bounds"_a, "out"_a.noconvert());
    module.def("grid_breaks_2d", [](const std::vector<double>& lengths, const std::vector<PortValue>& values,
                                    std::size_t axis) {
        return call<Family::geometry>([&] { return grid::breaks_2d(lengths, ports(values), axis); });
    }, "lengths"_a, "ports"_a.noconvert(), "axis"_a.noconvert());
    module.def("grid_fixed_port", [](const grid::Values& lengths, const std::array<std::size_t, 3>& counts,
                                     const std::vector<PortValue>& values, const grid::PortSegments& cells,
                                     std::size_t max_cells) {
        return call<Family::geometry>([&] {
            return grid::fixed_port_grid(lengths, counts, ports(values), cells, max_cells);
        });
    }, "lengths"_a, "counts"_a.noconvert(), "ports"_a.noconvert(), "cells"_a.noconvert(), "max_cells"_a.noconvert());
    module.def("grid_suggest", [](const std::vector<double>& lengths, double diameter, std::size_t budget,
                                  const std::array<std::size_t, 3>& minimum) {
        return call<Family::geometry>([&] { return grid::suggest_grid(lengths, diameter, budget, minimum); });
    }, "lengths"_a, "diameter"_a, "budget"_a.noconvert(), "minimum"_a.noconvert());
    // The port direction is an integer label. The active flag stays a true Boolean value.
    module.def("grid_rectangles", [](const PortValue& value, double length) {
        return call<Family::geometry>([&] { return grid::rectangles(port(value), length); });
    }, "port"_a.noconvert(), "length"_a);
    module.def("grid_overlap", [](const Input& widths, double lower, double upper, bool staggered,
                                  const Output& out) {
        return call<Family::geometry>([&] {
            fill(grid::port_overlap(values(grid_input(widths)), lower, upper, staggered), out);
        });
    }, "widths"_a.noconvert(), "lower"_a, "upper"_a, "staggered"_a, "out"_a.noconvert());
    module.def("grid_fractions", [](const Input& widths, double lower, double upper, bool uniform,
                                    const Output& raw, const Output& profile) {
        return call<Family::geometry>([&] {
            const auto data = grid::port_fractions(values(grid_input(widths)), lower, upper, uniform);
            fill(data[0], raw);
            fill(data[1], profile);
        });
    }, "widths"_a.noconvert(), "lower"_a, "upper"_a, "uniform"_a, "raw"_a.noconvert(), "profile"_a.noconvert());
    module.def("grid_partial", [](const PortValue& value, const Input& cross1, const std::optional<Input>& cross2,
                                  std::size_t n_cross2, const Output& inlet, const Output& outlet) {
        return call<Family::geometry>([&] {
            std::optional<grid::Values> second;
            if (cross2) second = values(grid_input(*cross2));
            const auto data = grid::partial_masks(port(value), values(grid_input(cross1)), second ? &*second : nullptr,
                                                  n_cross2);
            if (data[0].size() != inlet.size() || data[1].size() != outlet.size())
                throw std::invalid_argument("partial mask cross2 extent is incorrect");
            fill(data[0], inlet);
            fill(data[1], outlet);
        });
    }, "port"_a.noconvert(), "cross1"_a.noconvert(), "cross2"_a.noconvert().none(), "n_cross2"_a.noconvert(),
       "inlet"_a.noconvert(), "outlet"_a.noconvert());
    for (const auto name : {"grid_continuous_centres", "grid_sigmoid_centres"}) {
        const bool sigmoid = std::string(name) == "grid_sigmoid_centres";
        module.def(name, [sigmoid](std::size_t count, double length, const std::optional<Input>& widths,
                                   const Output& out) {
            return call<Family::geometry>([&] {
                std::optional<grid::Values> local;
                if (widths) local = values(grid_input(*widths));
                const auto* selected = local ? &*local : nullptr;
                fill(sigmoid ? grid::sigmoid_centres(count, length, selected)
                             : grid::continuous_centres(count, length, selected), out);
            });
        }, "count"_a.noconvert(), "length"_a, "widths"_a.noconvert().none(), "out"_a.noconvert());
    }
}

void bind_fields(nb::module_& module) {
    nb::class_<f::XYFit>(module, "XYFit");
    module.def("xy_create", [](const Input& x, const Input& y, const Input& controls, int kx, int ky) {
        return call<Family::field>([&] {
            if (controls.size() != f::field_extent(x.size(), y.size()))
                throw std::invalid_argument("incorrect XY field control extent");
            return std::make_unique<f::XYFit>(x.data(), x.size(), y.data(), y.size(),
                                              controls.data(), controls.size(), kx, ky);
        });
    }, "x"_a.noconvert(), "y"_a.noconvert(), "controls"_a.noconvert(), "kx"_a.noconvert(), "ky"_a.noconvert());
    module.def("xy_sample", [](const f::XYFit& fit, const Input& controls, const Input& x, const Input& y,
                               double lower, double upper, const Output& out) {
        return call<Family::field>([&] {
            fill(fit.sample(controls.data(), controls.size(), x.data(), x.size(), y.data(), y.size(),
                            lower, upper), out);
        });
    }, "fit"_a, "controls"_a.noconvert(), "x"_a.noconvert(), "y"_a.noconvert(), "lower"_a, "upper"_a,
       "out"_a.noconvert());
    module.def("tensor_sample", [](const std::vector<Input>& axes, const Input& controls, int order,
                                   const std::vector<Input>& points, double lower, double upper,
                                   const Output& out) {
        return call<Family::field>([&] {
            if ((axes.size() != 2 && axes.size() != 3) || points.size() != axes.size())
                throw std::invalid_argument("invalid tensor field dimension");
            std::vector<std::size_t> counts, samples;
            std::vector<const double*> axis_data, point_data;
            std::size_t extent = 1;
            for (std::size_t i = 0; i < axes.size(); ++i) {
                counts.push_back(axes[i].size());
                samples.push_back(points[i].size());
                axis_data.push_back(axes[i].data());
                point_data.push_back(points[i].data());
                extent = f::field_extent(extent, axes[i].size());
            }
            if (controls.size() != extent) throw std::invalid_argument("incorrect tensor field control extent");
            fill(f::sample_tensor(axes.size(), counts.data(), axis_data.data(), controls.data(), controls.size(),
                                  order, samples.data(), point_data.data(), lower, upper), out);
        });
    }, "axes"_a.noconvert(), "controls"_a.noconvert(), "order"_a.noconvert(), "points"_a.noconvert(), "lower"_a, "upper"_a,
       "out"_a.noconvert());
    module.def("sigmoid_values", [](const Input& x, double center, double width, const Output& out) {
        return call<Family::field>([&] {
            auto result = f::sigmoid_values(field_input(x).data(), x.size(), center, width);
            fill(result.values, out);
            return std::move(result.exp_overflow);
        });
    }, "x"_a.noconvert(), "center"_a, "width"_a, "out"_a.noconvert());
    module.def("sigmoid_blend", [](const Input& x, const std::vector<double>& boundaries, const Input& layers,
                                   double width, const Output& out) {
        return call<Family::field>([&] {
            if (layers.ndim() != 2 || layers.shape(1) != x.size() || layers.shape(0) != boundaries.size() + 1)
                throw std::invalid_argument("incorrect sigmoid layer buffer");
            field_input(x);
            field_input(layers);
            auto result = f::sigmoid_blend(x.data(), x.size(), boundaries.data(), boundaries.size(),
                                           layers.data(), layers.shape(0), width);
            fill(result.values, out);
            return std::move(result.exp_overflow);
        });
    }, "x"_a.noconvert(), "boundaries"_a, "layers"_a.noconvert(), "width"_a, "out"_a.noconvert());
    module.def("sigmoid_field", [](const Input& x, const Input& y, const std::vector<double>& inlet,
                                   const std::vector<double>& outlet, double uniform,
                                   const std::vector<double>& boundaries, double width_x, double width_y,
                                   const Output& out) {
        return call<Family::field>([&] {
            if (inlet.size() != 9 || outlet.size() != 9 || boundaries.size() != 6)
                throw std::invalid_argument("incorrect sigmoid control counts");
            if (x.size() != y.size()) throw std::invalid_argument("sigmoid coordinate counts differ");
            field_input(x);
            field_input(y);
            std::array<double, 9> inlet_values{}, outlet_values{};
            std::array<double, 6> bounds{};
            std::copy(inlet.begin(), inlet.end(), inlet_values.begin());
            std::copy(outlet.begin(), outlet.end(), outlet_values.begin());
            std::copy(boundaries.begin(), boundaries.end(), bounds.begin());
            auto result = f::sigmoid_field(x.data(), y.data(), x.size(), inlet_values, outlet_values, uniform,
                                           bounds, width_x, width_y);
            fill(result.values, out);
            return std::move(result.exp_overflow);
        });
    }, "x"_a.noconvert(), "y"_a.noconvert(), "inlet"_a, "outlet"_a, "uniform"_a, "boundaries"_a,
       "width_x"_a, "width_y"_a, "out"_a.noconvert());
    module.def("clip", [](const Input& x, double lower, double upper, const Output& out) {
        return call<Family::field>([&] {
            fill(f::clip_values(field_input(x).data(), x.size(), lower, upper).values, out);
        });
    }, "x"_a.noconvert(), "lower"_a, "upper"_a, "out"_a.noconvert());
}

void bind_geometry(nb::module_& module) {
    module.attr("INTERFACE_VERSION") = 5;
    module.attr("BUILD_ID") = TPMSHX_BINDING_BUILD_ID;
    bind_cells(module);
    bind_sides(module);
    bind_zones(module);
    bind_grid(module);
    bind_fields(module);
}
}  // namespace tpmshx::bindings

NB_MODULE(_tm1_geometry, module) {
    nanobind::set_leak_warnings(false);
    tpmshx::bindings::bind_geometry(module);
}
