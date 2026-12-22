#include "common/arrays.hpp"
#include "common/result_call.hpp"
#include "../solver/stage/stage_capture_2d.hpp"
#include "tpmshx/port_check.hpp"
#include <nanobind/stl/array.h>
#include <nanobind/stl/vector.h>

namespace tpmshx::bindings {
namespace {
using namespace nb::literals;

struct Views {
    std::vector<View> storage;
    std::vector<result::RawArray> raw;
    explicit Views(const std::vector<Input>& inputs) {
        for (const auto& a : inputs) storage.emplace_back(a);
        for (const auto& v : storage) raw.push_back(v.raw());
    }
};

template<class T, size_t N> nb::tuple values(const T (&source)[N]) {
    return nb::tuple(nb::cast(std::vector<T>(source, source + N)));
}

nb::tuple ports(const std::vector<Input>& mass, nb::int_ direction, const std::array<Input, 2>& masks) {
    if (PyBool_Check(direction.ptr())) throw nb::type_error("native numeric input does not accept bool");
    const auto dir = nb::cast<uint32_t>(direction, false);
    const Views faces(mass);
    const View inlet(masks[0]), outlet(masks[1]);
    const result::RawArray openings[]{inlet.raw(), outlet.raw()};
    uint32_t complete{};
    result::Diagnostics d{};
    Status status;
    char error[4096]{};
    {
        nb::gil_scoped_release release;
        status.code = port_check::query(faces.raw.data(), faces.raw.size(), dir, openings,
            &complete, &d, error, sizeof(error));
    }
    status.cause = d.python_cause;
    status.error_number = d.error_number;
    status.message = error;
    return outcome(nb::bool_(complete != 0), status, d);
}

nb::tuple zones(const std::array<Input, 2>& widths, const std::array<Input, 3>& fields,
    const Labels& labels, nb::int_ zone_count, double length, double height, const Input& x, const Input& y) {
    if (PyBool_Check(zone_count.ptr())) throw nb::type_error("native numeric input does not accept bool");
    const size_t count = nb::cast<size_t>(zone_count, false);
    const View wx(widths[0]), wy(widths[1]), ta(fields[0]), tb(fields[1]), ts(fields[2]);
    const result::RawArray raw_widths[]{wx.raw(), wy.raw()}, raw_fields[]{ta.raw(), tb.raw(), ts.raw()};
    const auto shape = dimensions(labels);
    const result::RawLabels raw_labels{labels.data(), shape.size(), shape.data()};
    std::vector<tpmshx_result_zone_temperatures_v1> rows(count);
    std::vector<double> xp(x.size()), yp(y.size());
    result::Diagnostics d{};
    Status status;
    char error[4096]{};
    {
        nb::gil_scoped_release release;
        status.code = stages::plane_zone_temperatures(raw_widths, &raw_labels, raw_fields, count, rows.data(),
            length, height, x.data(), xp.size(), xp.data(), y.data(), yp.size(), yp.data(), &d, error, sizeof(error));
    }
    status.cause = d.python_cause;
    status.error_number = d.error_number;
    status.message = error;
    nb::list stats;
    if (!status.code)
        for (const auto& row : rows) stats.append(nb::make_tuple(row.cells, values(row.mean),
            values(row.deviation), values(row.minimum), values(row.maximum)));
    return outcome(nb::make_tuple(stats, xp, yp), status, d);
}

bool mesh(const std::array<Input, 2>& widths, const std::array<Input, 2>& edges,
    const std::array<double, 4>& geometry, const std::vector<Input>& fields, const std::vector<Input>& sides) {
    if ((!fields.empty() && fields.size() != 3) || (!sides.empty() && sides.size() != 2)) return false;
    const Views w({widths[0], widths[1]}), e({edges[0], edges[1]}), f(fields), s(sides);
    tpmshx_stage_mesh_v1 m{};
    m.dimension = 2;
    std::copy(w.raw.begin(), w.raw.end(), m.widths);
    std::copy(e.raw.begin(), e.raw.end(), m.edges);
    std::copy(f.raw.begin(), f.raw.end(), m.fields);
    std::copy(s.raw.begin(), s.raw.end(), m.side_geometry);
    m.area_density = geometry[0];
    m.hydraulic_diameter = geometry[1];
    m.porosity = geometry[2];
    m.split_a = geometry[3];
    nb::gil_scoped_release release;
    return stages::prepare_solver_mesh(m);
}
}  // namespace

void bind_plane_queries(nb::module_& module) {
    using namespace nb::literals;
    module.def("ports_complete", &ports, "mass"_a.noconvert(), "direction"_a.noconvert(), "masks"_a.noconvert());
    module.def("plane_zones", &zones, "widths"_a.noconvert(), "fields"_a.noconvert(), "labels"_a.noconvert(),
        "count"_a.noconvert(), "length"_a.noconvert(), "height"_a.noconvert(), "x"_a.noconvert(), "y"_a.noconvert());
    module.def("check_plane_mesh", &mesh, "widths"_a.noconvert(), "edges"_a.noconvert(),
        "geometry"_a.noconvert(), "fields"_a.noconvert(), "sides"_a.noconvert());
    module.def("plane_port_windows_fit", &stages::plane_port_windows_fit, "cross"_a.noconvert(),
        "inlet_center"_a.noconvert(), "inlet_width"_a.noconvert(), "outlet_center"_a.noconvert(), "outlet_width"_a.noconvert());
}
}  // namespace tpmshx::bindings
