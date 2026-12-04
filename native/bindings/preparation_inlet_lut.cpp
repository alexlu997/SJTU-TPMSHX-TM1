#include "preparation_common.hpp"
#include "../preprocess/sigmoid_preparation.hpp"

#include <algorithm>
#include <array>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace tpmshx::bindings {
namespace {
using namespace nb::literals;

prep::PreparationInletKey unpack_inlet_key(nb::handle obj) {
    auto row = nb::cast<nb::tuple>(obj, false);
    if (row.size() != 9) throw nb::value_error("inlet key requires 9 fields");
    prep::PreparationInletKey key{};
    key.geometry = {
        static_cast<tpmshx::Topology>(strict_number<std::uint32_t>(row[0])),
        strict_number<double>(row[1]),
        strict_number<double>(row[2]),
    };
    key.fluid = static_cast<tpmshx::Fluid>(strict_number<std::uint32_t>(row[3]));
    key.velocity_m_s = strict_number<double>(row[4]);
    key.temperature_K = strict_number<double>(row[5]);
    key.pressure_Pa = strict_number<double>(row[6]);
    if (!row[7].is_none()) key.sco2_nu = unpack_sco2_nu(row[7]);
    key.co2_geometry = strict_bool(row[8]);
    return key;
}

class SigmoidTable {
public:
    SigmoidTable(std::uint32_t topology, std::size_t resolution, prep::TableValue value)
        : topology_(topology), resolution_(resolution), value_(std::move(value)) {}

    bool closed() const { return !value_; }
    void close() { value_.reset(); }

    const prep::CachedTable& require() const {
        if (!value_) throw nb::value_error("sigmoid table is closed");
        return *value_;
    }

    prep::TableValue share_value() const {
        if (!value_) throw nb::value_error("sigmoid table is closed");
        return value_;
    }

    std::uint32_t topology() const {
        (void)require();
        return topology_;
    }

    std::size_t resolution() const {
        (void)require();
        return resolution_;
    }

    std::pair<std::uint32_t, std::uint32_t> fast_flags() const {
        const auto& lut = require().lut;
        return {lut.porosity_fast, lut.area_fast};
    }

    std::pair<std::size_t, std::size_t> shape() const {
        const auto& lut = require().lut;
        return {lut.cell_mm.size(), lut.wall_mm.size()};
    }

    void fill_axis(nb::handle index_obj, nb::handle descending_obj, nb::handle out_obj) const {
        const auto index = strict_number<std::size_t>(index_obj);
        if (index > 1) throw nb::value_error("sigmoid axis index must be 0 or 1");
        const bool descending = strict_bool(descending_obj);
        const auto out = DoubleWriteView::from(out_obj, "out");
        const auto& lut = require().lut;
        const auto& src = index == 0 ? lut.cell_mm : lut.wall_mm;
        if (out.size != src.size()) throw nb::value_error("sigmoid axis output extent is incorrect");
        if (descending) std::reverse_copy(src.begin(), src.end(), out.data);
        else std::copy(src.begin(), src.end(), out.data);
    }

    void fill_arrays(nb::handle out_porosity_obj, nb::handle out_area_obj) const {
        const auto out_p = DoubleWriteView::from(out_porosity_obj, "out_porosity");
        const auto out_a = DoubleWriteView::from(out_area_obj, "out_area");
        const auto& lut = require().lut;
        if (out_p.size != lut.porosity.size() || out_a.size != lut.area_density.size())
            throw nb::value_error("sigmoid array output extents are incorrect");
        if (buffers_overlap(out_p, out_a))
            throw nb::value_error("output buffer overlaps another operand");
        if (!lut.porosity.empty()) std::copy(lut.porosity.begin(), lut.porosity.end(), out_p.data);
        if (!lut.area_density.empty()) std::copy(lut.area_density.begin(), lut.area_density.end(), out_a.data);
    }

    nb::tuple file_field(nb::handle index_obj) const {
        const auto index = strict_number<std::size_t>(index_obj);
        if (index > 1) throw nb::value_error("sigmoid file field index must be 0 or 1");
        const auto& field = require().file_fields[index];
        return nb::make_tuple(field.dtype, nb::bytes(reinterpret_cast<const char*>(field.bytes.data()), field.bytes.size()));
    }

    nb::tuple sample(nb::handle x_obj, nb::handle y_obj, nb::handle out_eps_obj, nb::handle out_area_obj) const {
        const auto held = value_;
        if (!held) throw nb::value_error("sigmoid table is closed");
        const auto x = DoubleReadView::from(x_obj, "x");
        const auto y = DoubleReadView::from(y_obj, "y");
        const auto out_eps = DoubleWriteView::from(out_eps_obj, "out_epsilon");
        const auto out_area = DoubleWriteView::from(out_area_obj, "out_area");
        int status = 0;
        std::string message;
        {
            nb::gil_scoped_release release;
            try {
                if (x.size != out_eps.size || x.size != out_area.size)
                    throw std::invalid_argument("incorrect sigmoid query extent");
                reject_output_overlap(out_eps, out_area, x, y);
                reject_output_overlap(out_area, x, y);
                const auto& lut = held->lut;
                const auto sampled = prep::sample_sigmoid_table(
                    {lut.cell_mm.data(), lut.cell_mm.size()},
                    {lut.wall_mm.data(), lut.wall_mm.size()},
                    {lut.porosity.data(), lut.porosity.size()},
                    {lut.area_density.data(), lut.area_density.size()},
                    lut.porosity_fast, lut.area_fast, x.view(), y.view());
                if (x.size) {
                    std::copy(sampled[0].begin(), sampled[0].end(), out_eps.data);
                    std::copy(sampled[1].begin(), sampled[1].end(), out_area.data);
                }
            } catch (const std::invalid_argument& error) {
                status = 1;
                message = error.what();
            } catch (const std::bad_alloc&) {
                status = 2;
                message = "preparation allocation failed";
            } catch (const std::exception& error) {
                status = 3;
                message = error.what();
            }
        }
        return nb::make_tuple(status, message, nb::none());
    }

private:
    std::uint32_t topology_ = 0;
    std::size_t resolution_ = 0;
    prep::TableValue value_;
};
}  // namespace

prep::TableValue extract_sigmoid_table(nb::handle obj, std::uint32_t& topology, std::size_t& resolution) {
    const auto& table = nb::cast<const SigmoidTable&>(obj, false);
    auto value = table.share_value();
    topology = table.topology();
    resolution = table.resolution();
    return value;
}

void bind_preparation_inlet_lut(nb::module_& module) {
    module.def("query_inlet_properties", [](nb::handle key_obj, nb::handle diameter_obj,
                                            nb::handle epsilon_a_obj, nb::handle exact_co2_obj,
                                            nb::handle callbacks_obj) {
        prep::InletPropertyQuery request;
        request.inlet = unpack_inlet_key(key_obj);
        request.hydraulic_diameter_m = strict_number<double>(diameter_obj);
        request.epsilon_a = strict_number<double>(epsilon_a_obj);
        request.exact_co2_drag = strict_bool(exact_co2_obj);
        auto host = unpack_callbacks(callbacks_obj);
        const auto sink = host.sink();
        std::optional<prep::InletQueryResult> result;
        std::string message;
        PreparationFailureInfo failure;
        const int status = run_preparation_guarded(host, failure, message, [&] {
            result.emplace(prep::query_inlet_properties(request, sink));
        });
        if (status) return nb::make_tuple(status, message, pack_preparation_failure(failure), nb::none());
        return nb::make_tuple(0, message, nb::none(), nb::cast(std::move(*result)));
    }, "key"_a, "hydraulic_diameter_m"_a, "epsilon_a"_a, "exact_co2_drag"_a, "callbacks"_a.none());

    module.def("query_cached_inlet", [](nb::handle key_obj, nb::handle callbacks_obj) {
        const auto key = unpack_inlet_key(key_obj);
        auto host = unpack_callbacks(callbacks_obj);
        const auto sink = host.sink();
        std::optional<prep::PreparationInletCache> cached;
        std::string message;
        PreparationFailureInfo failure;
        const int status = run_preparation_guarded(host, failure, message, [&] {
            cached.emplace(prep::query_cached_inlet(key, sink));
        });
        if (status) return nb::make_tuple(status, message, pack_preparation_failure(failure), nb::none());
        const auto& g = cached->geometry;
        const auto& q = cached->properties;
        const auto geom = nb::make_tuple(g.epsilon, g.epsilon_a, g.epsilon_b,
                                         g.area_density, g.hydraulic_diameter);
        const std::array<double, 12> row{q.rho, q.mu, q.k_f, q.cp, q.pr, q.re, q.nu,
            q.permeability_m2, q.forchheimer_per_m, q.pressure_gradient_Pa_m,
            q.surface_transfer_W_m2K, q.fluid_conductivity_W_mK};
        nb::list ranges;
        for (const auto& r : cached->evidence.ranges)
            ranges.append(nb::make_tuple(pack_range(r), r.bounds_list));
        nb::list warnings;
        for (const auto& w : cached->evidence.warnings)
            warnings.append(nb::cast(w));
        return nb::make_tuple(0, message, nb::none(),
                              nb::make_tuple(geom, nb::cast(row), nb::tuple(ranges), nb::tuple(warnings)));
    }, "key"_a, "callbacks"_a.none());

    nb::class_<SigmoidTable>(module, "SigmoidTable")
        .def_prop_ro("closed", &SigmoidTable::closed)
        .def_prop_ro("topology", &SigmoidTable::topology)
        .def_prop_ro("resolution", &SigmoidTable::resolution)
        .def_prop_ro("fast_flags", &SigmoidTable::fast_flags)
        .def_prop_ro("shape", &SigmoidTable::shape)
        .def("close", &SigmoidTable::close)
        .def("fill_axis", &SigmoidTable::fill_axis, "index"_a, "descending"_a, "out"_a)
        .def("fill_arrays", &SigmoidTable::fill_arrays, "out_porosity"_a, "out_area"_a)
        .def("file_field", &SigmoidTable::file_field, "index"_a)
        .def("sample", &SigmoidTable::sample, "x"_a, "y"_a, "out_epsilon"_a, "out_area"_a);

    module.def("sigmoid_table", [](nb::handle op_obj, nb::handle topology_obj, nb::handle resolution_obj,
                                   nb::handle cell_obj, nb::handle wall_obj,
                                   nb::handle porosity_obj, nb::handle area_obj,
                                   nb::handle porosity_fast_obj, nb::handle area_fast_obj,
                                   nb::handle file_fields_obj) {
        const auto op = strict_number<std::uint32_t>(op_obj);
        const auto topology = strict_number<std::uint32_t>(topology_obj);
        const auto resolution = strict_number<std::size_t>(resolution_obj);
        const auto cell = DoubleReadView::from(cell_obj, "cell_mm");
        const auto wall = DoubleReadView::from(wall_obj, "wall_mm");
        const auto porosity = DoubleReadView::optional(porosity_obj, "porosity");
        const auto area = DoubleReadView::optional(area_obj, "area_density");
        const auto porosity_fast = strict_number<std::uint32_t>(porosity_fast_obj);
        const auto area_fast = strict_number<std::uint32_t>(area_fast_obj);
        std::optional<prep::TableFileFields> files;
        if (!file_fields_obj.is_none()) {
            auto seq = nb::cast<nb::tuple>(file_fields_obj, false);
            if (seq.size() != 2) throw nb::value_error("file_fields requires 2 entries");
            files.emplace();
            for (std::size_t i = 0; i < 2; ++i) {
                auto pair = nb::cast<nb::tuple>(seq[i], false);
                if (pair.size() != 2) throw nb::value_error("file field entry requires (dtype, bytes)");
                (*files)[i].dtype = nb::cast<std::string>(pair[0], false);
                auto raw = nb::cast<nb::bytes>(pair[1], false);
                if (raw.size()) {
                    const auto* ptr = reinterpret_cast<const unsigned char*>(raw.c_str());
                    (*files)[i].bytes.assign(ptr, ptr + raw.size());
                }
            }
        }
        prep::TableValue result;
        int status = 0;
        std::string message;
        {
            nb::gil_scoped_release release;
            try {
                result = prep::sigmoid_table(
                    static_cast<prep::LutOperation>(op),
                    static_cast<tpmshx::Topology>(topology),
                    resolution, cell.view(), wall.view(),
                    porosity.view(), area.view(),
                    porosity_fast, area_fast,
                    files ? &*files : nullptr);
            } catch (const std::invalid_argument& error) {
                status = 1;
                message = error.what();
            } catch (const std::bad_alloc&) {
                status = 2;
                message = "preparation allocation failed";
            } catch (const std::exception& error) {
                status = 3;
                message = error.what();
            }
        }
        if (status) return nb::make_tuple(status, message, nb::none());
        if (!result) return nb::make_tuple(0, message, nb::none());
        return nb::make_tuple(0, message, nb::cast(std::make_unique<SigmoidTable>(topology, resolution, std::move(result))));
    }, "operation"_a, "topology"_a, "resolution"_a, "cell_mm"_a, "wall_mm"_a,
       "porosity"_a.none(), "area_density"_a.none(), "porosity_fast"_a, "area_fast"_a,
       "file_fields"_a.none());

    module.def("sigmoid_sample", [](nb::handle cell_obj, nb::handle wall_obj,
                                    nb::handle porosity_obj, nb::handle area_obj,
                                    nb::handle porosity_fast_obj, nb::handle area_fast_obj,
                                    nb::handle x_obj, nb::handle y_obj,
                                    nb::handle out_eps_obj, nb::handle out_area_obj) {
        const auto cell = DoubleReadView::from(cell_obj, "cell_mm");
        const auto wall = DoubleReadView::from(wall_obj, "wall_mm");
        const auto porosity = DoubleReadView::from(porosity_obj, "porosity");
        const auto area = DoubleReadView::from(area_obj, "area_density");
        const auto porosity_fast = strict_number<std::uint32_t>(porosity_fast_obj);
        const auto area_fast = strict_number<std::uint32_t>(area_fast_obj);
        const auto x = DoubleReadView::from(x_obj, "x");
        const auto y = DoubleReadView::from(y_obj, "y");
        const auto out_eps = DoubleWriteView::from(out_eps_obj, "out_epsilon");
        const auto out_area = DoubleWriteView::from(out_area_obj, "out_area");
        int status = 0;
        std::string message;
        {
            nb::gil_scoped_release release;
            try {
                if (x.size != out_eps.size || x.size != out_area.size)
                    throw std::invalid_argument("incorrect sigmoid query extent");
                reject_output_overlap(out_eps, out_area, cell, wall, porosity, area, x, y);
                reject_output_overlap(out_area, cell, wall, porosity, area, x, y);
                const auto sampled = prep::sample_sigmoid_table(
                    cell.view(), wall.view(), porosity.view(), area.view(),
                    porosity_fast, area_fast, x.view(), y.view());
                if (x.size) {
                    std::copy(sampled[0].begin(), sampled[0].end(), out_eps.data);
                    std::copy(sampled[1].begin(), sampled[1].end(), out_area.data);
                }
            } catch (const std::invalid_argument& error) {
                status = 1;
                message = error.what();
            } catch (const std::bad_alloc&) {
                status = 2;
                message = "preparation allocation failed";
            } catch (const std::exception& error) {
                status = 3;
                message = error.what();
            }
        }
        return nb::make_tuple(status, message, nb::none());
    }, "cell_mm"_a, "wall_mm"_a, "porosity"_a, "area_density"_a,
       "porosity_fast"_a, "area_fast"_a, "x"_a, "y"_a, "out_epsilon"_a, "out_area"_a);
}

}  // namespace tpmshx::bindings
