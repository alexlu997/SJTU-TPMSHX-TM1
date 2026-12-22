#include "preparation_common.hpp"
#include "../preprocess/sigmoid_preparation.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace tpmshx::bindings {
namespace {
using namespace nb::literals;

nb::dict as_dict(nb::handle obj, const char* label) {
    if (!nb::isinstance<nb::dict>(obj))
        throw nb::type_error((std::string(label) + " must be a dict").c_str());
    return nb::borrow<nb::dict>(obj);
}

nb::object req_key(const nb::dict& d, const char* key) {
    if (!d.contains(key))
        throw nb::value_error((std::string("missing preparation field: ") + key).c_str());
    return d[key];
}

nb::object opt_key(const nb::dict& d, const char* key) {
    return d.contains(key) ? nb::object(d[key]) : nb::none();
}

bool opt_bool(const nb::dict& d, const char* key, bool fallback = false) {
    const auto v = opt_key(d, key);
    return v.is_none() ? fallback : strict_bool(v);
}

prep::PreparationOptions unpack_options(nb::handle obj) {
    if (obj.is_none()) return {};
    const auto d = as_dict(obj, "options");
    const auto chi_tag = strict_number<std::uint32_t>(req_key(d, "chi_tag"));
    if (chi_tag > 2) throw nb::value_error("invalid chi selection tag");
    const bool allow = strict_bool(req_key(d, "allow_extrapolation"));
    const double chi = strict_number<double>(req_key(d, "chi"));
    return {
        chi_tag == 1 ? std::optional<double>(chi) : std::nullopt,
        allow,
        chi_tag == 2,
        opt_bool(d, "per_cell_hx_transfer"),
        opt_bool(d, "allow_nonuniform_cell_length"),
        opt_bool(d, "allow_coupled_lt_sensitivity"),
    };
}

std::optional<std::array<double, 2>> unpack_targets(nb::handle obj) {
    if (obj.is_none()) return std::nullopt;
    auto row = nb::cast<nb::tuple>(obj, false);
    if (row.size() != 2) throw nb::value_error("explicit targets require 2 values");
    return std::array<double, 2>{strict_number<double>(row[0]), strict_number<double>(row[1])};
}

prep::PortInput2D unpack_port_2d(nb::handle obj) {
    const auto d = as_dict(obj, "2D port");
    return {
        strict_number<std::int32_t>(req_key(d, "direction")),
        strict_number<double>(req_key(d, "in_ctr")),
        strict_number<double>(req_key(d, "in_w")),
        strict_number<double>(req_key(d, "out_ctr")),
        strict_number<double>(req_key(d, "out_w")),
        strict_bool(req_key(d, "uniform_inlet_2d")),
    };
}

prep::InletInput2D unpack_inlet_2d(nb::handle obj) {
    const auto d = as_dict(obj, "2D inlet");
    std::optional<double> mass;
    if (const auto m = opt_key(d, "mass_flow_kg_s"); !m.is_none()) mass = strict_number<double>(m);
    return {
        static_cast<tpmshx::Fluid>(strict_number<std::uint32_t>(req_key(d, "fluid"))),
        strict_number<double>(req_key(d, "u_mps")),
        strict_number<double>(req_key(d, "T_in_K")),
        strict_number<double>(req_key(d, "P_in_Pa")),
        unpack_port_2d(req_key(d, "port")),
        mass,
    };
}

prep::CaseInput2D unpack_case_input_2d(nb::handle obj) {
    const auto d = as_dict(obj, "2D case input");
    prep::CaseInput2D out{};
    out.grid = {
        strict_number<double>(req_key(d, "L_dom_m")),
        strict_number<double>(req_key(d, "H_dom_m")),
        strict_number<std::size_t>(req_key(d, "Nx")),
        strict_number<std::size_t>(req_key(d, "Ny")),
        strict_bool(req_key(d, "port_wall_refine")),
    };
    out.geometry = {
        static_cast<tpmshx::Topology>(strict_number<std::uint32_t>(req_key(d, "topology"))),
        strict_number<double>(req_key(d, "L_cell_mm")),
        strict_number<double>(req_key(d, "t_wall_mm")),
        strict_number<double>(req_key(d, "k_s_W_mK")),
        strict_number<double>(req_key(d, "delta_levelset")),
    };
    auto sides = nb::cast<nb::tuple>(req_key(d, "sides"), false);
    if (sides.size() != 2) throw nb::value_error("2D case input requires 2 sides");
    out.sides = {unpack_inlet_2d(sides[0]), unpack_inlet_2d(sides[1])};
    if (const auto lz = opt_key(d, "physical_depth_m"); !lz.is_none())
        out.physical_depth_m = strict_number<double>(lz);
    out.geometry_mode = strict_number<std::uint32_t>(req_key(d, "geometry_mode"));
    out.df_mode = strict_number<std::uint32_t>(req_key(d, "df_mode"));
    out.sco2_nu = unpack_sco2_nu(req_key(d, "sco2_nu"));
    return out;
}

template<class Controls>
void unpack_continuous_common(const nb::dict& d, Controls& out) {
    out.nx = strict_number<std::size_t>(req_key(d, "nx"));
    out.ny = strict_number<std::size_t>(req_key(d, "ny"));
    out.order = strict_number<std::uint32_t>(req_key(d, "order"));
    out.symmetric_y = strict_bool(req_key(d, "symmetric_y"));
    auto lb = nb::cast<nb::tuple>(req_key(d, "cell_bounds_mm"), false);
    auto tb = nb::cast<nb::tuple>(req_key(d, "wall_bounds_mm"), false);
    if (lb.size() != 2 || tb.size() != 2) throw nb::value_error("continuous bounds require 2 values");
    out.cell_bounds_mm = {strict_number<double>(lb[0]), strict_number<double>(lb[1])};
    out.wall_bounds_mm = {strict_number<double>(tb[0]), strict_number<double>(tb[1])};
    auto decision = DoubleReadView::from(req_key(d, "decision_mm"), "decision_mm");
    if (decision.size) out.decision_mm.assign(decision.data, decision.data + decision.size);
}

prep::ContinuousControls2D unpack_continuous_2d(nb::handle obj) {
    prep::ContinuousControls2D out{};
    unpack_continuous_common(as_dict(obj, "2D continuous controls"), out);
    return out;
}

prep::ContinuousControls3D unpack_continuous_3d(nb::handle obj) {
    const auto d = as_dict(obj, "3D continuous controls");
    prep::ContinuousControls3D out{};
    unpack_continuous_common(d, out);
    if (const auto nz = opt_key(d, "nz"); !nz.is_none()) out.nz = strict_number<std::size_t>(nz);
    return out;
}

prep::ZonedFlowRequest2D unpack_zoned_2d(nb::handle base_obj, nb::handle targets_obj, nb::handle payload_obj) {
    const auto p = as_dict(payload_obj, "2D zoned payload");
    prep::ZonedFlowRequest2D out;
    out.input.input = unpack_case_input_2d(base_obj);
    out.input.input.offset_scope = true;
    out.explicit_targets = unpack_targets(targets_obj);
    out.input.kind = strict_number<std::uint32_t>(req_key(p, "kind"));
    out.input.axis = strict_number<std::uint32_t>(req_key(p, "axis"));
    auto regions = nb::cast<nb::tuple>(req_key(p, "regions"), false);
    out.input.regions.reserve(regions.size());
    for (nb::handle item : regions) {
        const auto r = as_dict(item, "zone region");
        prep::ZoneRegion2D zone;
        zone.name = nb::cast<std::string>(req_key(r, "name"), false);
        auto b = nb::cast<nb::tuple>(req_key(r, "bounds"), false);
        if (b.size() != 4) throw nb::value_error("zone bounds require 4 values");
        for (std::size_t j = 0; j < 4; ++j) zone.bounds[j] = strict_number<double>(b[j]);
        zone.cell_length_mm = strict_number<double>(req_key(r, "cell_length_mm"));
        zone.wall_thickness_mm = strict_number<double>(req_key(r, "wall_thickness_mm"));
        out.input.regions.push_back(std::move(zone));
    }
    const auto model = as_dict(req_key(p, "model"), "spatial model");
    out.input.spatial_model = prep::SpatialModel2D{
        strict_number<double>(req_key(model, "k_s")),
        strict_bool(req_key(model, "allow_extrapolation")),
        strict_bool(req_key(model, "load_default_lut")),
    };
    return out;
}

prep::SigmoidInput2D unpack_sigmoid_input_2d(const nb::dict& payload) {
    const auto c = as_dict(req_key(payload, "controls"), "sigmoid controls");
    prep::SigmoidInput2D out;
    auto decision = DoubleReadView::from(req_key(c, "decision_mm"), "decision_mm");
    if (decision.size) out.controls.decision_mm.assign(decision.data, decision.data + decision.size);
    out.controls.inlet_transition = strict_number<double>(req_key(c, "inlet_transition"));
    out.controls.outlet_transition = strict_number<double>(req_key(c, "outlet_transition"));
    if (const auto lut_obj = opt_key(payload, "lut"); !lut_obj.is_none()) {
        const auto lut = as_dict(lut_obj, "sigmoid LUT");
        auto cell = DoubleReadView::optional(opt_key(lut, "cell_mm"), "cell_mm");
        auto wall = DoubleReadView::optional(opt_key(lut, "wall_mm"), "wall_mm");
        auto por = DoubleReadView::optional(opt_key(lut, "porosity"), "porosity");
        auto area = DoubleReadView::optional(opt_key(lut, "area_density"), "area_density");
        if (cell.size) out.lut.cell_mm.assign(cell.data, cell.data + cell.size);
        if (wall.size) out.lut.wall_mm.assign(wall.data, wall.data + wall.size);
        if (por.size) out.lut.porosity.assign(por.data, por.data + por.size);
        if (area.size) out.lut.area_density.assign(area.data, area.data + area.size);
        out.lut.porosity_fast = strict_number<std::uint32_t>(req_key(lut, "porosity_fast"));
        out.lut.area_fast = strict_number<std::uint32_t>(req_key(lut, "area_fast"));
    }
    return out;
}

tpmshx::grid::Port unpack_port_3d(nb::handle obj) {
    const auto d = as_dict(obj, "3D port");
    tpmshx::grid::Port port{strict_number<std::int32_t>(req_key(d, "direction")),
                            strict_bool(req_key(d, "active")), {}};
    auto ends = nb::cast<nb::tuple>(req_key(d, "ends"), false);
    if (ends.size() != 2) throw nb::value_error("3D port requires 2 ends");
    for (std::size_t i = 0; i < 2; ++i) {
        auto e = nb::cast<nb::tuple>(ends[i], false);
        if (e.size() != 4) throw nb::value_error("3D port end requires 4 fields");
        if (!e[0].is_none()) port.ends[i].center = strict_number<double>(e[0]);
        if (!e[1].is_none()) port.ends[i].width = strict_number<double>(e[1]);
        if (!e[2].is_none()) port.ends[i].center2 = strict_number<double>(e[2]);
        if (!e[3].is_none()) port.ends[i].width2 = strict_number<double>(e[3]);
    }
    return port;
}

prep::CaseInput3D unpack_case_input_3d(nb::handle obj) {
    const auto d = as_dict(obj, "3D case input");
    prep::CaseInput3D out{};
    auto lengths = nb::cast<nb::tuple>(req_key(d, "lengths"), false);
    auto counts = nb::cast<nb::tuple>(req_key(d, "counts"), false);
    if (lengths.size() != 3 || counts.size() != 3) throw nb::value_error("3D grid requires 3 axes");
    for (std::size_t i = 0; i < 3; ++i) {
        out.grid.lengths[i] = strict_number<double>(lengths[i]);
        out.grid.counts[i] = strict_number<std::size_t>(counts[i]);
    }
    out.grid.max_cells = strict_number<std::size_t>(req_key(d, "max_cells"));
    out.grid.port_wall_refine = strict_bool(req_key(d, "port_wall_refine"));
    if (const auto fixed_x = opt_key(d, "fixed_port_x_cells"); !fixed_x.is_none()) {
        auto cells = nb::cast<nb::tuple>(fixed_x, false);
        auto& segments = out.grid.fixed_port_x_cells.emplace();
        if (cells.size() != segments.size())
            throw nb::value_error("The fixed port grid needs five x counts");
        for (std::size_t i = 0; i < segments.size(); ++i)
            segments[i] = strict_number<std::size_t>(cells[i]);
    }
    out.geometry = {
        static_cast<tpmshx::Topology>(strict_number<std::uint32_t>(req_key(d, "topology"))),
        strict_number<double>(req_key(d, "L_cell_mm")),
        strict_number<double>(req_key(d, "t_wall_mm")),
        strict_number<double>(req_key(d, "k_s_W_mK")),
        strict_number<double>(req_key(d, "delta_levelset")),
    };
    auto sides = nb::cast<nb::tuple>(req_key(d, "sides"), false);
    if (sides.size() != 2) throw nb::value_error("3D case input requires 2 sides");
    for (std::size_t i = 0; i < 2; ++i) {
        const auto s = as_dict(sides[i], "3D inlet");
        std::optional<double> mass;
        if (const auto m = opt_key(s, "mass_flow_kg_s"); !m.is_none()) mass = strict_number<double>(m);
        out.sides[i] = {
            static_cast<tpmshx::Fluid>(strict_number<std::uint32_t>(req_key(s, "fluid"))),
            strict_number<double>(req_key(s, "u_mps")),
            strict_number<double>(req_key(s, "T_in_K")),
            strict_number<double>(req_key(s, "P_in_Pa")),
            unpack_port_3d(req_key(s, "port")),
            mass,
        };
    }
    out.geometry_mode = strict_number<std::uint32_t>(req_key(d, "geometry_mode"));
    out.df_mode = strict_number<std::uint32_t>(req_key(d, "df_mode"));
    out.sco2_nu = unpack_sco2_nu(req_key(d, "sco2_nu"));
    return out;
}

std::vector<prep::GridCell3D> unpack_grid_cells_3d(nb::handle obj) {
    auto rows = nb::cast<nb::tuple>(obj, false);
    std::vector<prep::GridCell3D> out;
    out.reserve(rows.size());
    for (nb::handle item : rows) {
        const auto r = as_dict(item, "3D grid cell");
        auto b = nb::cast<nb::tuple>(req_key(r, "bounds"), false);
        if (b.size() != 4) throw nb::value_error("3D grid cell bounds require 4 values");
        prep::GridCell3D cell{};
        for (std::size_t j = 0; j < 4; ++j) cell.bounds[j] = strict_number<double>(b[j]);
        cell.cell_length_mm = strict_number<double>(req_key(r, "cell_length_mm"));
        cell.wall_thickness_mm = strict_number<double>(req_key(r, "wall_thickness_mm"));
        out.push_back(cell);
    }
    return out;
}

nb::tuple pack_geometry(const tpmshx::geometry::Geometry& g) {
    return nb::make_tuple(g.epsilon, g.epsilon_a, g.epsilon_b, g.area_density, g.hydraulic_diameter);
}

nb::tuple pack_property_scalars(const prep::UniformInletProperties& q) {
    return nb::make_tuple(
        q.rho, q.mu, q.k_f, q.re, q.nu,
        q.permeability_m2, q.forchheimer_per_m, q.pressure_gradient_Pa_m,
        q.surface_transfer_W_m2K, q.fluid_conductivity_W_mK, q.solid_conductivity_W_mK);
}

nb::dict pack_df_summary(const prep::DfSummary& s) {
    nb::dict out;
    out["minimum"] = s.minimum;
    out["maximum"] = s.maximum;
    out["scalar"] = s.scalar;
    return out;
}

nb::object pack_df_selection(const std::optional<prep::DfSelection>& sel) {
    if (!sel || !sel->scope) return nb::none();
    const auto& s = *sel;
    nb::dict out;
    out["branch"] = s.branch;
    out["campaign"] = s.campaign;
    out["scope"] = s.scope;
    out["flags"] = s.flags;
    out["scale_K"] = s.scale_K;
    out["scale_F"] = s.scale_F;
    out["application_u"] = nb::make_tuple(s.application_u[0], s.application_u[1]);
    out["calibration_u"] = nb::make_tuple(s.calibration_u[0], s.calibration_u[1]);
    out["runtime_u"] = nb::make_tuple(s.runtime_u[0], s.runtime_u[1]);
    return out;
}

nb::dict pack_drag_evidence(const prep::PreparationDragEvidence& d, bool continuous_ext) {
    nb::dict base;
    base["base_permeability"] = pack_df_summary(d.base_permeability);
    base["base_forchheimer"] = pack_df_summary(d.base_forchheimer);
    base["applied_permeability"] = pack_df_summary(d.applied_permeability);
    base["applied_forchheimer"] = pack_df_summary(d.applied_forchheimer);
    base["scale_permeability"] = d.scale_permeability;
    base["scale_forchheimer"] = d.scale_forchheimer;
    base["campaign"] = d.campaign;
    base["scope"] = d.scope;

    nb::list cal;
    for (const auto& kv : d.calibration) cal.append(nb::make_tuple(kv[0], kv[1]));
    nb::dict details;
    details["application_scope"] = d.application_scope;
    details["fluid"] = d.fluid;
    details["calibration"] = cal;
    details["selection"] = pack_df_selection(d.selection);

    nb::object ext = nb::none();
    const bool has_transfer = continuous_ext || d.size_transfer || d.port_transfer
        || d.geometry_extrapolation || !d.transfer_policy.empty() || !d.geometry_application.empty()
        || !d.transfer_flags.empty() || !d.scale_forchheimer_mode.empty();
    if (has_transfer) {
        nb::dict ex;
        nb::list flags;
        for (const auto& flag : d.transfer_flags) flags.append(nb::cast(flag));
        ex["transfer_policy"] = d.transfer_policy;
        ex["geometry_application"] = d.geometry_application;
        ex["have_reference_geometry"] = d.reference_geometry_mm.has_value();
        ex["reference_geometry_mm"] = d.reference_geometry_mm
            ? nb::object(nb::make_tuple((*d.reference_geometry_mm)[0], (*d.reference_geometry_mm)[1]))
            : nb::none();
        ex["size_transfer"] = d.size_transfer;
        ex["port_transfer"] = d.port_transfer;
        ex["geometry_extrapolation"] = d.geometry_extrapolation;
        ex["transfer_flags"] = nb::tuple(flags);
        ex["scale_forchheimer_mode"] = d.scale_forchheimer_mode;
        ex["scale_forchheimer_summary"] = (!d.scale_forchheimer_mode.empty() && d.scale_forchheimer_summary)
            ? nb::object(pack_df_summary(*d.scale_forchheimer_summary))
            : nb::none();
        ext = ex;
    }
    nb::dict out;
    out["base"] = base;
    out["details"] = details;
    out["extension"] = ext;
    return out;
}

nb::dict pack_model_evidence(const prep::PreparationEvidence& ev,
                             const prep::Sco2NuSelection& nu,
                             std::array<tpmshx::Fluid, 2> fluids) {
    nb::dict nu_dict;
    nu_dict["mode"] = nu.mode;
    nu_dict["model_version"] = ev.sco2_nu_model_version;
    nu_dict["alpha"] = nb::make_tuple(nu.alpha[0].value_or(0.), nu.alpha[1].value_or(0.));
    nu_dict["interpretation"] = nu.mode
        ? std::string("Total C_eff times the CFD base, applied once; not measured local Nu")
        : std::string();
    nu_dict["parameter_version"] = nu.parameter_version;
    nu_dict["source"] = nu.source;
    nu_dict["applicability"] = nu.applicability;
    nu_dict["coefficients"] = nb::make_tuple(
        nb::make_tuple(ev.sco2_nu_coefficients[0][0], ev.sco2_nu_coefficients[0][1], ev.sco2_nu_coefficients[0][2]),
        nb::make_tuple(ev.sco2_nu_coefficients[1][0], ev.sco2_nu_coefficients[1][1], ev.sco2_nu_coefficients[1][2]));

    nb::object co2 = nb::none();
    if (ev.co2_geometry) {
        nb::dict c;
        c["sides"] = nb::make_tuple(fluids[0] == tpmshx::Fluid::co2 ? 1u : 0u,
                                    fluids[1] == tpmshx::Fluid::co2 ? 1u : 0u);
        c["version"] = ev.co2_version;
        c["application_version"] = ev.co2_application_version;
        c["pressure_model"] = ev.models[3].version;
        c["pressure_multiplier"] = ev.co2_pressure_multiplier;
        c["scale_K"] = ev.co2_drag_factors.K;
        c["scale_F"] = ev.co2_drag_factors.cF;
        c["nu_multiplier"] = ev.co2_nu_multiplier;
        c["nu_floor_multiplier"] = ev.co2_nu_multiplier;
        c["correction_source"] = std::string("fixed user-specified factors; not fitted experimental evidence");
        c["property_model"] = std::string("HEOS::CO2; single-phase; low-Mach momentum adapter");
        c["common_geometry"] = std::string("single-side CFD geometry assigned symmetrically to both sides");
        c["re_range"] = nb::make_tuple(ev.co2_re_range[0], ev.co2_re_range[1]);
        c["pr_range"] = nb::make_tuple(ev.co2_pr_range[0], ev.co2_pr_range[1]);
        co2 = c;
    }
    nb::dict out;
    out["nu"] = nu_dict;
    out["co2"] = co2;
    return out;
}

nb::tuple pack_models(const prep::PreparationEvidence& ev) {
    nb::list out;
    for (const auto& m : ev.models) out.append(nb::make_tuple(m.name, m.version, m.side));
    return nb::tuple(out);
}

nb::dict pack_port_2d(const prep::PortInput2D& p) {
    nb::dict out;
    out["direction"] = p.direction;
    out["inlet_center_m"] = p.inlet_center_m;
    out["inlet_width_m"] = p.inlet_width_m;
    out["outlet_center_m"] = p.outlet_center_m;
    out["outlet_width_m"] = p.outlet_width_m;
    out["uniform_inlet"] = p.uniform_inlet ? 1u : 0u;
    return out;
}

nb::dict pack_port_3d(const tpmshx::grid::Port& p) {
    nb::list values, present;
    for (std::size_t i = 0; i < 2; ++i) {
        const std::optional<double> fields[]{p.ends[i].center, p.ends[i].width,
                                             p.ends[i].center2, p.ends[i].width2};
        nb::list row_v, row_p;
        for (std::size_t j = 0; j < 4; ++j) {
            row_p.append(nb::cast(fields[j] ? 1u : 0u));
            row_v.append(nb::cast(fields[j].value_or(0.)));
        }
        values.append(nb::tuple(row_v));
        present.append(nb::tuple(row_p));
    }
    nb::dict out;
    out["direction"] = p.direction;
    out["active"] = p.active ? 1u : 0u;
    out["values"] = nb::tuple(values);
    out["present"] = nb::tuple(present);
    return out;
}

struct FlowResultData {
    std::array<double, 2> capacities{};
    std::array<double, 2> speeds{};
    bool have_capacities = false;
};

template<class FlowT, bool Is3D>
class PreparedFlowHandle {
public:
    explicit PreparedFlowHandle(const FlowT& flow)
        : state_(FlowResultData{flow.capacities, flow.speeds, flow.have_capacities}) {}

    bool closed() const { return !state_; }
    void close() { state_.reset(); }

    const FlowResultData& require() const {
        if (!state_) {
            throw nb::value_error(Is3D ? "prepared 3D flow handle is closed"
                                       : "prepared 2D flow handle is closed");
        }
        return *state_;
    }

    nb::tuple capacities() const { const auto& v = require(); return nb::make_tuple(v.capacities[0], v.capacities[1]); }
    nb::tuple speeds() const { const auto& v = require(); return nb::make_tuple(v.speeds[0], v.speeds[1]); }
    bool have_capacities() const { return require().have_capacities; }

private:
    std::optional<FlowResultData> state_;
};

using PreparedFlow2D = PreparedFlowHandle<prep::InletFlow2D, false>;
using PreparedFlow3D = PreparedFlowHandle<prep::InletFlow3D, true>;

struct Case2DStorage {
    std::string family;
    prep::PreparedCase2D prepared;
    FlowResultData flow;
    bool spatial = false;
    bool continuous = false;
    std::uint32_t kind = 0;
    std::uint32_t axis = 1;
    std::vector<prep::PreparedZone2D> regions;
    std::vector<std::int32_t> zone_id;
    std::vector<double> thermal_porosity;
    std::vector<double> design_area_density;
    std::vector<double> design_pore_porosity;
    std::array<std::vector<double>, 2> volumetric_transfer;
    std::vector<double> region_hydraulic_radii_m;
};

class PreparedCase2D {
public:
    PreparedCase2D(std::string family, prep::PreparedFlowCase2D&& value) {
        Case2DStorage s;
        s.family = std::move(family);
        s.continuous = (s.family == "continuous");
        s.flow = {value.flow.capacities, value.flow.speeds, value.flow.have_capacities};
        s.prepared = std::move(value.prepared);
        state_.emplace(std::move(s));
    }

    PreparedCase2D(std::string family, prep::PreparedZonedFlowCase2D&& value,
                   std::vector<double> radii = {}) {
        Case2DStorage s;
        s.family = std::move(family);
        s.spatial = true;
        s.flow = {value.flow.flow.capacities, value.flow.flow.speeds, value.flow.flow.have_capacities};
        s.prepared = std::move(value.prepared.prepared);
        s.kind = value.prepared.kind;
        s.axis = value.prepared.axis;
        s.regions = std::move(value.prepared.regions);
        s.zone_id = std::move(value.prepared.zone_id);
        s.thermal_porosity = std::move(value.prepared.thermal_porosity);
        s.design_area_density = std::move(value.prepared.design_area_density);
        s.design_pore_porosity = std::move(value.prepared.design_pore_porosity);
        s.volumetric_transfer = std::move(value.prepared.volumetric_transfer);
        s.region_hydraulic_radii_m = std::move(radii);
        state_.emplace(std::move(s));
    }

    bool closed() const { return !state_; }
    void close() { state_.reset(); }

    const Case2DStorage& require() const {
        if (!state_) throw nb::value_error("prepared 2D case handle is closed");
        return *state_;
    }

    std::string family() const { return require().family; }
    nb::tuple capacities() const { const auto& v = require().flow; return nb::make_tuple(v.capacities[0], v.capacities[1]); }
    nb::tuple speeds() const { const auto& v = require().flow; return nb::make_tuple(v.speeds[0], v.speeds[1]); }
    bool have_capacities() const { return require().flow.have_capacities; }

    nb::tuple metadata() const {
        const auto& p = require().prepared;
        const std::array<tpmshx::Fluid, 2> fluids{p.input.sides[0].fluid, p.input.sides[1].fluid};
        nb::list notices;
        for (const auto& n : p.evidence.notices) notices.append(nb::cast(n));
        return nb::make_tuple(
            pack_models(p.evidence),
            pack_model_evidence(p.evidence, p.input.sco2_nu, fluids),
            nb::tuple(notices));
    }

    nb::dict snapshot() const {
        const auto& s = require();
        const auto& p = s.prepared;
        const auto& g = p.grid;
        const auto& ug = p.uniform_geometry.geometry;
        nb::dict out;
        out["continuous"] = s.continuous;
        out["spatial"] = s.spatial;
        out["nx"] = g.nx;
        out["ny"] = g.ny;
        out["dx"] = bytes_from_vec(g.dx);
        out["dy"] = bytes_from_vec(g.dy);
        out["x_edges"] = bytes_from_vec(g.x_edges);
        out["y_edges"] = bytes_from_vec(g.y_edges);
        out["x_breaks"] = bytes_from_vec(g.x_breaks);
        out["y_breaks"] = bytes_from_vec(g.y_breaks);
        out["cell_length"] = bytes_from_vec(p.cell_length);
        out["wall_thickness"] = bytes_from_vec(p.wall_thickness);
        out["total_porosity"] = bytes_from_vec(p.total_porosity);
        out["solid_conductivity"] = bytes_from_vec(p.solid_conductivity);
        out["hydraulic_radius"] = bytes_from_vec(p.hydraulic_radius);
        out["epsilon"] = ug.epsilon;
        out["epsilon_a"] = ug.epsilon_a;
        out["epsilon_b"] = ug.epsilon_b;
        out["area_density_per_m"] = ug.area_density;
        out["hydraulic_diameter_m"] = ug.hydraulic_diameter;
        out["uniform_solid_conductivity"] = p.uniform_geometry.solid_conductivity;
        out["hydraulic_radius_m"] = p.hydraulic_radius_m;
        out["cell_length_m"] = p.cell_length_m;
        out["wall_thickness_m"] = p.wall_thickness_m;
        out["split_a"] = p.split_a;
        out["co2_active"] = p.evidence.co2_geometry;

        nb::list prop_geom, sides;
        for (std::size_t i = 0; i < 2; ++i) {
            const auto& side = p.sides[i];
            prop_geom.append(pack_geometry(side.property_geometry));
            nb::dict sd;
            sd["cross_widths"] = bytes_from_vec(side.cross_widths);
            sd["stream_widths"] = bytes_from_vec(side.stream_widths);
            sd["cross_count"] = side.cross_widths.size();
            sd["stream_count"] = side.stream_widths.size();
            sd["row_permeability"] = bytes_from_vec(side.row_permeability);
            sd["row_forchheimer"] = bytes_from_vec(side.row_forchheimer);
            sd["inlet_geometry"] = bytes_from_vec(side.inlet_geometry);
            sd["outlet_geometry"] = bytes_from_vec(side.outlet_geometry);
            sd["inlet_profile"] = bytes_from_vec(side.inlet_profile);
            sd["outlet_profile"] = bytes_from_vec(side.outlet_profile);
            if (s.continuous) {
                sd["permeability"] = bytes_from_vec(side.permeability);
                sd["forchheimer"] = bytes_from_vec(side.forchheimer);
            }
            sd["port"] = pack_port_2d(side.inlet.port);
            sd["velocity_m_s"] = side.inlet.velocity_m_s;
            sd["seed_permeability_m2"] = side.seed_permeability_m2;
            sd["seed_forchheimer_per_m"] = side.seed_forchheimer_per_m;
            sd["properties"] = pack_property_scalars(side.properties);
            sd["drag"] = pack_drag_evidence(side.drag_evidence, s.continuous);
            sides.append(sd);
        }
        out["property_geometry"] = prop_geom;
        out["sides"] = sides;

        if (!s.continuous && p.thermal_sides) {
            nb::list sg;
            for (std::size_t i = 0; i < 2; ++i) {
                const auto& ts = (*p.thermal_sides)[i];
                sg.append(nb::make_tuple(ts.area, ts.diameter, ts.reference_area, ts.reference_diameter));
            }
            out["side_geometry"] = sg;
        } else {
            out["side_geometry"] = nb::none();
        }

        if (s.continuous || s.spatial) {
            out["design_pore_porosity"] = bytes_from_vec(s.spatial ? s.design_pore_porosity : p.design_pore_porosity);
            out["area_density_per_m_field"] = bytes_from_vec(p.area_density);
            out["hydraulic_diameter_m_field"] = bytes_from_vec(p.hydraulic_diameter);
            out["fluid_conductivity"] = nb::make_tuple(
                bytes_from_vec(p.fluid_conductivity[0]),
                bytes_from_vec(p.fluid_conductivity[1]));
        }

        if (s.spatial) {
            out["kind"] = s.kind;
            out["axis"] = s.axis;
            out["thermal_porosity"] = bytes_from_vec(s.thermal_porosity);
            out["design_area_density_per_m"] = bytes_from_vec(s.design_area_density);
            out["zone_id"] = bytes_from_vec(s.zone_id);
            out["volumetric_transfer"] = nb::make_tuple(
                bytes_from_vec(s.volumetric_transfer[0]),
                bytes_from_vec(s.volumetric_transfer[1]));
            if (s.kind == 0) {
                nb::list regs;
                for (const auto& item : s.regions) {
                    nb::dict reg;
                    reg["name"] = item.region.name;
                    reg["bounds"] = nb::make_tuple(item.region.bounds[0], item.region.bounds[1],
                                                   item.region.bounds[2], item.region.bounds[3]);
                    reg["cell_length_mm"] = item.region.cell_length_mm;
                    reg["wall_thickness_mm"] = item.region.wall_thickness_mm;
                    nb::dict row;
                    row["region"] = reg;
                    row["property_geometry"] = nb::make_tuple(pack_geometry(item.property_geometry[0]),
                                                              pack_geometry(item.property_geometry[1]));
                    row["properties"] = nb::make_tuple(pack_property_scalars(item.properties[0]),
                                                       pack_property_scalars(item.properties[1]));
                    regs.append(row);
                }
                out["regions"] = regs;
                out["region_hydraulic_radii_m"] = bytes_from_vec(s.region_hydraulic_radii_m);
            }
        }
        return out;
    }

private:
    std::optional<Case2DStorage> state_;
};

class SigmoidPrefix {
public:
    explicit SigmoidPrefix(prep::ZonedPreparation state) : state_(std::move(state)) {}

    bool closed() const { return !state_; }
    void close() { state_.reset(); }

    const prep::ZonedPreparation& require() const {
        if (!state_) throw nb::value_error("sigmoid prefix handle is closed");
        return *state_;
    }

    prep::ZonedPreparation& require_mut() {
        if (!state_) throw nb::value_error("sigmoid prefix handle is closed");
        return *state_;
    }

    std::uint32_t topology() const { return static_cast<std::uint32_t>(require().flow.input.input.geometry.topology); }
    std::size_t resolution() const { (void)require(); return 256u; }
    nb::bytes cell_mm_bytes() const { return bytes_from_vec(require().requested_axes.cell_mm); }
    nb::bytes wall_mm_bytes() const { return bytes_from_vec(require().requested_axes.wall_mm); }

    nb::tuple resume_table(nb::handle table_obj, nb::handle callbacks_obj) {
        (void)require();
        std::uint32_t topo = 0;
        std::size_t res = 0;
        auto table = extract_sigmoid_table(table_obj, topo, res);
        auto host = unpack_callbacks(callbacks_obj, true);
        const auto sink = host.sink();
        auto& state = require_mut();
        decltype(state.table) resolved;
        if (auto err = resolve_under_gil([&] {
                resolved = prep::resolve_sigmoid_resume_table(
                    state, static_cast<tpmshx::Topology>(topo), res, table);
            })) {
            return *err;
        }
        auto pending = std::move(state);
        state_.reset();
        const auto op = pending.operation;
        pending.table = std::move(resolved);
        return finish_resume(host, op, [&] { return prep::finish_zoned(std::move(pending), sink); });
    }

    nb::tuple resume_raw(nb::handle topology_obj, nb::handle resolution_obj,
                         nb::handle cell_obj, nb::handle wall_obj,
                         nb::handle porosity_obj, nb::handle area_obj,
                         nb::handle porosity_fast_obj, nb::handle area_fast_obj,
                         nb::handle callbacks_obj) {
        (void)require();
        const auto topo = strict_number<std::uint32_t>(topology_obj);
        const auto res = strict_number<std::size_t>(resolution_obj);
        const auto cell = DoubleReadView::from(cell_obj, "cell_mm");
        const auto wall = DoubleReadView::from(wall_obj, "wall_mm");
        const auto porosity = DoubleReadView::from(porosity_obj, "porosity");
        const auto area = DoubleReadView::from(area_obj, "area_density");
        const auto porosity_fast = strict_number<std::uint32_t>(porosity_fast_obj);
        const auto area_fast = strict_number<std::uint32_t>(area_fast_obj);
        auto host = unpack_callbacks(callbacks_obj, true);
        const auto sink = host.sink();
        auto& state = require_mut();
        decltype(state.table) resolved;
        if (auto err = resolve_under_gil([&] {
                resolved = prep::resolve_sigmoid_resume_raw(
                    state, static_cast<tpmshx::Topology>(topo), res,
                    cell.view(), wall.view(), porosity.view(), area.view(),
                    porosity_fast, area_fast);
            })) {
            return *err;
        }
        auto pending = std::move(state);
        state_.reset();
        const auto op = pending.operation;
        pending.table = std::move(resolved);
        return finish_resume(host, op, [&] { return prep::finish_zoned(std::move(pending), sink); });
    }

private:
    template<class Validate>
    static std::optional<nb::tuple> resolve_under_gil(Validate&& validate) {
        std::string message;
        PreparationFailureInfo failure;
        int status = 0;
        try {
            validate();
            return std::nullopt;
        } catch (const std::invalid_argument& problem) {
            status = 1; message = problem.what(); failure.kind = 1;
        } catch (const std::bad_alloc&) {
            status = 2; message = "preparation allocation failed"; failure.kind = 3;
        } catch (const std::exception& problem) {
            status = 3; message = problem.what(); failure.kind = 3;
        }
        return nb::make_tuple(status, message, pack_preparation_failure(failure), nb::none());
    }

    template<class Work>
    nb::tuple finish_resume(PreparationCallbacksHost& host, prep::ZonedOperation op, Work&& work) {
        std::optional<prep::PreparedZonedFlowCase2D> result;
        std::string message;
        PreparationFailureInfo failure;
        const int status = run_preparation_guarded(host, failure, message, [&] { result.emplace(work()); });
        if (status) return nb::make_tuple(status, message, pack_preparation_failure(failure), nb::none());
        if (op == prep::ZonedOperation::prepare) {
            return nb::make_tuple(0, message, nb::none(),
                                  nb::cast(std::make_unique<PreparedCase2D>("sigmoid", std::move(*result))));
        }
        return nb::make_tuple(0, message, nb::none(),
                              nb::cast(std::make_unique<PreparedFlow2D>(result->flow.flow)));
    }

    std::optional<prep::ZonedPreparation> state_;
};

struct Case3DStorage {
    bool continuous = false;
    prep::PreparedCase3D prepared;
    FlowResultData flow;
};

class PreparedCase3D {
public:
    PreparedCase3D(bool continuous, prep::PreparedFlowCase3D&& value) {
        Case3DStorage s;
        s.continuous = continuous;
        s.flow = {value.flow.capacities, value.flow.speeds, value.flow.have_capacities};
        s.prepared = std::move(value.prepared);
        state_.emplace(std::move(s));
    }

    bool closed() const { return !state_; }
    void close() { state_.reset(); }

    const Case3DStorage& require() const {
        if (!state_) throw nb::value_error("prepared 3D case handle is closed");
        return *state_;
    }

    bool continuous() const { return require().continuous; }
    nb::tuple capacities() const { const auto& v = require().flow; return nb::make_tuple(v.capacities[0], v.capacities[1]); }
    nb::tuple speeds() const { const auto& v = require().flow; return nb::make_tuple(v.speeds[0], v.speeds[1]); }
    bool have_capacities() const { return require().flow.have_capacities; }

    nb::dict snapshot() const {
        const auto& s = require();
        const auto& p = s.prepared;
        nb::dict out;
        out["continuous"] = s.continuous;
        out["widths"] = nb::make_tuple(bytes_from_vec(p.widths[0]), bytes_from_vec(p.widths[1]), bytes_from_vec(p.widths[2]));
        out["edges"] = nb::make_tuple(bytes_from_vec(p.edges[0]), bytes_from_vec(p.edges[1]), bytes_from_vec(p.edges[2]));
        out["shape"] = nb::make_tuple(p.widths[0].size(), p.widths[1].size(), p.widths[2].size());
        out["cell_length"] = bytes_from_vec(p.cell_length);
        out["wall_thickness"] = bytes_from_vec(p.wall_thickness);
        out["total_porosity"] = bytes_from_vec(p.total_porosity);
        out["side_porosity"] = bytes_from_vec(p.side_porosity);
        out["permeability"] = bytes_from_vec(p.permeability);
        out["forchheimer"] = bytes_from_vec(p.forchheimer);
        out["solid_conductivity"] = bytes_from_vec(p.solid_conductivity);
        if (s.continuous) {
            out["side_b_porosity"] = nb::none();
        } else {
            const auto& side_b = p.side_b_porosity.empty() ? p.side_porosity : p.side_b_porosity;
            out["side_b_porosity"] = bytes_from_vec(side_b);
        }
        out["geometry"] = pack_geometry(p.uniform_geometry.geometry);
        out["co2_active"] = p.evidence.co2_geometry;
        out["uniform_solid_conductivity"] = p.uniform_geometry.solid_conductivity;
        out["split_a"] = s.continuous ? 0.5 : p.thermal_sides.split_a;
        if (!p.area_density.empty()) {
            out["thermal_fields"] = nb::make_tuple(
                bytes_from_vec(p.area_density), bytes_from_vec(p.hydraulic_diameter), bytes_from_vec(p.thermal_porosity));
        } else {
            out["thermal_fields"] = nb::none();
        }
        if (!s.continuous && p.thermal_sides.sides) {
            nb::list sg;
            for (std::size_t i = 0; i < 2; ++i) {
                const auto& ts = (*p.thermal_sides.sides)[i];
                sg.append(nb::make_tuple(ts.area, ts.diameter, ts.reference_area, ts.reference_diameter));
            }
            out["side_geometry"] = nb::tuple(sg);
        } else {
            out["side_geometry"] = nb::none();
        }
        nb::list sides;
        for (std::size_t i = 0; i < 2; ++i) {
            const auto& side = p.sides[i];
            nb::dict sd;
            sd["port"] = pack_port_3d(p.input.sides[i].port);
            nb::list axes;
            for (auto a : side.axes) axes.append(nb::cast(a));
            sd["axes"] = nb::tuple(axes);
            sd["inlet_opening"] = bytes_from_vec(side.openings[0]);
            sd["outlet_opening"] = bytes_from_vec(side.openings[1]);
            sd["rho"] = side.properties[0];
            sd["mu"] = side.properties[1];
            sd["cp"] = side.properties[2];
            sd["k_f"] = side.properties[3];
            sd["drag"] = side.have_drag_application
                ? nb::object(pack_drag_evidence(side.drag_evidence, s.continuous))
                : nb::none();
            sd["forchheimer_scale_field"] = side.forchheimer_scale_field.empty()
                ? nb::none()
                : nb::object(bytes_from_vec(side.forchheimer_scale_field));
            sides.append(sd);
        }
        out["sides"] = nb::tuple(sides);
        out["models"] = pack_models(p.evidence);
        const std::array<tpmshx::Fluid, 2> fluids{p.input.sides[0].fluid, p.input.sides[1].fluid};
        out["model_evidence"] = pack_model_evidence(p.evidence, p.input.sco2_nu, fluids);
        nb::list notices;
        for (const auto& n : p.evidence.notices) notices.append(nb::cast(n));
        out["notices"] = nb::tuple(notices);
        return out;
    }

private:
    std::optional<Case3DStorage> state_;
};

template<class MakeHandle, class Work>
nb::tuple run_case_entry(PreparationCallbacksHost& host, Work&& work, MakeHandle&& make_handle) {
    using Value = std::invoke_result_t<Work&>;
    std::optional<Value> result;
    std::string message;
    PreparationFailureInfo failure;
    const int status = run_preparation_guarded(host, failure, message, [&] { result.emplace(work()); });
    if (status) return nb::make_tuple(status, message, pack_preparation_failure(failure), nb::none());
    return nb::make_tuple(0, message, nb::none(), make_handle(std::move(*result)));
}

prep::ZonedOperation parse_operation(std::string_view operation) {
    if (operation == "capacities") return prep::ZonedOperation::capacities;
    if (operation == "resolve_flow") return prep::ZonedOperation::resolve;
    if (operation == "case") return prep::ZonedOperation::prepare;
    throw nb::value_error(("unsupported preparation operation: " + std::string(operation)).c_str());
}

nb::tuple run_sigmoid_entry(prep::ZonedOperation op, nb::handle base_obj, nb::handle targets_obj,
                            nb::handle payload_obj, bool defer, nb::handle options_obj, nb::handle callbacks_obj) {
    auto request = unpack_zoned_2d(base_obj, targets_obj, payload_obj);
    request.input.sigmoid = unpack_sigmoid_input_2d(as_dict(payload_obj, "sigmoid payload"));
    const auto options = unpack_options(options_obj);
    auto host = unpack_callbacks(callbacks_obj, true);
    const auto sink = host.sink();

    std::optional<prep::ZonedPreparation> pending;
    std::optional<prep::PreparedZonedFlowCase2D> finished;
    std::string message;
    PreparationFailureInfo failure;
    const int status = run_preparation_guarded(host, failure, message, [&] {
        auto state = prep::start_zoned(request, op, options, sink, defer);
        if (!state.requested_axes.cell_mm.empty()) pending.emplace(std::move(state));
        else finished.emplace(prep::finish_zoned(std::move(state), sink));
    });
    if (status) return nb::make_tuple(status, message, pack_preparation_failure(failure), nb::none());
    if (pending) return nb::make_tuple(0, message, nb::none(), nb::cast(std::make_unique<SigmoidPrefix>(std::move(*pending))));
    if (op == prep::ZonedOperation::prepare) {
        return nb::make_tuple(0, message, nb::none(),
                              nb::cast(std::make_unique<PreparedCase2D>("sigmoid", std::move(*finished))));
    }
    return nb::make_tuple(0, message, nb::none(), nb::cast(std::make_unique<PreparedFlow2D>(finished->flow.flow)));
}

template<class Handle>
auto bind_flow_props(nb::module_& module, const char* name) {
    return nb::class_<Handle>(module, name)
        .def_prop_ro("closed", &Handle::closed)
        .def("close", &Handle::close)
        .def_prop_ro("capacities", &Handle::capacities)
        .def_prop_ro("speeds", &Handle::speeds)
        .def_prop_ro("have_capacities", &Handle::have_capacities);
}

nb::tuple dispatch_prepare_2d(const std::string& family, const std::string& operation,
                              nb::handle base_obj, nb::handle targets_obj, nb::handle payload_obj,
                              nb::handle options_obj, nb::handle callbacks_obj, bool defer_default_lut) {
    const auto op = parse_operation(operation);
    if (family == "sigmoid") {
        return run_sigmoid_entry(op, base_obj, targets_obj, payload_obj, defer_default_lut, options_obj, callbacks_obj);
    }
    const auto options = unpack_options(options_obj);
    auto host = unpack_callbacks(callbacks_obj, true);
    const auto sink = host.sink();

    if (family == "uniform" || family == "continuous") {
        prep::InletFlowRequest2D req{unpack_case_input_2d(base_obj), unpack_targets(targets_obj)};
        if (family == "continuous") req.input.continuous = unpack_continuous_2d(payload_obj);
        else if (op == prep::ZonedOperation::prepare) req.input.offset_scope = true;
        if (op == prep::ZonedOperation::capacities) {
            return run_case_entry(host, [&] {
                if (req.explicit_targets) throw std::invalid_argument("capacity query does not accept explicit targets");
                return prep::prepare_inlet_mass_capacities_2d(req.input, options, sink);
            }, [](prep::InletFlow2D&& flow) { return nb::cast(std::make_unique<PreparedFlow2D>(flow)); });
        }
        if (op == prep::ZonedOperation::resolve) {
            return run_case_entry(host, [&] {
                return prep::resolve_inlet_flow_2d(req, options, sink);
            }, [](prep::InletFlow2D&& flow) { return nb::cast(std::make_unique<PreparedFlow2D>(flow)); });
        }
        const std::string fam_str(family);
        return run_case_entry(host, [&] {
            return prep::prepare_flow_case_2d(req, options, sink);
        }, [&](prep::PreparedFlowCase2D&& v) {
            return nb::cast(std::make_unique<PreparedCase2D>(fam_str, std::move(v)));
        });
    }

    if (family == "zoned" || family == "stripe") {
        auto req = unpack_zoned_2d(base_obj, targets_obj, payload_obj);
        if (family == "stripe") {
            if (op != prep::ZonedOperation::prepare)
                throw nb::value_error("stripe family supports only operation='case'");
            return run_case_entry(host, [&] {
                return prep::prepare_stripe_flow_case_2d(req, options, sink);
            }, [](prep::PreparedStripeFlowCase2D&& v) {
                return nb::cast(std::make_unique<PreparedCase2D>(
                    "stripe", std::move(v.zoned), std::move(v.region_hydraulic_radii_m)));
            });
        }
        if (op == prep::ZonedOperation::capacities) {
            return run_case_entry(host, [&] {
                return prep::prepare_zoned_inlet_mass_capacities_2d(req.input, options, sink);
            }, [](prep::ZonedInletFlow2D&& flow) { return nb::cast(std::make_unique<PreparedFlow2D>(flow.flow)); });
        }
        if (op == prep::ZonedOperation::resolve) {
            return run_case_entry(host, [&] {
                return prep::resolve_zoned_inlet_flow_2d(req, options, sink);
            }, [](prep::ZonedInletFlow2D&& flow) { return nb::cast(std::make_unique<PreparedFlow2D>(flow.flow)); });
        }
        return run_case_entry(host, [&] {
            return prep::prepare_zoned_flow_case_2d(req, options, sink);
        }, [](prep::PreparedZonedFlowCase2D&& v) {
            return nb::cast(std::make_unique<PreparedCase2D>("zoned", std::move(v)));
        });
    }

    throw nb::value_error(("unsupported 2D preparation family: " + std::string(family)).c_str());
}

nb::tuple dispatch_prepare_3d(const std::string& family, const std::string& operation,
                              nb::handle base_obj, nb::handle targets_obj, nb::handle payload_obj,
                              nb::handle options_obj, nb::handle callbacks_obj) {
    const auto op = parse_operation(operation);
    const bool is_continuous = (family == "continuous");
    if (!is_continuous && family != "spatial")
        throw nb::value_error(("unsupported 3D preparation family: " + std::string(family)).c_str());
    prep::InletFlowRequest3D req{unpack_case_input_3d(base_obj), unpack_targets(targets_obj)};
    if (is_continuous) req.input.continuous = unpack_continuous_3d(payload_obj);
    else req.input.grid_cells = unpack_grid_cells_3d(payload_obj);
    const auto scope = is_continuous ? prep::CaseScope3D::symmetric_v3 : prep::CaseScope3D::spatial_v4;
    const auto options = unpack_options(options_obj);
    auto host = unpack_callbacks(callbacks_obj, false);
    const auto sink = host.sink();

    if (op == prep::ZonedOperation::capacities) {
        return run_case_entry(host, [&] {
            return prep::prepare_inlet_mass_capacities_3d(req.input, options, sink, scope);
        }, [](prep::InletFlow3D&& flow) { return nb::cast(std::make_unique<PreparedFlow3D>(flow)); });
    }
    if (op == prep::ZonedOperation::resolve) {
        return run_case_entry(host, [&] {
            return prep::resolve_inlet_flow_3d(req, options, sink, scope);
        }, [](prep::InletFlow3D&& flow) { return nb::cast(std::make_unique<PreparedFlow3D>(flow)); });
    }
    return run_case_entry(host, [&] {
        return prep::prepare_flow_case_3d(req, options, sink, scope);
    }, [is_continuous](prep::PreparedFlowCase3D&& v) {
        return nb::cast(std::make_unique<PreparedCase3D>(is_continuous, std::move(v)));
    });
}

}  // namespace

void bind_preparation_cases(nb::module_& module) {
    bind_flow_props<PreparedFlow2D>(module, "PreparedFlow2D");
    bind_flow_props<PreparedCase2D>(module, "PreparedCase2D")
        .def_prop_ro("family", &PreparedCase2D::family)
        .def("metadata", &PreparedCase2D::metadata)
        .def("snapshot", &PreparedCase2D::snapshot);

    nb::class_<SigmoidPrefix>(module, "SigmoidPrefix")
        .def_prop_ro("closed", &SigmoidPrefix::closed)
        .def("close", &SigmoidPrefix::close)
        .def_prop_ro("topology", &SigmoidPrefix::topology)
        .def_prop_ro("resolution", &SigmoidPrefix::resolution)
        .def("cell_mm_bytes", &SigmoidPrefix::cell_mm_bytes)
        .def("wall_mm_bytes", &SigmoidPrefix::wall_mm_bytes)
        .def("resume_table", &SigmoidPrefix::resume_table, "table"_a, "callbacks"_a.none())
        .def("resume_raw", &SigmoidPrefix::resume_raw,
             "topology"_a, "resolution"_a, "cell_mm"_a, "wall_mm"_a,
             "porosity"_a, "area_density"_a, "porosity_fast"_a, "area_fast"_a, "callbacks"_a.none());

    bind_flow_props<PreparedFlow3D>(module, "PreparedFlow3D");
    bind_flow_props<PreparedCase3D>(module, "PreparedCase3D")
        .def_prop_ro("continuous", &PreparedCase3D::continuous)
        .def("snapshot", &PreparedCase3D::snapshot);

    module.def("prepare_2d", &dispatch_prepare_2d,
               "family"_a, "operation"_a, "input"_a,
               "explicit_targets"_a.none() = nb::none(), "payload"_a.none() = nb::none(),
               "options"_a.none() = nb::none(), "callbacks"_a.none() = nb::none(),
               "defer_default_lut"_a = false);

    module.def("prepare_3d", &dispatch_prepare_3d,
               "family"_a, "operation"_a, "input"_a,
               "explicit_targets"_a.none() = nb::none(), "payload"_a.none() = nb::none(),
               "options"_a.none() = nb::none(), "callbacks"_a.none() = nb::none());
}

}  // namespace tpmshx::bindings
