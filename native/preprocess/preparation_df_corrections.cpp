#include "tpmshx/preparation_df.hpp"
#include "tpmshx/preparation_df_data.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <iomanip>
#include <locale>
#include <sstream>
#include <limits>
#include <stdexcept>
#include <string>

namespace tpmshx::preparation {
namespace {
namespace data = df_data;
struct VelocityOutsideWindow : std::invalid_argument {
    VelocityOutsideWindow():std::invalid_argument("HX velocity outside application window") {}
};
constexpr const char* fluid_names[] = {"air", "water", "sco2"};
bool outside_velocity_window(double speed, const double (&window)[2]) {
    return speed < window[0] - data::hx_velocity_absolute_tolerance
        || speed > window[1] + data::hx_velocity_absolute_tolerance;
}
bool at_geometry(ArrayView<const double> values, double target) {
    for (std::size_t i = 0; i < values.size; ++i) {
        const double value = values[i];
        if (!(std::abs(value - target) <= data::hx_geometry_absolute_tolerance)) return false;
    }
    return true;
}
double interpolate(double x, const double* values) {
    const auto& nodes = data::air_t_nodes;
    if (std::isnan(x)) return x;
    if (x <= nodes.front()) return values[0];
    if (x >= nodes.back()) return values[nodes.size() - 1];
    const auto index = static_cast<std::size_t>(std::upper_bound(nodes.begin(), nodes.end(), x) - nodes.begin() - 1);
    if (x == nodes[index]) return values[index];
    const double slope = (values[index + 1] - values[index]) / (nodes[index + 1] - nodes[index]);
    double result = slope * (x - nodes[index]) + values[index];
    if (std::isnan(result)) {
        result = slope * (x - nodes[index + 1]) + values[index + 1];
        if (std::isnan(result) && values[index] == values[index + 1]) result = values[index];
    }
    return result;
}
double air_specimen_sf(std::uint32_t topology, double cell, double wall) {
    const double low = interpolate(wall, data::air_sf[topology][0]);
    const double high = interpolate(wall, data::air_sf[topology][1]);
    return low + (cell - data::air_L_nodes.front()) * (high - low)
               / (data::air_L_nodes.back() - data::air_L_nodes.front());
}
double gyroid_air_hx_sf(double cell, double wall) {
    // ASSUMP-AIR-SF-GEOM-TRANSFER: use the same HX/specimen ratio for all cell geometries.
    const auto table = [](double length, double thickness) {
        return air_specimen_sf(1, std::clamp(length, data::air_L_nodes.front(), data::air_L_nodes.back()),
                                  std::clamp(thickness, data::air_t_nodes.front(), data::air_t_nodes.back()));
    };
    const double ratio = data::hx_sf[0][1] / table(data::hx_geometry_mm[0], data::hx_geometry_mm[1]);
    return table(cell, wall) * ratio;
}
template<class Nodes> bool inside_cfd_bounds(double value, const Nodes& nodes) {
    if (!std::isfinite(value)) return false;
    const double tolerance = data::df_bracket_relative_tolerance * std::max(1., std::abs(value));
    return value >= nodes.front() - tolerance && value <= nodes.back() + tolerance;
}
}  // namespace

std::vector<double> gyroid_air_hx_sf_batch(ArrayView<const double> lengths_mm,
    ArrayView<const double> walls_mm) {
    if (lengths_mm.size != walls_mm.size)
        throw std::invalid_argument("Gyroid air HX scale fields must have matching extents");
    if (lengths_mm.size && (!lengths_mm.data || !walls_mm.data))
        throw std::invalid_argument("nonempty Gyroid air HX scale input is null");
    std::vector<double> output(lengths_mm.size);
    for (std::size_t i = 0; i < lengths_mm.size; ++i) {
        if (!inside_cfd_bounds(lengths_mm[i], data::df_L_nodes)
            || !inside_cfd_bounds(walls_mm[i], data::df_t_nodes))
            throw std::invalid_argument(std::string("geometry is outside the fixed sCO2 CFD grid: ")
                                        + data::fixed_geometry_limits);
        output[i] = gyroid_air_hx_sf(lengths_mm[i], walls_mm[i]);
    }
    return output;
}

DfSelection df_select_per_cell_hx(std::uint32_t topology, std::uint32_t fluid,
    ArrayView<const double> lengths_mm, ArrayView<const double> walls_mm, double speed) {
    if (topology != 1 || fluid > 1)
        throw DfExperimentError("per_cell_hx_transfer supports Gyroid air/water only", false);
    if (!lengths_mm.size || lengths_mm.size != walls_mm.size || !lengths_mm.data || !walls_mm.data)
        throw DfExperimentError("per_cell_hx_transfer requires nonempty matching L/t fields", false);
    for (std::size_t i = 0; i < lengths_mm.size; ++i) {
        if (!inside_cfd_bounds(lengths_mm[i], data::df_L_nodes)
            || !inside_cfd_bounds(walls_mm[i], data::df_t_nodes))
            throw DfExperimentError("per_cell_hx_transfer requires L/t inside the CFD table", false);
    }
    if (!(std::isfinite(speed) && speed > 0.))
        throw DfExperimentError("HX experiment calibration requires finite positive inlet velocity", false);
    const bool geometry = at_geometry(lengths_mm, data::hx_geometry_mm[0])
                       && at_geometry(walls_mm, data::hx_geometry_mm[1]);
    DfSelection selected{};
    selected.branch = 1;
    selected.campaign = fluid == 0 ? 2u : 1u;
    selected.scope = 1;
    selected.flags = TPMSHX_DF_FLAG_HX | (!geometry ? TPMSHX_DF_FLAG_GEOMETRY_TRANSFER : 0u);
    selected.scale_K = 1.;
    selected.scale_F = fluid == 0 ? 1. : data::hx_sf[1][1];
    for (std::size_t i = 0; i < 2; ++i) {
        selected.application_u[i] = data::application_u[fluid][1][i];
        selected.calibration_u[i] = data::calibration_u[fluid][1][i];
        selected.runtime_u[i] = data::runtime_u[fluid][1][i];
    }
    if (outside_velocity_window(speed, selected.application_u)) {
        const auto& window = data::application_u[fluid][1];
        throw DfExperimentError(std::string(fluid_names[fluid]) + " HX experiment calibration requires "
            + significant(window[0], 6) + "<=u<=" + significant(window[1], 6)
            + " m/s for Gyroid; got " + decimal(speed), true);
    }
    if (outside_velocity_window(speed, selected.runtime_u))
        selected.flags |= TPMSHX_DF_FLAG_VELOCITY_EXTRAP;
    return selected;
}

std::uint32_t df_experiment_scope(std::uint32_t topology, std::uint32_t fluid_a,
    std::uint32_t fluid_b, std::uint32_t geometry_mode, bool symmetric,
    double cell, double wall, ArrayView<const double> domain) {
    const bool transfer = geometry_mode == 1 && topology == 1 && fluid_a == 0 && fluid_b == 1
        && at_geometry({&cell, 1}, data::hx_geometry_mm[0])
        && at_geometry({&wall, 1}, data::hx_geometry_mm[1]);
    const bool layout = geometry_mode == 0 || transfer || (fluid_a == 3 && fluid_b == 3);
    bool campaign = symmetric && (domain.size == 2 || domain.size == 3);
    for (std::size_t axis = 0; campaign && axis < domain.size; ++axis) {
        const double length = domain[axis], target = data::hx_domain_m[axis];
        campaign = std::isfinite(length)
            && std::abs(length - target) <= 1e-9 * std::max(std::abs(length), std::abs(target));
    }
    std::uint32_t scope = 0;
    if (transfer) scope |= TPMSHX_DF_HX_TRANSFER;
    if (layout) scope |= TPMSHX_DF_EXPERIMENT_LAYOUT;
    if (campaign) scope |= TPMSHX_DF_HX_DOMAIN;
    if (symmetric) scope |= TPMSHX_DF_SYMMETRIC;
    return scope;
}

std::string decimal(double value) {
    if (std::isnan(value)) return "nan";
    if (std::isinf(value)) return value<0.?"-inf":"inf";
    char buffer[64];
    const auto converted=std::to_chars(buffer,buffer+sizeof(buffer),value,std::chars_format::scientific);
    if (converted.ec!=std::errc{}) throw std::runtime_error("cannot format preparation value");
    std::string text(buffer,converted.ptr);
    const auto e=text.find('e');
    const int exponent=std::stoi(text.substr(e+1));
    if (exponent < -4 || exponent>=16) return text;
    const bool negative=text.front()=='-';
    std::string digits=text.substr(negative?1:0,e-(negative?1:0));
    const auto point=digits.find('.');
    if (point!=std::string::npos) digits.erase(point,1);
    const int position=exponent+1;
    if (position<=0) digits="0."+std::string(static_cast<std::size_t>(-position),'0')+digits;
    else if (static_cast<std::size_t>(position)>=digits.size())
        digits+=std::string(static_cast<std::size_t>(position)-digits.size(),'0')+".0";
    else digits.insert(static_cast<std::size_t>(position),1,'.');
    return (negative?"-":"")+digits;
}
std::string significant(double value,int precision) {
    std::ostringstream stream;stream.imbue(std::locale::classic());
    stream<<std::setprecision(precision)<<value;
    return stream.str();
}
std::string experimental_domain_error(std::size_t side) {
    return "experimental calibration side "+std::string(side?"B":"A")+
        " is HX-effective and requires delta=0 with the matching 0.182 x 0.042 x 0.042 m campaign domain";
}
std::string experimental_symmetry_error(std::size_t side) {
    return "experimental calibration side "+std::string(side?"B":"A")+
        " is HX-effective and requires delta=0";
}

QuickDragSelection df_quick_side_selection(std::uint32_t topology, std::uint32_t fluid,
    double cell_length_mm, double wall_thickness_mm) {
    QuickDragSelection out{};
    out.campaign = data::cfd_campaign;
    out.scope = data::cfd_scope;
    if (topology > 1) {
        out.reason = "experiment correction supports Diamond/Gyroid only";
        return out;
    }
    if (!std::isfinite(cell_length_mm) || !std::isfinite(wall_thickness_mm)) {
        out.reason = "geometry parameters must be finite";
        return out;
    }
    if (fluid == 2) {
        out.reason = "sCO2 experimental calibration requires the 7/0.6 mm campaign domain; quick design stays smooth";
        return out;
    }
    if (fluid == 3) {
        out.reason = "CO2 user factors modify K, cF, and Nu rather than inertial-only cF; quick design stays smooth";
        return out;
    }
    if (fluid > 1) {
        out.reason = "no approved experiment calibration for fluid; quick design stays smooth";
        return out;
    }
    const bool at_hx = at_geometry({&cell_length_mm, 1}, data::hx_geometry_mm[0])
                    && at_geometry({&wall_thickness_mm, 1}, data::hx_geometry_mm[1]);
    if (fluid == 1) {
        if (cell_length_mm < data::df_L_nodes.front() || cell_length_mm > data::df_L_nodes.back()
            || wall_thickness_mm < data::df_t_nodes.front() || wall_thickness_mm > data::df_t_nodes.back()) {
            out.reason = "water geometry outside CFD table; quick design stays smooth";
            return out;
        }
        out.supported = true;
        out.geometry_transfer = !at_hx;
        out.scale_F = data::hx_sf[1][topology];
        out.campaign = "water-air-hx-7-6";
        out.scope = "HX-effective";
        return out;
    }
    if (at_hx || topology == 1) {
        out.supported = true;
        out.geometry_transfer = !at_hx;
        out.scale_F = at_hx ? data::hx_sf[0][topology] : gyroid_air_hx_sf(cell_length_mm, wall_thickness_mm);
        out.campaign = topology == 1 ? data::hx_air_calibration[0][1] : "water-air-hx-7-6";
        out.scope = "HX-effective";
        return out;
    }
    if (cell_length_mm < data::air_L_nodes.front() || cell_length_mm > data::air_L_nodes.back()
        || wall_thickness_mm < data::air_t_nodes.front() || wall_thickness_mm > data::air_t_nodes.back()) {
        out.reason = "air geometry outside calibrated 6-8 mm / 0.3-0.5 mm table and 7/0.6 HX; quick design stays smooth";
        return out;
    }
    out.supported = true;
    out.scale_F = air_specimen_sf(topology, cell_length_mm, wall_thickness_mm);
    out.campaign = "air-specimen-friction";
    out.scope = "core-calibrated";
    return out;
}

DfSelection df_select(std::uint32_t topology, std::uint32_t fluid, bool transfer,
    ArrayView<const double> lengths, ArrayView<const double> walls,
    ArrayView<const double> velocity, bool has_velocity, bool hx_design) {
    if (transfer && (topology != 1 || fluid > 1))
        throw std::invalid_argument("HX trend extrapolation is limited to Gyroid air/water");
    if (topology > 1) throw std::invalid_argument("experiment correction supports Diamond/Gyroid only");
    if (fluid > 2) throw std::invalid_argument("no approved experiment calibration for fluid");
    const bool geometry = at_geometry(lengths, data::hx_geometry_mm[0])
                       && at_geometry(walls, data::hx_geometry_mm[1]);
    DfSelection selected{};
    selected.scale_K = 1.;
    // A specimen query keeps its own table, even if the caller supplies a speed.
    const bool air_geometry_transfer = hx_design && !transfer && fluid == 0 && topology == 1 && !geometry;
    if (air_geometry_transfer && (lengths.size != 1 || walls.size != 1
            || !std::isfinite(lengths[0]) || !std::isfinite(walls[0])))
        throw std::invalid_argument("Gyroid air HX transfer requires a single finite cell geometry");
    if (!transfer && fluid == 0 && !geometry && !air_geometry_transfer) {
        selected.campaign = 0;
        selected.scope = 0;
        return selected;
    }
    const bool water_geometry_transfer = !transfer && fluid == 1 && !geometry;
    if (!geometry && !water_geometry_transfer && !air_geometry_transfer)
        throw std::invalid_argument(std::string(fluid_names[fluid])
            + " HX experiment calibration is valid only for the matching D/G-7-6 geometry (L=7 mm, t=0.6 mm)");
    if (water_geometry_transfer) {
        for (std::size_t i = 0; i < lengths.size; ++i)
            if (!std::isfinite(lengths[i]) || lengths[i] < data::df_L_nodes.front() || lengths[i] > data::df_L_nodes.back())
                throw std::invalid_argument("water HX geometry transfer requires L/t inside the CFD table");
        for (std::size_t i = 0; i < walls.size; ++i)
            if (!std::isfinite(walls[i]) || walls[i] < data::df_t_nodes.front() || walls[i] > data::df_t_nodes.back())
                throw std::invalid_argument("water HX geometry transfer requires L/t inside the CFD table");
    }
    if (!has_velocity)
        throw std::invalid_argument(std::string(fluid_names[fluid])
            + " HX experiment calibration requires inlet velocity");
    for (std::size_t i = 0; i < velocity.size; ++i) {
        const double speed = velocity[i];
        if (!(std::isfinite(speed) && speed > 0.))
            throw std::invalid_argument("HX experiment calibration requires finite positive inlet velocity");
    }
    selected.branch = 1;
    selected.campaign = fluid == 2 ? 3u : (fluid == 0 && topology == 1 ? 2u : 1u);
    selected.scope = 1;
    selected.flags = TPMSHX_DF_FLAG_HX
        | (transfer ? TPMSHX_DF_FLAG_CONTINUOUS_TRANSFER : 0u)
        | (water_geometry_transfer || air_geometry_transfer ? TPMSHX_DF_FLAG_GEOMETRY_TRANSFER : 0u);
    selected.scale_F = air_geometry_transfer ? gyroid_air_hx_sf(lengths[0], walls[0]) : data::hx_sf[fluid][topology];
    for (std::size_t i = 0; i < 2; ++i) {
        selected.application_u[i] = data::application_u[fluid][topology][i];
        selected.calibration_u[i] = data::calibration_u[fluid][topology][i];
        selected.runtime_u[i] = data::runtime_u[fluid][topology][i];
    }
    for (std::size_t i = 0; i < velocity.size; ++i) {
        const double speed = velocity[i];
        if (!transfer && outside_velocity_window(speed, selected.application_u))
            throw VelocityOutsideWindow();
        if (outside_velocity_window(speed, selected.runtime_u)) selected.flags |= TPMSHX_DF_FLAG_VELOCITY_EXTRAP;
    }
    return selected;
}

std::vector<DfPair> df_scales(std::uint32_t topology, const DfSelection& selected,
    ArrayView<const double> lengths, ArrayView<const double> walls) {
    if (topology > 1 || selected.branch > 1 || lengths.size != walls.size)
        throw std::invalid_argument("correction fields or selection are invalid");
    std::vector<DfPair> result(lengths.size);
    if (selected.branch) {
        for (auto& value : result) value = {selected.scale_K, selected.scale_F};
        return result;
    }
    for (std::size_t i = 0; i < lengths.size; ++i)
        if (!std::isfinite(lengths[i]) || lengths[i] < data::air_L_nodes.front() || lengths[i] > data::air_L_nodes.back()
            || !std::isfinite(walls[i]) || walls[i] < data::air_t_nodes.front() || walls[i] > data::air_t_nodes.back())
            throw std::invalid_argument("air experiment calibration is valid only for core specimens inside 6<=L<=8 mm and 0.3<=t<=0.5 mm; t=0.6 is not an experiment-supported extrapolation");
    for (std::size_t i = 0; i < lengths.size; ++i) {
        const double low = interpolate(walls[i], data::air_sf[topology][0]);
        const double high = interpolate(walls[i], data::air_sf[topology][1]);
        result[i] = {1., low + (lengths[i] - data::air_L_nodes.front()) * (high - low)
                           / (data::air_L_nodes.back() - data::air_L_nodes.front())};
    }
    return result;
}

std::pair<DfSelection,DfPair> df_experiment_side(std::uint32_t topology,std::uint32_t fluid,
    double cell,double wall,double speed,bool transfer) {
    try {
        const auto selected=df_select(topology,fluid,transfer,{&cell,1},{&wall,1},{&speed,1},true,true);
        if (selected.branch) return {selected,{selected.scale_K,selected.scale_F}};
        return {selected,df_scales(topology,selected,{&cell,1},{&wall,1}).front()};
    } catch (const VelocityOutsideWindow&) {
        const auto& window=data::application_u[fluid][topology];
        throw DfExperimentError(std::string(fluid_names[fluid])+" HX experiment calibration requires "+
            significant(window[0],6)+"<=u<="+significant(window[1],6)+" m/s for "+
            (topology?"Gyroid":"Diamond")+"; got "+decimal(speed),true);
    } catch (const std::invalid_argument& error) {
        throw DfExperimentError(error.what(),false);
    }
}

std::vector<double> df_apply_scale(ArrayView<const double> base,
    ArrayView<const double> scale, bool prepared_scalar_factor) {
    if (base.size != scale.size) throw std::invalid_argument("correction fields must have matching extents");
    if (prepared_scalar_factor) {
        for (std::size_t i = 0; i < scale.size; ++i) {
            const double value = scale[i];
            if (!(std::isfinite(value) && value > 0.))
                throw std::invalid_argument("prepared experimental correction requires positive finite scalar factors");
        }
    }
    std::vector<double> output(base.size);
    for (std::size_t i = 0; i < base.size; ++i) output[i] = base[i] * scale[i];
    return output;
}

DfPair df_co2_factors() { return {1. / data::co2_pressure_multiplier, data::co2_pressure_multiplier}; }

}  // namespace tpmshx::preparation
