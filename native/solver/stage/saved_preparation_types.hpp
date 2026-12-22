#pragma once

#include "tpmshx/preparation_types.hpp"
#include "tpmshx/preparation_df_types.hpp"

#define TPMSHX_PREPARATION_CASE_ABI_VERSION 1u

struct tpmshx_grid_port_v1 {
    std::int32_t direction;
    std::uint32_t active;
    double values[2][4];
    std::uint32_t present[2][4]; /* center, width, second center, second width. */
};

struct tpmshx_preparation_port_2d_v1 {
    std::int32_t direction;
    double inlet_center_m, inlet_width_m, outlet_center_m, outlet_width_m;
    std::uint32_t uniform_inlet;
};
struct tpmshx_preparation_inlet_2d_v1 {
    std::uint32_t fluid;
    double velocity_m_s, temperature_K, pressure_Pa;
    tpmshx_preparation_port_2d_v1 port;
    std::uint32_t have_mass_flow;
    double mass_flow_kg_s;
};
struct tpmshx_preparation_array_v1 { const double* data; std::size_t size; };
struct tpmshx_preparation_text_v1 { const char* data; std::size_t size; };
struct tpmshx_preparation_text_field_v2 { tpmshx_preparation_text_v1 key, value; };
struct tpmshx_preparation_sco2_nu_v2 {
    std::uint32_t mode, have_alpha[2];
    double alpha[2];
    tpmshx_preparation_text_v1 parameter_version, source, applicability;
};
struct tpmshx_preparation_case_input_2d_v1 {
    std::uint32_t abi_version;
    std::size_t struct_size;
    double length_m, height_m;
    std::size_t requested_nx, requested_ny;
    std::uint32_t port_wall_refine, topology;
    double cell_length_mm, wall_thickness_mm, solid_conductivity_W_mK, delta_levelset;
    tpmshx_preparation_inlet_2d_v1 sides[2];
    std::uint32_t have_physical_depth, geometry_mode, df_mode;
    double physical_depth_m;
    tpmshx_preparation_sco2_nu_v2 sco2_nu;
};
struct tpmshx_preparation_case_options_v1 {
    std::uint32_t abi_version;
    std::size_t struct_size;
    /* have_chi: 0=fitted, 1=explicit value, 2=failed host conversion. */
    std::uint32_t have_chi, allow_extrapolation;
    double chi;
};
struct tpmshx_preparation_event_v1 {
    std::uint32_t kind;
    tpmshx_preparation_text_v1 logger, message;
    std::uint32_t floating_event;
};
struct tpmshx_preparation_inlet_properties_v1 {
    double rho, mu, k_f, cp, pr, re, nu;
    double permeability_m2, forchheimer_per_m, pressure_gradient_Pa_m;
    double surface_transfer_W_m2K, fluid_conductivity_W_mK, solid_conductivity_W_mK;
};
struct tpmshx_preparation_drag_evidence_v1 {
    tpmshx_preparation_df_summary_v1 base_permeability, base_forchheimer, applied_permeability, applied_forchheimer;
    double scale_permeability, scale_forchheimer;
    tpmshx_preparation_text_v1 campaign, scope;
};
struct tpmshx_preparation_side_2d_v1 {
    tpmshx_preparation_inlet_2d_v1 inlet;
    tpmshx_preparation_inlet_properties_v1 properties;
    double seed_permeability_m2, seed_forchheimer_per_m;
    tpmshx_preparation_array_v1 cross_widths, stream_widths, row_permeability, row_forchheimer;
    tpmshx_preparation_array_v1 permeability, forchheimer;
    tpmshx_preparation_array_v1 inlet_geometry, outlet_geometry, inlet_profile, outlet_profile, outlet_u_fraction;
    double inlet_bounds[2], outlet_bounds[2];
    tpmshx_preparation_drag_evidence_v1 drag_evidence;
};
struct tpmshx_preparation_range_sample_v1 {
    std::uint32_t have_finite;
    double minimum, maximum;
    std::size_t minimum_index, maximum_index, low, high, size, nonfinite;
};
struct tpmshx_preparation_range_v1 {
    const tpmshx_preparation_text_v1* source;
    std::size_t source_count;
    tpmshx_preparation_text_v1 side, stage, layout, label, quantity, unit;
    double bounds[2];
    const std::size_t* shape;
    std::size_t rank;
    tpmshx_preparation_range_sample_v1 sample, last;
};
struct tpmshx_preparation_model_ref_v1 {
    tpmshx_preparation_text_v1 name, version, side;
};
struct tpmshx_preparation_drag_selection_v2 {
    std::uint32_t have_selection;
    tpmshx_preparation_df_selection_v1 selection;
    tpmshx_preparation_text_v1 application_scope, fluid;
    const tpmshx_preparation_text_field_v2* calibration;
    std::size_t calibration_count;
};
struct tpmshx_preparation_co2_model_v2 {
    std::uint32_t active, sides[2];
    tpmshx_preparation_text_v1 version, application_version, pressure_model;
    double pressure_multiplier, scale_K, scale_F, nu_multiplier, nu_floor_multiplier;
    tpmshx_preparation_text_v1 correction_source, property_model, common_geometry;
    double re_range[2], pr_range[2];
};
/* Flat prepared 2D sub-record. All views are borrowed from the outer result owner. */
struct tpmshx_preparation_case_2d_v1 {
    std::uint32_t abi_version;
    std::size_t struct_size;
    tpmshx_preparation_case_input_2d_v1 input;
    tpmshx_preparation_case_options_v1 options;
    std::size_t nx, ny;
    tpmshx_preparation_array_v1 dx, dy, x_edges, y_edges, x_breaks, y_breaks;
    double epsilon, epsilon_a, epsilon_b, area_density_per_m, hydraulic_diameter_m;
    double uniform_solid_conductivity, hydraulic_radius_m, cell_length_m, wall_thickness_m, split_a;
    tpmshx_preparation_array_v1 cell_length, wall_thickness, total_porosity, solid_conductivity, hydraulic_radius;
    tpmshx_preparation_side_2d_v1 sides[2];
    tpmshx_preparation_model_ref_v1 models[4];
    const tpmshx_preparation_range_v1* ranges;
    std::size_t range_count;
    const std::uint32_t* range_bounds_list;
    const tpmshx_preparation_text_v1* warnings;
    std::size_t warning_count;
    const tpmshx_preparation_event_v1* events;
    std::size_t event_count;
    tpmshx_preparation_sco2_nu_v2 sco2_nu;
    tpmshx_preparation_text_v1 sco2_nu_model_version, sco2_nu_interpretation;
    double sco2_nu_coefficients[2][3];
    tpmshx_preparation_drag_selection_v2 drag[2];
    tpmshx_preparation_co2_model_v2 co2;
    const tpmshx_preparation_text_v1* notices;
    std::size_t notice_count;
};
struct tpmshx_preparation_failure_cause_v2 { std::uint32_t kind; char message[4096]; };
struct tpmshx_preparation_case_failure_v2 {
    std::uint32_t abi_version;
    std::size_t struct_size;
    std::uint32_t kind, side, have_property, cause_count;
    tpmshx_property_failure_v1 property;
    tpmshx_preparation_failure_cause_v2 causes[2];
};
struct tpmshx_preparation_flow_evidence_v3 {
    const tpmshx_preparation_range_v1* ranges;
    std::size_t range_count;
    const std::uint32_t* range_bounds_list;
    const tpmshx_preparation_text_v1* warnings;
    std::size_t warning_count;
    const tpmshx_preparation_event_v1* events;
    std::size_t event_count;
};
