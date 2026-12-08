#include "saved_volume.hpp"
#include "stage_algorithms.hpp"
#include "stage_capture_3d.hpp"
#include "stage_saved_models.hpp"
#include "buffer_checks.hpp"
#include "enthalpy_c_views.hpp"
#include "tpmshx/grid.hpp"
#include "tpmshx/model_coefficients.hpp"
#include "tpmshx/simple_convergence.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace tpmshx::stages {
namespace {
namespace boundary = tpmshx::solver::buffers;
namespace grid = tpmshx::grid;
void flag(uint32_t value) {
    if (value > 1) throw std::invalid_argument("3D stage option flags require 0 or 1");
}
size_t count(tpmshx_stage_size_option_v1 option, size_t fallback) {
    flag(option.present); return option.present ? option.value : fallback;
}
double number(tpmshx_stage_double_option_v1 option, double fallback) {
    flag(option.present); return option.present ? option.value : fallback;
}
double f2_tolerance(tpmshx_stage_double_option_v1 option, double fallback) {
    const double value = number(option, fallback);
    return value == 0. ? fallback : value;
}
uint32_t choice(VolumeUintOption option, uint32_t fallback, uint32_t maximum = 1) {
    flag(option.present);
    if (option.present && option.value > maximum) throw std::invalid_argument("invalid 3D stage resolved mode");
    return option.present ? option.value : fallback;
}
VolumeArray view(tpmshx_preparation_array_v1 array) { return {array.data, array.size}; }
grid::Port port(const tpmshx_grid_port_v1& source) {
    flag(source.active); grid::Port result{source.direction, source.active != 0, {}};
    for (size_t end = 0; end < 2; ++end) {
        std::optional<double>* values[]{&result.ends[end].center, &result.ends[end].width,
            &result.ends[end].center2, &result.ends[end].width2};
        for (size_t i = 0; i < 4; ++i) {
            flag(source.present[end][i]);
            if (source.present[end][i]) *values[i] = source.values[end][i];
        }
    }
    return result;
}
void validate_saved_3d(const SavedVolume& saved, VolumeInput& input) {
    const auto cells = boundary::product(boundary::product(input.shape[0], input.shape[1]), input.shape[2]);
    if (!cells) throw std::invalid_argument("saved 3D grid requires positive counts");
    for (size_t axis = 0; axis < 3; ++axis) {
        const auto widths = input.widths[axis];
        if (widths.size != input.shape[axis]) throw std::invalid_argument("prepared 3D count and grid disagree");
        double length = 0.;
        for (size_t i = 0; i < widths.size; ++i) {
            if (!std::isfinite(widths.data[i]) || widths.data[i] <= 0.)
                throw std::invalid_argument("invalid prepared grid widths");
            length += widths.data[i];
        }
        const double target = saved.lengths_m[axis];
        if (!std::isfinite(target) || !std::isfinite(length) || std::abs(length - target) > 1e-15 + 1e-12 * std::abs(target))
            throw std::invalid_argument(std::string("prepared ") + "xyz"[axis] + " grid does not cover the physical domain");
    }
    if (saved.df_mode > 1) throw std::invalid_argument("unknown saved D-F mode");
    if (input.topology > 1) throw std::invalid_argument("unsupported saved 3D topology");
    validate_saved_models(saved.models, saved.sco2_nu, saved.resource_nu,
        saved.resource_fluids, saved.resource_topology, {input.sides[0].fluid, input.sides[1].fluid}, input.topology, true);
    for (size_t s = 0; s < 2; ++s) {
        const auto& axes = saved.axes[s]; auto& side = input.sides[s];
        side.sco2_nusselt_multiplier = saved.sco2_nu.mode ? saved.sco2_nu.alpha[input.topology] : 1.;
        const auto label = std::string("prepared fluid ") + (s ? "B" : "A");
        const auto direction = axes.port.direction;
        flag(axes.port.active);
        if (!axes.port.active && s && !input.solve_b) continue;
        if (!axes.port.active || direction < 0 || direction > 5 || side.direction != static_cast<uint32_t>(direction)
            || side.solver_axes[1] != static_cast<uint32_t>(direction / 2))
            throw std::invalid_argument(label + " direction and axis map disagree");
        if (axes.reverse != direction % 2) throw std::invalid_argument(label + " reverse direction disagrees");
        for (size_t i = 0; i < 3; ++i) {
            const auto axis = side.solver_axes[i];
            if (axis > 2 || axes.solver_to_real[axis] != static_cast<int32_t>(i))
                throw std::invalid_argument(label + " axis permutation disagrees with physical axes");
            const auto width = input.widths[axis]; const auto copy = axes.widths[i];
            if (copy.size != width.size || !std::equal(copy.data, copy.data + copy.size, width.data))
                throw std::invalid_argument(label + " axis widths disagree with grid");
            if (axes.counts[i] != width.size) throw std::invalid_argument(label + " axis count disagrees with grid");
            if (axes.solver_counts[i] != axes.counts[i] || axes.solver_lengths[i] != axes.lengths[i]
                || axes.lengths[i] != saved.lengths_m[axis])
                throw std::invalid_argument(label + " solver geometry and axis map disagree");
        }
        const auto cross1 = axes.widths[0], cross2 = axes.widths[2];
        const auto physical_port = port(axes.port);
        const auto plane_size = boundary::product(cross1.size, cross2.size);
        double depth = 0.; for (size_t i = 0; i < cross2.size; ++i) depth += cross2.data[i];
        const auto rectangles = grid::rectangles(physical_port, depth);
        for (size_t end = 0; end < 2; ++end) {
            const auto mask = end ? side.outlet_opening : side.inlet_opening;
            if (mask.size != plane_size || !std::all_of(mask.data, mask.data + mask.size,
                    [](double x) { return x >= 0. && x <= 1.; }))
                throw std::invalid_argument(std::string("invalid ") + label + " opening mask");
            auto* rect = end ? side.outlet_rectangle : side.inlet_rectangle;
            for (size_t i = 0; i < 4; ++i) rect[i] = rectangles[end * 4 + i];
        }
    }
    flag(saved.have_z_controls);
    if (saved.design_mode > 2) throw std::invalid_argument("unsupported prepared 3D design mode");
    if (saved.design_mode == 2 && !saved.have_z_controls)
        throw std::invalid_argument("continuous_xyz requires recorded 3D control inputs");
    const VolumeArray fields[]{input.cell_length, view(saved.wall_thickness_m), input.epsilon,
        input.permeability, input.forchheimer, input.epsilon_a, input.epsilon_b, input.solid_conductivity};
    const char* names[]{"L_field_m", "t_field_m", "eps_arr", "K_m2", "cF_per_m", "eps_A", "eps_B", "K_ss"};
    const double references[]{saved.nominal_cell_length_mm, saved.nominal_wall_thickness_mm, saved.nominal_porosity};
    for (size_t index = 0; index < 8; ++index) {
        const auto field = fields[index]; const std::string name = names[index];
        if (field.size != cells && !(index == 1 && field.size == 1))
            throw std::invalid_argument("prepared design field " + name + " does not match the grid");
        const double expected = index < 2 ? references[index] * 1e-3 : index == 2 ? references[index] : 0.;
        for (size_t i = 0; i < field.size; ++i) {
            const auto value = field.data[i];
            if (!std::isfinite(value) || value <= 0.)
                throw std::invalid_argument("prepared design field " + name + " must be finite and positive");
            if ((index == 2 || index == 5 || index == 6) && value >= 1.)
                throw std::invalid_argument("prepared porosity " + name + " must be below one");
            if (saved.design_mode == 0 && index < 3) {
                if (!std::isfinite(expected) || expected != value)
                    throw std::invalid_argument("uniform design field " + name + " disagrees with scalar input");
            }
            if (saved.design_mode == 0 && (index == 3 || index == 4) && value != field.data[0])
                throw std::invalid_argument("uniform design field " + name + " must be uniform");
            if (saved.design_mode == 1 && index < 5 && value != field.data[i - i % input.shape[2]])
                throw std::invalid_argument("3D design field " + name + " must be an xy extrusion");
        }
    }
}

struct Controls3D {
    VolumeControl values{};
    tpmshx_energy_options_v2 energy{};
    const tpmshx_energy_options_v2* energy_pointer = nullptr;
    tpmshx_model_h_iteration_options_v1 model_h{};
    const tpmshx_model_h_iteration_options_v1* model_h_pointer = nullptr;
    Controls3D(const VolumeRequest& r, const VolumeHostControl& host, const VolumeInput& input) {
        const auto selected = r.energy ? *r.energy : tpmshx::default_stage_energy_options();
        tpmshx_energy_effective_settings_v1 defaults{};
        if (full_enthalpy_defaults(3, selected.algorithm,
                input.sides[0].fluid == 1 || input.sides[1].fluid == 1, &defaults))
            throw std::invalid_argument("invalid native full enthalpy defaults request");
        tpmshx::energy_algorithm(selected);
        flag(r.require_enthalpy_update_on_temperature);
        const bool strict = r.require_enthalpy_update_on_temperature || r.energy_coupled_tolerance.present
            || r.energy_equation_tolerance.present;
        model_h = r.model_h;
        if (model_h.max_iterations || model_h.temperature_tolerance || model_h.q_relative_tolerance) {
            if (strict || r.energy_iterations.present || r.energy_sweeps.present || r.energy_omega.present
                    || r.energy_update_tolerance.present)
                throw std::invalid_argument("model-h iteration controls cannot be combined with EOS controls");
            model_h_pointer = &model_h;
        }
        if (r.convergence_mode && std::strcmp(r.convergence_mode, "f2"))
            throw std::invalid_argument("convergence_mode must be 'f2'; the legacy mass/velocity exit has been retired");
        admit_volume_flow(r.use_anderson);
        auto& c = values;
        c.max_outer = count(r.max_outer_ltne, 12); c.initial_simple_iterations = count(r.max_iter_simple, 2000);
        c.warm_simple_iterations = count(r.max_iter_simple, 600);
        c.outer_temperature_tolerance = number(r.outer_tol_K, tpmshx::model_coefficients::outer_tol_K);
        c.pressure_shooting = choice(r.pressure_shooting, 1); c.variable_rho_cp = choice(r.variable_rho_cp, 1);
        c.conservative = choice(r.conservative, 1); c.strict_mass_balance = choice(r.strict_mass_balance, 1);
        c.force_cell_centered = choice(r.force_cell_centered, 1); c.refined_port_energy = choice(r.refined_port_energy, 0);
        const auto cells = boundary::product(boundary::product(input.shape[0], input.shape[1]), input.shape[2]);
        const bool true_h = input.solve_b && (input.sides[0].fluid >= 2 || input.sides[1].fluid >= 2);
        const bool uses_coupled_model_h = !true_h
            && (input.shape[2] == 1
                || (c.variable_rho_cp && input.solve_b && c.conservative)
                || (!c.conservative && c.force_cell_centered));
        if (uses_coupled_model_h) {
            // Coupled Model-H routes (3D and Nz=1 delegate) ignore old sweep budget, relaxation, and red-black settings.
            c.thermal_iterations = model_h.max_iterations ? model_h.max_iterations : 100u;
            c.thermal_relaxation = 1.;
            c.red_black_energy = 0;
        } else {
            c.thermal_iterations = count(r.thermal_iterations, 20000);
            c.thermal_relaxation = number(r.thermal_relaxation, .7);
            c.red_black_energy = cells > 30000 && !(selected.algorithm && true_h);
        }
        c.sco2_local_pressure_a = choice(r.sco2_local_pressure_a, 0); c.coarse_bootstrap = choice(r.coarse_bootstrap, 0);
        c.coarse_iterations = count(r.coarse_iterations, 200);
        c.envelope_mode = choice(r.envelope_mode, 0, 2);
        flag(r.solid_seed_K.present); c.has_initial_solid_temperature = r.solid_seed_K.present;
        c.initial_solid_temperature = number(r.solid_seed_K, 0.);
        c.simple = {2000, 1, 100, number(r.simple_velocity_relaxation, .5), .2, .3, 0.,
            tpmshx::model_coefficients::envelope_r_air, .05, 1, 1, 0,
            choice(r.adaptive_pressure_tolerance, 1), choice(r.track_momentum, 0),
            cells >= count(r.parallel_threshold, 200000) ? 1u : 0u,
            {f2_tolerance(r.mom_tol, 1e-4), f2_tolerance(r.mass_local_tol, 1e-6), f2_tolerance(r.mass_global_tol, 1e-6),
             tpmshx::simple_f2_backflow_maximum, 1e-4, 1e-3, 2, 5, 60}};
        c.enthalpy_iterations = count(r.energy_iterations, defaults.max_iterations);
        c.enthalpy_sweeps = count(r.energy_sweeps, defaults.sweeps); c.enthalpy_omega = number(r.energy_omega, defaults.omega);
        c.enthalpy_update_tolerance = number(r.energy_update_tolerance, defaults.update_tolerance);
        c.table_directory = host.table_directory;
        energy = {selected.algorithm, selected.temperature_update_tolerance,
            number(r.energy_coupled_tolerance, defaults.coupled_energy_tolerance),
            number(r.energy_equation_tolerance, defaults.equation_energy_tolerance), r.require_enthalpy_update_on_temperature};
        if ((true_h || strict) && !model_h_pointer) energy_pointer = &energy;
        if (!host.cpu_threads || !host.result_id)
            throw std::invalid_argument("3D stage requires a positive CPU limit and result label");
    }
};
}  // namespace

void admit_volume_flow(uint32_t use_anderson) {
    flag(use_anderson);
    if (use_anderson)
        throw std::invalid_argument("use_anderson=True in SIMPLE has been retired; disable TPMSHX_PHASE_B/use_anderson");
}

struct SavedVolumeRun::Packed {
    VolumeInput input{};
    SavedVolume saved{};
    explicit Packed(const SavedVolume& source) {
        saved = source;
        input = *saved.input;
        saved.input = &input;
        validate_saved_3d(source, input);
    }
};

void SavedVolumeRun::PackedDeleter::operator()(Packed* p) const noexcept { delete p; }

SavedVolumeRun::SavedVolumeRun(const SavedVolume& saved, const VolumeRequest& request,
    const VolumeHostControl& control, const RunStateRecord* state) {
    if (!control.cpu_threads || !control.result_id)
        throw std::invalid_argument("3D stage requires a positive CPU limit and result label");
    packed_.reset(new Packed(saved));
    Controls3D controls(request, control, packed_->input);
    resolved_ = controls.values;
    result_id_ = control.result_id;
    if (resolved_.table_directory) {
        table_directory_ = resolved_.table_directory;
        resolved_.table_directory = table_directory_.c_str();
    }
    initialize(&packed_->input, &resolved_, controls.energy_pointer, controls.model_h_pointer, control, state);
}

int SavedVolumeRun::drive(tpmshx_checkpoint_due_v1 due, void* context) {
    bool advanced = false;
    for (;;) {
        const auto current = phase();
        if (current == Full3DPhase::completed) return TPMSHX_DRIVE_COMPLETED;
        if (current == Full3DPhase::cancelled) return TPMSHX_DRIVE_CANCELLED;
        if (current == Full3DPhase::failed) throw VolumeError(4, "native run is in the failed phase");
        if (advanced && due && (current == Full3DPhase::outer_boundary || current == Full3DPhase::ready_to_finish
                || (current >= Full3DPhase::initial_flow_a && current <= Full3DPhase::post_flow_b))) {
            const int decision = due(context);
            if (decision == 1) return TPMSHX_DRIVE_CHECKPOINT;
            if (decision != 0) throw VolumeError(4, "checkpoint predicate failed");
        }
        if(due)advance();
        else advance_complete();
        advanced = true;
    }
}

OwnedCapture3D SavedVolumeRun::take_result() {
    auto raw = transfer();
    return capture_3d(packed_->saved, std::move(raw), resolved_, result_id_.c_str());
}
}  // namespace tpmshx::stages
