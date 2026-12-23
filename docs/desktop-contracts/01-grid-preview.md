# Contract 01: Grid and Port Preview (`tm1.grid-preview/0`)

- **Status**: Frozen specification (`tm1.protocol/1`, wire format `tm1.grid-preview/0`)
- **Flow**: Engine Worker -> Desktop Shell (Tauri Rust) -> Frontend
- **Non-goals**: Do not run `prepare_case()`, invoke CoolProp or fluid property tables, resolve mass-flow-to-velocity conversions, or run any solver.

## 1. Purpose

Provide a single-source-of-truth, pure-geometry preview of the primary computational grid and physical port layout directly from `_tm1_geometry` (`tm1.physical_models.grid`). Desktop and future callers draw exact 2D/3D grid lines, physical openings, discrete coverage indicators, and flow labels without reimplementing grid or port math outside the Engine.

## 2. RPC Operation and Input

- **Worker method**: `case.preview_grid` (advertised in `protocol.hello.operations`, string RPC IDs; frontend discards late replies by request ID).
- **Params**: `{"config": { ... }}` (reject unknown top-level parameters with `-32602 protocol.invalid_arguments`).
  - Inside `config`: `geometry` (`L_dom_m` and `H_dom_m` required; `Lz_m` required and finite positive when `Nz >= 2`; `tpms` is not read by grid preview; `L_cell_mm` and `t_wall_mm` run geometry checks only when both are present, with `k_s_W_mK` defaulting to `16.0`), `solver` (`Nx` and `Ny` required positive integers; `Nz` optional positive integer defaulting to `1`), optional `bc_A` and `bc_B` (defaulting to `{}` with default directions `A: 0`, `B: 3`), and optional `flags` (`fixed_port_x_cells` omitted or `null` means none).
  - **Dimension rule**: `Nz == 1` is **2D** even when `Lz_m` is present; `Nz >= 2` is **3D** and requires a finite positive `Lz_m`.
  - **Cell-count and frame safety**: `Nx`, `Ny`, and `Nz` must be positive integers (`>= 1`). Validate total cell count against `max_cells_3d()` (3D) and axis edge counts against a pre-allocation limit (`Nx + Ny <= 200_000` in 2D; `Nx + Ny + Nz <= 200_000` in 3D) before allocating arrays so responses remain well below the 16 MiB JSON-RPC frame cap.
  - **Partial-fluid tolerance**: `fluid_A` and `fluid_B` may be omitted or contain incomplete velocity, temperature, or pressure values during geometry editing. Reject obsolete `flags.port_wall_refine` and `flags.wall_refine_3d` with `-32000 input.invalid` (`field='config'`).
  - **Port defaults and validation**:
    - First cross axis (`in_w`/`out_w`, `in_ctr`/`out_ctr`): omitting both widths or setting both `in_w <= 0` and `out_w <= 0` (or `null`) normalizes to full-face along the first cross axis; setting only one end non-positive is an error. Omitting only `in_ctr` or `out_ctr` defaults that center to `0.0` (it does not imply full-face when width `> 0`).
    - Second cross axis (`in_z_*`, `out_z_*`): in 2D, these fields must be omitted or `null` (any non-null value fails with `-32000 input.invalid`). In 3D, `in_z_ctr` / `in_z_w` (and `out_z_ctr` / `out_z_w`) must be provided in pairs; when both are omitted (`null`), default to full coverage of the second cross axis (`z` for x/y flow, `y` for z flow).

## 3. Units, Coordinate System, and Association

- **Length unit**: meters (`m`) for all domain dimensions, axis edges, widths, centers, breaks, and port ranges.
- **Coordinate system**: Right-handed Cartesian `(x, y)` in 2D (`z` omitted from `requested_shape`, `actual_shape`, `domain_m`, `axes`, and `ports[].*`), `(x, y, z)` in 3D, origin `[0, 0(, 0)]` at the `x_min / y_min (/ z_min)` corner.
- **Axis edges**: 1D strictly increasing `float64` JSON arrays of length `N + 1` from `0.0` to the domain extent. `breaks` contains strictly interior port-alignment coordinates in meters, sorted ascending (empty for uniform or 3D grids).
- **Direction codes (`dir`)**: `0: +x`, `1: -x`, `2: +y`, `3: -y`, `4: +z`, `5: -z`. Both inlet and outlet of a side report the same `flow_direction` unit vector (for example, `dir=3` gives `[0, -1, 0]` for both inlet on `y_max` and outlet on `y_min`).
- **Association**: `edges` are `node-centered` (cell face boundaries along each axis); `cell_count = prod(actual_shape)`.

## 4. Output Payload (`tm1.grid-preview/0`)

```json
{
  "format": "tm1.grid-preview/0",
  "dimension": 3,
  "requested_shape": [92, 14, 10],
  "actual_shape": [92, 14, 10],
  "cell_count": 12880,
  "grid_kind": "uniform",
  "length_unit": "m",
  "domain_m": [0.182, 0.042, 0.042],
  "axes": {
    "x": { "count": 92, "edges": [0.0, "..."], "min_width": 0.0019782608695652175, "max_width": 0.0019782608695652175, "breaks": [] },
    "y": { "count": 14, "edges": [0.0, "..."], "min_width": 0.003, "max_width": 0.003, "breaks": [] },
    "z": { "count": 10, "edges": [0.0, "..."], "min_width": 0.0042, "max_width": 0.0042, "breaks": [] }
  },
  "ports": [
    {
      "side": "B",
      "role": "inlet",
      "dir": 3,
      "face": "y_max",
      "flow_direction": [0, -1, 0],
      "full_face": false,
      "physical_opening": {
        "center_m": [0.154, 0.042, 0.021],
        "ranges_m": { "x": [0.133, 0.175], "z": [0.0, 0.042] }
      },
      "discrete_coverage": {
        "axes": {
          "x": { "cell_count": 22, "first_index": 67, "last_index": 88, "aligned_edges": false },
          "z": { "cell_count": 10, "first_index": 0, "last_index": 9, "aligned_edges": true }
        }
      }
    }
  ],
  "warnings": [
    { "code": "grid.stream_under_resolved", "message": "Fluid B: stream axis y has only 14 cells (< 20)...", "details": { "side": "B", "axis": "y", "cells": 14, "minimum": 20 } }
  ],
  "errors": []
}
```

### Field semantics

- `grid_kind`: `"uniform"`, `"port-aligned"`, `"fixed-x-uniform-yz"`, or `null` when `errors` prevent building a valid grid.
- `requested_shape` / `actual_shape`: 2-element `[Nx, Ny]` in 2D, 3-element `[Nx, Ny, Nz]` in 3D (`actual_shape` is `null` when grid construction fails).
- `ports`: ordered `[A inlet, A outlet, B inlet, B outlet]` when valid, or `[]` when geometry or port errors prevent resolution. The frontend synthesizes display labels from `side`, `role`, and fluid name.
  - `full_face`: `true` iff the physical opening covers all cross axes within `1e-9 m`.
  - `physical_opening`: exact physical geometry; never snapped to grid nodes.
  - `discrete_coverage`: cells with overlap fraction `> 0.01` (`preflight._count_cells` rule), inclusive 0-based `first_index` / `last_index` (`null` if `cell_count == 0`), and `aligned_edges` (`true` iff both `lo` and `hi` lie within `1e-9 m` of grid edges).
- **Structured diagnostic codes** (for frontend localization via `code` + `details`):
  - Warnings:
    - `grid.stream_under_resolved`: `{side, axis, cells, minimum}`
    - `grid.port_under_resolved`: `{side, role, axis, cells, minimum, width_m}`
    - `grid.richardson_large`: `{fine_nx, fine_ny, fine_cells, limit}`
    - `geometry.warning`: `{field?, detail}`
  - Errors:
    - `grid.build_failed`: `{reason}`
    - `grid.port_out_of_domain`: `{side, role, axis, lo_m, hi_m, span_m}`
    - `grid.port_zero_coverage`: `{side, role, axis, width_m}`
    - `grid.port_pair_incomplete`: `{side, role, axis}`
    - `geometry.invalid`: `{field?, detail}`
- When `errors` is non-empty due to invalid grid or port geometry, return `actual_shape: null`, `cell_count: 0`, `grid_kind: null`, `axes: null`, and `ports: []`.

## 5. Error, Missing Data, and Lifecycle Semantics

- **Malformed config, obsolete wall-refinement flags, invalid types, or invalid basic counts/domain**: JSON-RPC error `-32000` (`input.invalid`, `field='config'`).
- **Stateless and read-only**: No disk writes, no retained resources, safe to invoke on every debounced edit.
