# Stable public JSON API and integration contracts

`tm1.api` (`src/tm1/api.py`) provides a thin, stateless, Qt-free JSON facade for
inverse modeling pipelines, surrogate data generation, MCP servers, and AI
agents. Every response includes `api_version` (`"1.0"`) and serializes with
`allow_nan=False` (non-finite floats normalize to `null`).

## Public Python functions

| Function | Input | Output | Purpose |
| --- | --- | --- | --- |
| `tm1.api.json_schemas()` | none | JSON Schema Draft 2020-12 bundle | Export tool schemas for MCP/agents and automated validators. |
| `tm1.api.validate_config(cfg)` | `ComputeConfig` or dict | `{api_version, valid, dimension, pipeline, grid, df_mode, fluids, errors}` | Fast schema and physical-bound validation without solving. |
| `tm1.api.simulate(cfg)` | `ComputeConfig` or dict | `{api_version, ok, dimension, converged, Q_W, Q_unit, dP_A_Pa, dP_B_Pa, T_out_A_K, T_out_B_K, qualification, residuals, timings_s, warnings, extrap_reasons, metadata}` | Run one coupled 2D or 3D solve on the canonical contract. |
| `tm1.api.design_multi_fidelity(req)` | dict (`cases`, `port_template`, ...) | `{api_version, format, port_template, l0_total_candidates, l0_feasible_shortlist, l1_candidates, verification_3d, timings_s}` | Run L0 1D screening -> L1 3D coarse custom-port re-sizing -> L2 optional 3D fine verification. |

## CLI JSON interface

`python -m tm1.api` writes pure JSON to `stdout` and redirects solver logs to
`stderr`:

```sh
python -m tm1.api schemas
python -m tm1.api validate < config.json
python -m tm1.api simulate --input config.json
python -m tm1.api multi-fidelity --input design_request.json
```

Exit codes: `0` when valid/converged/completed, `2` when validation fails or a
simulation does not satisfy convergence/qualification gates.

## Units and port conventions

- Lengths (`L_dom_m`, `H_dom_m`, `Lz_m`, port centers/widths): meters `[m]`.
- TPMS cell geometry (`L_cell_mm`, `t_wall_mm`): millimeters `[mm]`.
- Temperatures: Kelvin `[K]`; absolute pressures and pressure drops: Pascals `[Pa]`.
- Mass flows: `[kg/s]`; thermal duty `Q_W`: `[W]` in 3D, `[W/m]` in 2D (`Q_unit` records the active unit).
- Flow directions `dir`: `0=+x`, `1=-x`, `2=+y`, `3=-y`, `4=+z`, `5=-z`.
- Custom partial ports in `design_multi_fidelity` use `port_template={"kind": "partial_template", "side_A": {...}, "side_B": {...}}` with normalized `[0, 1]` fractions `in_ctr_frac`, `in_w_frac`, `out_ctr_frac`, `out_w_frac`.

## Error and qualification semantics

- Invalid inputs raise `ValueError` in `simulate` / `design_multi_fidelity` or return `valid=False` with structured `errors` in `validate_config`.
- Missing native binaries or ABI mismatches fail explicitly without silent Python fallback.
- Never assume `converged == True` implies `ok == True`: inspect `qualification` and `extrap_reasons` before using outputs for formal design or inverse-model training.
