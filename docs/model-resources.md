# Model resources and calibration provenance

Single-source model parameters live in `src/tm1/model_configs/`:
- `model_parameters_v1.json`: TPMS geometry correlations, Nu coefficients, applicability envelopes, and solver defaults.
- `preparation_df_v1.json`: Darcy-Forchheimer resistance surrogate parameters and experimental `s_F` calibration factors.
- `src/tm1/physical_models/df_surrogate/_prebuilt/*.csv`: prebuilt surrogate lookup tables.

After editing JSON model parameters, regenerate C++ headers with:

```bash
python engineering/scripts/generate_native_model_coefficients.py
```

## Calibration notes

- **Air & Water**: Darcy-Forchheimer resistance supports both `cfd_smooth` and `experimental` modes; Gyroid air resistance uses the Shanghai experimental rig `s_F` calibration.
- **sCO₂ / CO₂**: real-gas properties come from CoolProp via `native/numerics/fluid_properties.cpp` (with cached EOS lookups in `_tm1_preparation`); sCO₂ effective Nu closures support selectable modes configured in `ComputeConfig.sco2_nu`.
- **TPMS topologies**: `Gyroid` and `Diamond`, including uniform, zoned, continuous graded `(L_cell, t)`, and asymmetric offset porosity (`delta_levelset`).
