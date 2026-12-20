<a id="模型资源离线拟合与标定来源"></a>

# Model resources, offline fitting, and calibration provenance

[中文](model-resources.md) | [English](model-resources.en.md)

<a id="离线数据与正式准备流程"></a>

## Offline data and formal preparation

`tm1.preprocess.offline` exposes experiment, water CFD, sCO2 core, and sCO2 segment cleaners. Each accepts `source=`. The caller selects the resource. A missing explicit input never triggers a search for an alternative.

Experiment cleaning keeps col47 friction dP, L8 Re>=1600, and Shanghai source/geometry exclusion guards. CFD cleaning keeps raw Dh, nominal Re, pressure-density guards, entrance exclusions, and water flow-suspect flags.

```python
from tm1.preprocess.offline import load_experiments, load_water

frame = load_experiments(source=training_workbook)
water = load_water('Diamond', source=water_workbook)
```

`fit_nu_sco2` reuses the existing log-space fit. The validation script keeps campaign splits, cross-validation, metrics, and CSV reports. Returned research coefficients require physical acceptance before adoption. This API never installs them as production correlations. Importing offline modules does not refit data.

On 2026-09-12, the user approved retirement of SurrogateV3/gamma research models, `publish_surrogate`, and `build_prebuilt_surrogate`. The [history index](history/legacy-models.md) keeps their col43/alpha pressure convention, publication contract, and tests at a fixed Git revision. The current col47 cleaner does not replace that historical calibration product.

Ordinary full preparation uses the fixed CFD resource. Tests prohibit workbook reading on that path. Quick Design evaluates analytical inlet-pressure fractions during preparation. The receiving solver consumes those recorded fractions. Only the fixed CFD method stays supported. Serialized preparation/solve and postprocess boundaries are unchanged.

`data-revision.txt` records the matching private data commit. The [data catalog](data-catalog.en.md) records active and historical paths. `Water-CFD/水数值模拟数据.xlsx` stays missing. The explicit legacy-water Nu check neither substitutes that file nor reconstructs its historical fit. The catalog keeps measured error and the decision to keep the original Nu correlation.

<a id="当前资源与研究输出"></a>

## Current resources and research outputs

The full solver reads its default energy algorithm and temperature update tolerance from `native_controls` in `model_parameters_v1.json`. Rebuild the solver after a change. Saved cases use their recorded settings.

Full cases use the sCO₂ inlet limits and the fluid geometry restrictions in `model_parameters_v1.json`. All air entry points reject ideal-gas air inlet pressures at or above `air.max_pressure_Pa` (`10 MPa`) from `model_parameters_v1.json`. To change the fixed drag model domain, update the nodes in `preparation_df_v1.json` and the corresponding CFD coefficients. Quick uses the same nodes for its default candidates. Generate the native headers again and rebuild the affected libraries.

The authoritative source for fixed coefficients, bounds and reference states is
[model_parameters_v1.json](../python/model_configs/model_parameters_v1.json).
The [model_parameters.py](../python/model_configs/model_parameters.py) reader
uses only the Python standard library. With no path argument, the loaders read and validate each default JSON resource once per process.
Each call returns a fresh copy. If you pass a path or resource object to `load_co2_coefficients`, it reads and validates that source on every call.
This also applies when the path or object identifies the packaged file.
Python model modules construct constants from the same data.
They keep the existing names and tuple/dict types.
The C++ header generator reads resources directly, without importing numerical models.
Geometry, preparation and solver code use the declared model resources. The independent result core uses data from its callers. It does not load model resources.
Python keeps configuration, type adaptation, data objects, I/O, caches, application workflows and explicit research interfaces.
Resource consolidation and language migration preserve model identities, units, fitted coefficients and experimental conclusions.
See [C++ implementation and retirement scope](cpp-migration.md#cpp-core-scope).

The preparation library owns the scalar geometry cache. Python geometry interfaces keep their types and select explicit, environment or fitted chi for each call.
Rebuild each affected native library after changing C++ functions or compiled resource parameters. Then restart the process.
See the [native preparation core](cpp-migration.md#native-preparation-core) and [independent result core](cpp-migration.md#native-result-core) for builds, paths and four-library runtime boundaries.
The [field source record](../native/geometry/fields-sources.md) identifies fixed XY, XYZ, LUT and Gaussian sources and local numerical changes.
Percolation, scans, Richardson and target-C research are in
`python/development/runs/tools/asym_geometry_research.py`. Shared modules keep no former forwarding entries.

[co2_segment2_v1.json](../python/model_configs/co2_segment2_v1.json)
remains the source for CO2 segment Nu and geometry data.
[sco2_effective_nu.json](../python/model_configs/sco2_effective_nu.json)
remains the source for current sCO2 effective Nu parameters.
The fixed D-F table remains in
`python/physical_models/df_surrogate/_prebuilt/cfd_full_core_3cell_fixed_v2.csv`.
Each resource keeps its authority. The added resource does not repeat data from these three resources.
[preparation_df_v1.json](../python/model_configs/preparation_df_v1.json) owns the fixed method ID and bracket tolerance.
It also owns air-specimen/HX factors, geometry/velocity tolerances, source/application/runtime velocity windows and campaign provenance.
`load_preparation_df_parameters()` returns a fresh mapping. Python keeps campaign metadata and public tuple/dict interfaces.
The generator reads this JSON, the fixed CSV and existing model resources directly. It imports no numerical model and performs no refit.
The five CSV columns `tp/L_mm/t_mm/K_m2/cF_fixed_1_m` supply fixed DF data. Extra eligibility columns do not change inference.
Production C++ inference uses compiled nodes and coefficients. Python retains no runtime CSV parser or interpolation fallback.
`experimental_correction.py` keeps application interfaces, metadata and warnings.
The native DF owner calculates factors, window decisions, interpolation, multiplication and reductions.
The CSV remains a build and independent-test resource. MMS order/boundary CSV files consumed by tests also remain.

Raw empirical getters, checked EOS states and Nu closures keep their separate contracts. The move adds no common state check to all getters.
Offline cleaning and fitting stay in Python. They cannot supply a production numerical fallback.
The Python wheel includes code, JSON and CSV resources, without native libraries.
Property-table versions, model resource identities and native build identities remain separate records. Old checkpoints still require matching solver runtimes.

Offline review tools stay in `development/validation/`. Generated fit CSV files default to local `.cache/reports/df_refit/` and `.cache/reports/sco2_cfd/`. Investigation scripts, stage plans, and research results belong in ignored `.cache/`. Current instructions, model provenance, physical constraints, and effective tests stay tracked with code. The [history index](history/README.en.md#2026-09-18-历史材料整理) keeps earlier stage reports, task graphs, and fitted tables. Tree cleanup does not erase Git history or automatically adopt research candidates.

The full-solver range policy uses original calibration or correlation bounds. For positive bounds `[L,U]`, it permits `[0.9L,1.1U]`. Historical application permissions do not extend this interval. The saved inlet and last local samples support the independent range result described in [architecture](architecture.md#captured-parameter-limits). It does not replace geometry, phase, model-scope or experimental checks.

The fixed geometry/D-F table supports cell sizes of 4–8 mm and walls of 0.3–0.6 mm. Nu correlations and experimental corrections have separate evidence ranges. Geometry-table coverage cannot replace them. Water also starts from the fixed CFD resistance baseline. Only explicit experimental mode applies its experimental correction. Skipping the air-calibrated Nu roughness factor does not mean CFD already includes experimental correction.

If the one-dimensional isothermal D-F approximation produces nonpositive outlet pressure squared, that approximation has no positive outlet-pressure solution. This does not show real flow choking. With `strict=True`, the interface returns NaN. Otherwise, it keeps inlet pressure as a placeholder for the pressure-drop calculation. Both paths record warnings. The placeholder is not a valid pressure-drop prediction.

<a id="sco2-有效-nu-系数"></a>

## sCO2 effective Nu coefficients

The sole current experimental-mode publication resource is [sco2_effective_nu.json](../python/model_configs/sco2_effective_nu.json), version `sco2-effective-nu-20260920-v1`. The factory `physical_models.nu_correlations.sco2_effective_nu_config()` reads it and returns a validated `Sco2NuConfig`. Callers do not keep another set of current default coefficients.

| Field | Current value | Meaning |
| --- | ---: | --- |
| `alpha_G` | 2.4824 | Gyroid total effective coefficient Ceff relative to the current CFD base correlation |
| `alpha_D` | 4.1064 | Diamond total effective coefficient Ceff relative to the current CFD base correlation |

The names `alpha_D/alpha_G` stay, but both mean **total Ceff**. The calculation is `Nu_selected = Ceff × Nu_base`, followed by existing constraints such as the Nu floor. The coefficient is applied one time. There is no production `beta` field or simultaneous estimate of two independent physical corrections. Ceff changes local Nu and heat-transfer coefficients.

A full solve then determines Q. Output Q is not simply multiplied by Ceff. Temperatures, properties, and velocities change between solves. Therefore, local h ratios need not be constant everywhere.

The GUI's Use Current Effective Coefficients action explicitly loads this version. Import still accepts custom/historical parameters with version, provenance, and applicability. API callers can select it in a complete input dictionary:

```python
from dataclasses import asdict
from tm1.data_types.compute_config import ComputeConfig
from tm1.physical_models.nu_correlations import sco2_effective_nu_config

config_dict["sco2_nu"] = asdict(sco2_effective_nu_config())
config = ComputeConfig.from_dict(config_dict)
```

The generic `cfd_smooth` default stays unchanged. Saved configurations and prepared Cases keep their actual model parameters. Loading a previous file does not apply current values or multiply historical alpha by current Ceff again. Parameter JSON records only Nu model selection and provenance. It is not a complete case and does not change grids or solver tolerances.

<a id="标定来源与目标"></a>

### Calibration source and objective

On 2026-09-20, calibration used Gyroid exchanger experiments from local `data/raw_data/experiments/sco2/sco2_DG7-t0p6_hx_experiment_summary.xlsx`. It adjusted the amplitude of the **current base correlation**. Only 30 development cases entered selection. The objective gives equal weight to each case's squared relative hot-side Q error:

```text
J(Ceff,G) = mean_i[(Q_model,i(Ceff,G) / Q_hot,exp,i − 1)²], i = 1..30
```

Each candidate fully updates flow, properties, and three-phase temperatures. Selection uses actual solves on the 104×24×12 grid. The objective is relative MSE, not MAPE or an apparent-h/mean-local-h ratio. Search coordinates normalized by the historical amplitude gave a relative multiplier of 2.32. Publication combined it into the total Ceff values above.

The previous amplitude is only a search coordinate and comparison, not another independent physical correction. At the user's direction, Diamond received the same relative adjustment. Diamond did not participate in Gyroid parameter selection and stays a transfer assumption.

The 30 development members are G2/4/5/6/7/8/9/11/12/13/14/15/17/18/19/20/21/23/24/25/26/28/29/31/32/34/35/36/38/40. After parameters froze, review used G3/10/16/22/33/39/41/42, eight cases. Earlier exploratory G27/G44 stay a separate two-case pilot group. Diamond transfer checks cover only D8/D27/D50. All historical Gyroid results had already been seen.

Earlier amplitude selection does not show independence from this dataset. This is retrospective grouped review, not a blind test or independent validation of the full correlation.

<a id="已有验证与剩余误差"></a>

### Existing validation and remaining error

The following table records the 2026-09-20 H-FOU comparison.
The complete paired results use the same source, 104×24×12 grid, and strict numerical settings.
Later SOU results use a different numerical method and remain separate evidence. Each side keeps its own experimental Q denominator. MAPE is mean absolute relative error. Hot and cold errors are not combined. The previous-parameter comparison was recalculated for this pairing. It does not replace the original 83-case history.

| Group | Count | Hot Q MAPE, previous→current (%) | Cold Q MAPE, previous→current (%) |
| --- | ---: | ---: | ---: |
| Gyroid development | 30 | 16.304 → 3.414 | 23.224 → 8.458 |
| Gyroid holdout review in this round | 8 | 17.541 → 2.500 | 24.913 → 11.224 |
| Gyroid previously used pilots | 2 | 14.837 → 1.153 | 25.521 → 11.538 |
| Diamond transfer with the same multiplier | 3 | 29.419 → 18.547 | 31.739 → 21.231 |

Among eight review cases, six near 100 g/s have current hot/cold MAPE of 1.035%/10.260%. The higher cold-inlet-temperature cases G41/G42 have 6.896%/14.116%. G41 has the worst hot-side error, −9.333%. Input-group differences do not isolate temperature causally. They were not used to retune frozen coefficients.

Different experimental hot/cold duties cannot both exactly match one conservative core output. Better hot-side accuracy does not remove cold-side bias. Three Diamond cases keep substantial error. These results do not qualify all 43 cases or other topologies.

With current coefficients fixed, refining G8/G13 to 208×48×24 increases Q by 0.721%/0.522%. Q spans at the corresponding actual search neighbors are 0.668%/0.692%. Only two development cases received this comparison. It does not show grid independence for the full group. Decimal places are not physical accuracy or statistical confidence intervals.

These checks use outer temperature tolerance 0.001 K, SIMPLE momentum 1e−5, and local/global mass 1e−7. Enthalpy update tolerance is 1e−6. Coupling and three-phase equation energy tolerances are each 1e−5. Enthalpy budget is 1000×25 with relaxation 0.6. Each outer step converged without enthalpy clipping.

Numerical qualification and experimental accuracy are separate. Importing parameter JSON does not enable these strict settings. Other default grids or tolerances cannot inherit the measured results above. Raw inputs, native fields, and investigation reports stay in local ignored directories and are not published with usage documentation.

<a id="物理范围与历史入口"></a>

### Physical scope and historical entries

The evidence covers uniform, symmetric D/G 7 mm cells, 0.6 mm walls, and a 182×42×42 mm core. Both streams are sCO2. It uses current variable properties and pressure treatment, existing partial cold-side ports, and the 104×24×12 model. Gyroid development hot/cold inlet temperatures span 128.640–230.827 °C / 96.815–135.347 °C. Absolute inlet pressures span 8.278–9.116 MPa / 9.437–10.725 MPa.

These are sample bounds. The qualification does not include all combinations inside them. D-F, enthalpy, properties, and base CFD correlations keep their own applicability limits.

Ceff is an effective amplitude for this device and homogenized model. It can absorb correlation extrapolation, internal temperature-difference allocation, discretization, and measurement-scope differences. The fit cannot uniquely separate these causes. It does not show correct local Nu, wall temperatures, or complete temperature fields. It is not a general correction for other geometries, mixed fluids, or arbitrary low-Pr conditions. Different grids, discretizations, devices, or operating ranges require renewed review.

Former D/G=1.77/1.07 and anchored γ≈1.809/1.130 stay only to interpret historical models and saved inputs. Previous gamma helpers, environment switches, and dedicated refitting/temperature-sweep tools are retired. See the fixed [old sCO2 Nu anchor route](history/legacy-models.md#sco2-nu-旧锚定路线2026-09-20). Base CFD formulas, fitting/loading/cleaning tools, and experimental Q diagnostics stay. D-F coefficients are unchanged.

<a id="上海-gyroid-空气阻力标定"></a>

## Shanghai Gyroid air resistance calibration

At `7/0.6 mm`, experimental mode uses `sF = 2.849716742132993` for air (`shanghai-air-straight-3d-20260401-v3`) and `sF = 4.143566571631879` for water. Both factors come from coupled 3D local-property-`H` straight-flow fits on the 92 × 14 × 10 grid: 15 April 1 straight-air cases (`G2–G16`, tap drop `>= 2000 Pa`) and 11 April 7 straight-water cases (`G6–G16`, `u >= 0.10 m/s`). Both factors multiply the inertial coefficient of the CFD model. For air, `cF0 = 199.05002405781562 m⁻¹` gives `cF = 567.2361860795322 m⁻¹`. The permeability is `K0 = 5.370404288696783e-8 m²`. Both Nu multipliers are one. In full 3D solves, air and water evaluate volumetric heat-transfer properties locally on each cell (`T` from the previous outer iteration or initial seed; air density uses local absolute static pressure `P / (R_air * T)` with fixed `Pr = 0.72`; water uses local `T` for `rho`, `mu`, `k`, and `Pr`).

| Shanghai experiment | Straight flow along +x | Flow through staggered openings along −y |
| --- | --- | --- |
| April 1 | Air. This side supplied the air fit. | Water. External pipe and manifold losses contribute to the measured drop. |
| April 7 | Water. This side supplied the water fit (11 groups with `u >= 0.10 m/s`). | Air. Use the measurements to test the air factor after the fluids exchange channels. |

The solver reports the static pressure drop between the core inlet and outlet. The test rig has taps on the external pipes. The straight-channel fit can absorb part of the unknown external loss. For the staggered paths, the predicted core pressure drop is normally lower than the measured pressure drop. The difference alone cannot identify pipe or manifold loss. Install pressure taps at both core faces. Keep the external taps to measure the pressure drop between each core face and its external tap.

The source is `Sheet1` in the local April 1 and April 7 Shanghai Gyroid water-air workbooks. The coupled 3D solver used a port-refined 92 × 14 × 10 grid with local-property `H`. It used recorded mass flows (air F×K/I and water H×L/J), inlet temperatures (AC and Y), and absolute inlet pressures (AE and AA plus 101325 Pa). The air reference was the tap difference AE − AF. Each side's straight-flow pressure fit minimized the mean squared relative error with fixed permeability and Nu.

The 15 straight-air groups above the 2000 Pa threshold were G2–G16 (G1 was below the threshold), and the 11 straight-water groups with `u >= 0.10 m/s` were April 7 G6–G16. The one-dimensional fits in `fit_experimental_effective` remain historical references for Gyroid air and water.

| Quantity | Range |
| --- | --- |
| Uniform symmetric Gyroid | Cell 7 mm, wall 0.6 mm, core 182 × 42 × 42 mm, offset δ = 0 |
| Straight-air fit, inlet pore speed | 8.009702850800005–22.44565081891314 m/s |
| Straight-air fit, inlet Reynolds number | 1005–10027 |
| Straight-air fit, inlet temperature and absolute pressure | 370.66–439.44 K and 106.92–304.75 kPa |
| Approved air computation window | 3.912822900405603–24.549241742563378 m/s (April 7 G14, measured flow) |

The solver uses an absolute tolerance of 1e-12 m/s at both ends of the runtime calibration and application windows. Inside the application window, the solver keeps the factor. If the inlet speed is outside the calibration window by more than this tolerance, the solver records an extrapolation notice. The result records contain the air factor, its version, fit members, velocity limits and pressure reference. The scope label `HX-effective` identifies the source as a whole-exchanger test. Other rigs, fluid pairs and meter-scale cores require independent measurements. For air and water at `7/0.6 mm` (`delta = 0`), experimental mode transfers the same HX factors to other core sizes and to custom or unknown port layouts, recording separate `size_transfer` and `port_transfer` flags with the note `"core drag only, no manifold loss, no physical validation at this size or port layout"`. For water at other Gyroid or Diamond geometries, experimental mode transfers that topology's water HX factor (`4.143566571631879` Gyroid, `4.892779870412083` Diamond) with `geometry_extrapolation = True` and the note `"geometry transfer of drag calibration (water, single geometry source)"`. Every transfer or velocity-extrapolation flag sets strict `design_eligible = False` in `native/postprocess/result_stage.cpp` and keeps `experimental_validation = not_established`. For water, the source fit starts at 0.10 m/s. The warning at this limit uses the same tolerance. Smooth CFD uses the original CFD coefficients.

### ASSUMP-AIR-SF-GEOM-TRANSFER

**Unvalidated assumption.** The ratio of heat exchanger (HX) to specimen drag factors is constant for all symmetric Gyroid cell geometries.
Only one HX geometry has calibration data. Tests at different speeds on this HX cannot validate the transfer.

The HX calibration and rule C cover only symmetric channels (`delta_levelset = 0`).
The dimensionless offset `delta_levelset` changes how the two channels share the pore volume.
Experimental mode rejects a nonzero offset for Gyroid air HX designs, even inside the specimen table.
For asymmetric channels, use smooth CFD mode (`cfd_smooth`). It uses no HX correction.

For uniform Gyroid air cells in experimental HX designs, use cell length `L` and wall thickness `t` in mm.
Let `table` use the existing linear interpolation in each axis of the air specimen table.

```text
R = sF_HX_air(7, 0.6) / table(7, 0.5) = 2.849716742132993 / 2.046507232515832 ≈ 1.392478217
sF_air(L, t) = table(clamp(L, 6, 8), clamp(t, 0.3, 0.5)) * R
```

Clamp each input to the nearest table limit before interpolation. This keeps the factor continuous at each edge.
Use the exact HX value at `7/0.6`. Apply the ratio inside the table too.
For example, the factors at `6/0.4` and `8/0.4` are about `3.711601` and `1.963946`.
Quick Design sizing, forward calculations and full preparation multiply only `cF` by this factor.
The GUI inlet preview and `model.tpms_point` use the same HX factor and speed limits.
The fixed CFD grid and the HX speed limits still apply.
At other cell geometries, `geometry_extrapolation` blocks strict design eligibility. Only exploration recommendations are possible.
Specimen reproduction with `fit_air()` uses the original table without this ratio. Diamond keeps its own calibration.

**When to change the rule.** Review the ratio after a second HX calibration at another `L`.
Also review it when you get pressure measurements from taps at the core faces.
Update [preparation_df_v1.json](../python/model_configs/preparation_df_v1.json) at `hx.gyroid_air_geometry_transfer` and the applicable calibration fields.
The inputs are `hx.sf.air.Gyroid`, `hx.geometry_mm`, and `air_specimen` (`L_nodes_mm`, `t_nodes_mm`, `sf.Gyroid`).
If the ratio changes with geometry, revise `gyroid_air_hx_sf` in [preparation_df_corrections.cpp](../native/preprocess/preparation_df_corrections.cpp).
Rebuild the preparation and solver images. Run `test_pr3_drag_transfer_and_quick_cf.py`, `test_experimental_df_v3.py` and `test_verify_3d.py`.
Run `test_native_prepare_adapter_3d.py` to check the channel symmetry limit.
Check the GUI with `test_quick_design_dialog.py` and `test_ui_retirement_regressions.py`.
Repeat the Shanghai April 1 and 7 regressions in both drag modes.
Compare all 1879 water Nu rows and all 15 D1 cases.

### ASSUMP-PARAMETRIC-LOW-RE-NU

**Temporary unvalidated assumption (2026-12-14).** On `optimization_parametric_v1` and its fine-grid checks, the air and water Nusselt-number correlations stay accurate below their calibrated lower Re limits.
Those lower limits are `Re = 90` for water and `Re = 400` for air.

**Reason.** In PR 4b parametric BO runs on staggered water-air designs, almost all non-analytic failures came from the 5% low-Re heat-share cap on water-side corner cells.
The cap rejected 11 of 18 evaluations on P-3 and 5 of 14 and 5 of 15 evaluations on P-1.
These rejections stopped BO early before exploration finished.

**Scope and retained guards.** The parametric path removes the 5% low-Re heat-share cap on both sides (`PARAMETRIC_MAX_LOW_RE_HEAT_SHARE = 1.0`, allowed range `[0, 1]`, default `1.0`).
When `allow_low_re_corners = true`, it checks every final cell below the calibrated lower Re limit.
This check includes the lower 10% margin band: `[81, 90)` for water and `[360, 400)` for air.
It computes, records, and reports the low-Re heat share per side with full field evidence, Reynolds-number reconstruction, and `h_v` verification in [research_admission.py](../python/postprocess/research_admission.py).
Upper Re extrapolations remain rejected for exploration, including the upper 10% margin band: `(16000, 17600]` for air and `(51000, 56100]` for water.
Inlet-window checks, the preparation speed window (`application_u_mps`), and `allow_nu_re_extrapolation = false` remain enforced.
Inside the lower 10% margin band, native `design_eligible` can stay `true`, while `claims.extrapolated = true` blocks formal eligibility.
Below the 10% margin band, `design_eligible` is `false`.
In both cases, any design with low-Re cells stays strictly in the exploration track and never receives a formal recommendation.
Quick Design 3D verification, continuous-field D1 (`optimization_v1`), strict design eligibility, and the shared default `DEFAULT_MAX_LOW_RE_HEAT_SHARE = 0.05` do not change.

**When to change the rule.** Replace this assumption when low-Re Nu CFD or experimental calibration data arrives for water (`Re < 90`) and air (`Re < 400`).
Update the lower Re bounds or Nu correlations in [model_parameters_v1.json](../python/model_configs/model_parameters_v1.json) and the applicable physical-model modules.
Lower or restore `PARAMETRIC_MAX_LOW_RE_HEAT_SHARE` in [verification_policy.py](../python/postprocess/verification_policy.py).
Restore the cap check in `validate_parametric_research_policy` if a cap applies.
Update `parametric_args.properties.max_low_re_heat_share` in [optimization.study.json](../python/applications/protocol/schemas/v1/routes/optimization.study.json).
Run `test_verification_policy.py`, `test_parametric_space_and_objectives.py`, `test_parametric_optimizer.py`, `test_protocol.py`, `test_verify_3d.py`, and `test_multi_condition_batch.py`.
Also repeat the D1 15-case bit-identical check, the Shanghai April 1 16-group regression, and the 1879-row water Nu check.
