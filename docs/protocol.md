# TM1 worker protocol

[中文](protocol.zh-CN.md)

The desktop application starts one worker for each window. The source command is
`python main.py worker --job-store DIR [--native-library PATH] [--native-table-directory DIR] [--example-records DIR]`.
The window uses a new UUID under the session manager's `jobs/` directory. The worker appends
diagnostics to `worker.log` there. The CLI calculation modes run in their own process.

## Read-only MCP client access

The source command `<agent Python> -X utf8 <checkout>/main.py mcp` serves MCP as one UTF-8 JSON-RPC
message per line. The official SDK handles discovery and the earlier `initialize` handshake. The adapter
starts one worker in the checkout and exchanges length-prefixed frames with that worker. Its private
`protocol.hello` checks the operation set and all four native publications before discovery or a tool call.

| MCP tool | Caller supplies | Result scope |
| --- | --- | --- |
| `tm1_model_tpms_geometry` | `topology`, `L_cell_mm`, `t_wall_mm`, `k_s_W_mK` | Void fractions, specific surface, hydraulic diameter in m and solid conductivity. |
| `tm1_model_tpms_point` | All four geometry fields and `fluid`, `u_mps`, `T_in_K`, `P_in_Pa` (absolute) | One inlet, including Re, Nu, the correlation's Reynolds window and the pressure gradient in Pa/m. Exchanger heat duty requires a full case calculation. Design qualification requires separate evidence. |

The input and output schemas come from the worker catalog. The host supplies the model settings from
the tracked public air example. Each successful call returns the validated result as JSON text and as
`structuredContent`, with the units and scope in a second text entry. The read-only hint describes the tool.
The server checks the same two-tool scope for listing and calling.

Invalid known-tool arguments give `isError: true` and `protocol.invalid_arguments` before a worker call.
A physical rejection gives `input.invalid`. For example, water at 600 K and 101325 Pa needs a valid
`T_in_K` and `P_in_Pa` pair. An unknown tool gives JSON-RPC `-32602` and an unknown method gives `-32601`.
Malformed JSON gives `-32700` and an invalid message envelope gives `-32600`, with a null request ID.
Raw diagnostics stay in the local session's `jobs/worker.log`.

The worker hello, read and shutdown limits are 60 s, 120 s and 10 s. Cancellation stops that read's wait.
The adapter discards its late reply by request ID. Closing the MCP input shuts down the owned worker. After
a loss, restart the source command for a new session and job store. See the [source setup](first-run.en.md#agent-mcp).

## Connection

Each frame contains a four-byte unsigned big-endian length and that many bytes of UTF-8 JSON.
The length range is 1 to 16 MiB (inclusive). Both ends can receive a frame in multiple reads.
Each JSON number must convert to a finite 64-bit float. The decoder keeps the exact value of each
accepted integer.

The GUI uses the standard output signal of a PySide6 `QProcess`. PySide6 6.12 has no Python binding
for the C++ process creation modifier. On Windows, Qt sets `CREATE_NO_WINDOW` only when the GUI has no console.
When the GUI starts from a terminal with a console, the worker shares its console and process group.
The worker ignores SIGINT at entry, including the signal from Ctrl+C in that console.
Ctrl+Break or a console close can stop both processes. [Qt 6.12 process creation](https://github.com/qt/qtbase/blob/v6.12.0/src/corelib/io/qprocess_win.cpp#L563-L570)

The worker duplicates its input and output pipe descriptors and makes both copies non-inheritable.
On Windows, it selects binary mode for these descriptors.
It connects standard input to the null device and both standard output streams to the log. On Windows
it also sets the three Win32 standard handles. Thus CRT, Python and native log writes can share
the log while the frame reader and writer have private pipes.

Use a string ID that is unique on the connection. The client first requests a common version.

```json
{"jsonrpc":"2.0","id":"hello-1","method":"protocol.hello","params":{"client":"gui","protocols":["tm1.protocol/1"]}}
```

The worker returns a response with the same ID and one of the keys `result` and `error`.
The handshake gives the selected protocol, the package version, the public operations and routes
with handlers, and four entries in `native_libraries`. Each entry contains the library name,
its ABI version and `source_commit` from the matching library publication record. A null
`source_commit` means that the selected library has no matching publication record. The
handshake contains no library or store path. The worker advertises fifteen operations and seven routes.
The route table below gives the stop actions for each route.

## Operations

The [schema files](../python/applications/protocol/schemas/v1) specify the fields.
Each operation file has `$defs/params` and `$defs/result`. The worker validates input with
JSON Schema Draft 2020-12 and local references. The contract tests also validate responses.
A number schema gives a fixed unit in `x-unit` or names a sibling unit field in `x-unit-from`. A count is an integer.
An integer field accepts only a JSON integer without a decimal point or an exponent, for example `2`.
The worker rejects `2.0`, `2e0` and `true` with `protocol.invalid_arguments`. Standard Draft 2020-12 accepts
an integral number such as `2.0` or `2e0` as an integer, and it does not accept a boolean.
The normalized configuration uses the field names from `ComputeConfig.to_dict()`.

| Operation | Input | Result |
| --- | --- | --- |
| `protocol.hello` | Client name and supported protocols | Protocol, package, catalog and libraries |
| `model.tpms_geometry` | Topology, cell size, wall thickness, solid conductivity and geometry model | Total and side void fractions, specific surface, hydraulic diameter and solid conductivity |
| `model.suggest_grid` | Domain size and hydraulic diameter, plus 2D spacing factor or 3D ports and refinement setting | Total counts Nx, Ny and Nz. Nz is 1 in 2D. |
| `model.tpms_point` | Cell geometry, inlet state, fluid and closure selections | Inlet properties, drag, heat transfer, Reynolds number and its correlation window |
| `case.resolve_inlet_flow` | Normalized configuration | Both inlet speeds in m/s. Set `include_mass_flows` to also return both total inlet mass flows in kg/s. |
| `case.preflight` | Normalized configuration | Errors, warnings and information. Each finding has a code, message and details. A text-only finding has a null code. |
| `design.sensitivity_sweep` | Topology, fixed inputs, two different axes, screening metric and 3–25 steps | Axis values and a grid indexed by y, then x. A failed point is null. The response gives the failure count, first failure and scope note. |
| `record.list` | Optional integer `limit` (1–20, default 10) and opaque `cursor` | Public summaries and nullable `next_cursor`. |
| `record.read` | One opaque `ref` from the public list | Public identity, saved state, metric and claim evidence, and field names. |
| `optimization.load_design` | `study_dir`, `design_index`, `current_config`, plus explicit `condition_id` and `grid` (`coarse` or `fine`) for `optimization_parametric_v1` | The saved case in `config` (all fields filled and old fields cleared, mass flows verified to `rtol = 1e-12, atol = 0`), plus parametric verification and recommendation labels when applicable. |

For the two TPMS queries, each numeric input must be greater than zero. Use absolute inlet
temperature and pressure. The wall must be thinner than the cell. The geometry model applies
its pore or table limits. See the [geometry schema](../python/applications/protocol/schemas/v1/public/model.tpms_geometry.json)
and the [point schema](../python/applications/protocol/schemas/v1/public/model.tpms_point.json) for the limits and units.
The point query gives the Reynolds number window of the selected Nusselt correlation.
Exchanger heat duty requires a full case calculation. Design qualification requires separate evidence.

One query thread owns native queries and cache warm-up. It processes requests in arrival order.
A short query behind a sweep waits until the sweep finishes. The GUI receives replies in its
event loop. Each form checks its revision before it displays a result. A manual grid keeps its
counts. A run retains its preflight token until the last confirmation. An edit, a cancellation
or a window close prevents an old confirmation from starting the run.
The optimization page applies a selected design only if the main form still has the same revision.
It shows load errors on the page. Closing the window discards the reply.

### Public record publication

The trusted launcher can set `--example-records DIR` on the worker. It reads exactly
`DIR/manifest.json` at startup. A missing directory or manifest gives an empty list. An invalid manifest,
duplicate selector or missing declared file stops startup. Use a dedicated public checkout. To prepare
the tracked 2D air example, run `python -m engineering.scripts.publish_public_air` from its root with
the configured native extensions. The command runs the case once, checks the saved IDs and metrics,
and creates a new read-only publication in `.cache/agent-public`.

The UTF-8 manifest has two keys, `format` (the literal `tm1_public_records_v1`) and `entries`.
Each entry specifies a `kind`, its main `file`, and an `origin` of `air_2d` or `synthetic`.
Use only tracked public inputs or reviewed synthetic fixtures. All paths are relative to the publication.
Use the on-disk spelling of every path component, including its case and its full Windows name.
Each entry admits only its declared files. The reader rejects unknown keys, parent traversal and links.

| Kind | Files and selector for one entry |
| --- | --- |
| `field_result` | Result HDF5 as `file`, plus `case_manifest`, `case_payload` and optional `metrics_file`. |
| `run` | Final `run.json`, `case_manifest`, `case_payload` and optional `result_file`. A `metrics_file` requires a `result_file`. |
| `quick_design` | `quick_design.json` and the zero-based candidate `row`. |
| `bo_condition` | Final `optimization.json`, zero-based `history_index`, `batch_file` and unique `condition_id`. An optional `result_file` supplies evidence for that condition. |

`record.list` returns only public summaries. Pass `next_cursor` to read the next page. Each
reference and cursor belongs to that worker session. An unknown or expired reference or cursor gives
`protocol.invalid_arguments` with reason `unknown_reference`. A complete worker record reply fits
within 64 KiB. The worker ends a page at the last complete item that fits. A single oversized item
gives `protocol.frame_too_large`.

`record.read` separates execution, convergence, design qualification, optimization and study acceptance.
Each metric has a value, unit, status and reason. Matched heat duty is in W/m for 2D and W for 3D.
A missing or mismatched metrics file gives `not_recorded`. A Quick Design value saved as `NaN`,
`Infinity` or `-Infinity` gives a null value and reason `nonfinite`. A null design gate means that
the owner supplied no verdict. A failed run can have no field claim. A field without qualification
has an unverified claim. A range status of `within_margin` records extrapolation. The current
experimental validation status is `not_established`. Each record returns scalar evidence and the
full solver field names in its saved result. For an active 3D stream, these include gauge pressure
and speed. Arrays stay in the saved files.

## Errors and shutdown

Every error has an integer JSON-RPC code, a message and a data object with `code`, `message`
and `details`. A native diagnostic keeps the code and details of its producer.

| Condition | JSON-RPC code | Connection |
| --- | ---: | --- |
| Empty, oversized or incomplete frame | -32600 | Return a null ID and close. |
| Invalid UTF-8, JSON syntax or nonfinite number | -32700 | Return a null ID and close. |
| Invalid request envelope, including a client notification | -32600 | Return `protocol.bad_frame` with a null ID and close. |
| Unknown method | -32601 | Return `protocol.invalid_arguments` with the request ID and continue. |
| Invalid parameters | -32602 | Return `protocol.invalid_arguments` with the schema path and continue. |
| No common protocol version | -32000 | Return `protocol.version_unsupported` and close. |
| Domain error | -32000 | Return the producer diagnostic and continue. |
| Unexpected handler exception or oversized result | -32603 | Return `internal.error` and continue. |

If an outgoing GUI request exceeds 16 MiB, the GUI reports `protocol.invalid_arguments` before transmission.
The GUI checks geometry and inlet form inputs against the same parameter schemas before transmission.
The two queries report `input.invalid` with `field=t_wall_mm` if the wall is as thick as the cell or thicker.
A physical input error gives a geometry or inlet correction. A native input diagnostic stays in
the causes of that correction. Specific fluid diagnostics, including `fluid.water_state`, keep their code.
The point query also reports `input.invalid` for invalid `sco2_nu` settings. Preflight reports
it for `InvalidGeometryError`. Unexpected exceptions give an internal error. Error text can contain host paths.

The private request `sys.shutdown` takes an empty object and returns an empty object. The GUI
sends it after active tasks stop. If the process is still running after 10 seconds, the GUI
kills it. A lost connection fails pending queries. If the GUI tracks a job, it starts a replacement worker
in the same store when the ready worker exits. If a worker exits before the handshake completes,
the GUI reports `worker.disconnected` for the watched jobs. With no jobs, a later query starts the worker.

## Jobs

The worker handles job controls in its main loop. A native query can occupy the query thread while the
main loop processes a cancel request. Each job uses a new child process and a new output directory.
The CLI calls the same route handlers in its own process.

| Operation | Input | Result |
| --- | --- | --- |
| `job.submit` | Route, idempotency key, CPU limit and either `args` or `args_file` | Current job snapshot |
| `job.status` | Job ID | Current job snapshot |
| `job.events` | Job ID, exclusive `after_seq`, inclusive `until_seq` and a limit of 1 to 1000 | Ordered events and `has_more` |
| `job.pause`, `job.cancel` | Job ID | Snapshot with the recorded request |

The GUI makes one UUID key for each submit. Above 8 MiB it writes the arguments to
`inputs/<key>.json` in the store and sends this relative path. The worker validates the arguments against
the route schema. It writes them once to `<job_id>/job.json` in format `tm1_job_v1`. This file records
the protocol, ID, key, route, arguments, CPU limit and creation time. The child reads the arguments from that file.
A repeated key with the same route, arguments and CPU limit returns the original job. A difference gives
`job.idempotency_conflict`. The GUI repeats an unconfirmed submit after reconnection.

The snapshot records the state, creation time, start time, end time, child PID and exit code.
It includes supported actions, control requests, the last sequence number, outputs, summary, error, reclaim result and latest samples.
Outputs map roles to file paths. The worker appends each `state`, `control`, `stage` and `warning` event to
`events.jsonl` before delivery. A restart drops an incomplete last line. Progress, iteration and study update samples
are held in memory. Each sample records the preceding lifecycle sequence number in `after_seq`.
Lifecycle events use consecutive sequence numbers starting at 1. The submit reply includes all events up
to its `last_seq`. Later events arrive as `job.event` notifications. After reconnecting, the GUI reads
status, pages the lifecycle log up to that fixed sequence number, then applies buffered events in order.

The worker starts `main.py worker --job-child JOB_DIR` with private pipes. The child holds
`child.lock`, starts its control reader and sends `child.ready`. The worker records the running state
before sending `child.start`. That message contains the requested stop flags, the resolved native library
and the resolved table folder. A null table folder preserves the native driver's default. The child reads
the CPU limit from `job.json`. A null limit selects the automatic budget. On Windows the child uses
`CREATE_NEW_PROCESS_GROUP` and an unnamed Job Object without `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`. The worker
creates the Job Object before the child. It gives the child only the standard handles and the Job Object
handle, which is also in `TM1_JOB_OBJECT`. The venv `python.exe` can be a launcher that starts the real
interpreter. Only the real interpreter assigns itself to the Job Object, as its first step, and closes its
inherited handle. Each process that it starts then belongs to the Job Object without a parent-child
assignment race. If this assignment fails, the child ends before `child.ready`. When `Popen` returns, the
worker clears the inheritance flag on its handle. Then it records the `spawned` event. If creating the Job
Object, starting the child, or clearing handle inheritance fails, the worker stops any created child and the
job fails with `worker.child_start_failed`. No child waits suspended for the worker.
On POSIX the child uses a new session. The worker detects the child exit from the process, because a
descendant can keep the output pipe open. After the exit, the original worker terminates any remaining
group members (`TerminateJobObject` on Windows while the worker lives), so each copy of the pipe closes.
Then it reads the pipe to its end and records the terminal state after the last event of the child. The exit
cancels the start deadline. A `child.ready` that the worker reads after the exit starts nothing. The child
detects worker loss through EOF on the control pipe. If it has received no `child.start` command, it exits.
A running job pauses, cancels, or finishes as specified in the route table. Each child writes its output to
`child.log`. The GUI reads the last 500,000 bytes, skips leading UTF-8 continuation bytes and replaces invalid text.

The child publishes `terminal.json` after its route commits the outputs. The original worker waits for
the child process. A replacement worker first records the lost state and waits until it can hold the
child lock. Both use the same terminal record and verify that the listed outputs exist. A missing record
after the route starts gives `worker.child_crashed`. An end before the start gives
`worker.child_not_started`. A missing output gives `worker.output_missing`. A child that fails to
become ready in 30 seconds gets one failed state with `worker.child_start_timeout`. The original worker
records `start_revoked` before this state, ignores a late ready signal and stops its own child. After its
wait returns it publishes `reclaim.json` with `confirmed` and the exit code. A replacement worker with a
revoked start and no reclaim file publishes `not_confirmed` with the recorded PID and reason. It writes
a diagnostic for manual handling. A null `reclaim` means that the file holds no conclusion yet.
A replacement worker never signals a stored PID.

### Routes and stop requests

| Route | Cancel | Pause | Stop if the parent exits | Resume |
| --- | --- | --- | --- | --- |
| `run.full` with a checkpoint interval | Yes | Yes | Pause | New `run.resume` job |
| `run.full` without an interval | Yes | No | Cancel | None |
| `run.resume` | Yes | Yes | Pause | New `run.resume` job |
| `quick_design.search` | Yes | No | Cancel and keep finished rows | None |
| `optimization.study`, `optimization.resume`, `optimization.repeat` | Yes | Yes | Pause | New `optimization.resume` job |
| `optimization.fine_check` | Yes | No | Cancel and keep earlier committed results | None |
| `optimization.export_ntop` | No | No | Finish | None |

Only advertised routes accept submits. For a submitted or running job the worker records a supported
request once. The child checks it at a cooperative boundary. Cancel takes priority over pause. For a lost
or terminal job a supported cancel returns its current snapshot. A pause gives `job.state_conflict`.
An unsupported action gives `job.action_unsupported` in any state. Client EOF closes each child
control pipe. The worker waits for the parent-loss stops before it exits.

`run.full` accepts `config`, `output_dir` and optional `case_id`, `checkpoint_interval_s` and
`gui_provenance`. `run.resume` accepts `checkpoint_file`, `output_dir` and optional
`checkpoint_interval_s` and `resumed_from`. It uses the saved interval by default. New worker run
directories and new CLI checkpoint directories can contain only `.tm1-writer.lock` when the writer
acquires the lock. Readers ignore this file. All writers hold the same exclusive lock through publication. The plain CLI can reuse an idle output
directory. The CLI checks for saved run markers again under the lock. A conflicting job receives
`job.output_exists`. A completed solve publishes the case, field result and metrics. The summary gives
convergence, missing core metrics and the design verdict. Nonconvergence or a missing core metric gives
CLI exit 2. A complete result with available core metrics gives exit 0. Pause gives exit 3 and cancel
gives exit 130. Other computation failures retain their original exceptions in the CLI.

`quick_design.search` accepts `cases_file`, `mode`, `arrangement`, `cell`, `nodes`, `refine`, `rho_s_kg_m3`,
`k_s_W_mK`, `prop_model`, `height_m`, optional `max_span_m`, `max_length_m`, `record_file`, `verify_3d`, and `jobs`. It also needs exactly one of two outputs. A worker job gives
`output_dir`. The CLI `design` gives `workbook_file` (and optional `record_file` to write `quick_design.json` alongside the workbook). A worker submit without `output_dir` gives
`protocol.invalid_arguments`, and the worker registers no job. `jobs` is a nonzero joblib request: `-1` is all CPUs
and `-2` is all but one. A null `jobs` requests the CPU budget. The budget B is the native thread limit of the job
CPU limit. A search with two or more candidates uses W = min(request, B, candidates) loky processes. The
`RunControl` of each candidate in a process gets the budget B // W. Other searches run serially in the route
process with the budget B. These are W = 1, `jobs = 1`, fixed mode, and one or zero candidates. The Quick Design
native call does not take a thread count, so the budget does not set native threads. The handler creates the new
`output_dir`. An existing directory gives `job.output_exists` and no write. The worker form writes only
`quick_design.json` in that directory, with the output role `record`. The CLI form writes the workbook with
the role `workbook` (and `record` when `record_file` is given). When `verify_3d` is enabled, `quick_design.json` adds `verification_3d` (`quick_design_verify_3d_v1`) and the workbook adds the `"3D 复核对照"` sheet. The summary is empty.

For a separate 3D check, submit `screening_record`, `verify_3d` and a new `output_dir` to the same worker route.
It reads candidates and conditions from the completed record, saves the fields under `fields/`, and publishes
a new `quick_design.json` after the check. The original record retains the screening results.

`quick_design.json` has the format `quick_design_record_v1`. The route schema describes it under `$defs/record`. It
contains the cases file path, the decoded cases, the search options and the termination reason (`completed`,
`cancelled` or `failed`). It also contains `partial`, `elapsed_s`, the source snapshot of the study,
`physical_validation = not_established` and `screening = true`. Each row is one evaluated candidate in search
order, also an infeasible or failed candidate. A row keeps all fields of the sizing result with unit-suffixed
names, and the failure code with its ordered records. It also keeps the final rows of each case with their
acceptance and warning records. A float field holds a JSON number or the text `NaN`, `Infinity` or `-Infinity`. A
failure or cancel before the cases are read writes no record, and the job error keeps the original exception type
and text. A failure or cancel after the cases are read writes a partial record with the finished rows, also zero
rows. Before the study takes its source snapshot, the provenance has status `not_recorded`. `read_record` reads the
file as kind `quick_design` and adds the claim fields of each row. The GUI rebuilds the candidates from the rows
and exports the workbook from them.

The GUI copies `checkpoint.h5`, `run.json` and `case.h5`, in that order, to a new
`resume-inputs/<UUID>/` folder. The confirmation uses the build and phase in the copied HDF5 state.
The checkpoint count and other values that can change after a save have status `not_recorded`.
The child resumes the same copy. Run provenance records the selected original path. The GUI loads the
completed field header and metrics from the published output paths and reads fields on demand.

### Optimization studies

`optimization.study` accepts two mutually exclusive formats.
Continuous-field studies (`format = optimization_v1` or omitted) take `config`, `conditions`, `field_spec`, `method`, `n_init`, `n_iter`, `q_batch`, `seed`, `mass_requirements`, and a new `output_dir`.
A null condition table uses the current case.
Null mass requirements select the heat and pressure-drop objectives.
Parametric 3D studies require `format = optimization_parametric_v1` and `zones.enabled = false`.
They take `config`, `conditions` (1 to 4 entries or null), `parametric_space`, `parametric_requirements`, `method`, `n_init`, `n_iter`, `q_batch`, `seed`, optional `fine_check`, and a new `output_dir`.
Supported parametric methods are `qlognehvi`, `qlognei`, and `sobol`.
The recommended default parametric study keeps `L_dom_m`, `H_dom_m`, and `Lz_m` fixed.
It optimizes `L_cell_mm`, `t_wall_mm`, `w_frac`, `in_ctr_frac`, and `out_ctr_frac`.
Variable-envelope mode stays as an advanced option.
Under [ASSUMP-PARAMETRIC-LOW-RE-NU](model-resources.en.md#assump-parametric-low-re-nu), parametric requests accept `max_low_re_heat_share` in `[0, 1]` with default `1.0`.
The parametric path removes the 5% cap, still records per-side low-Re shares, and keeps low-Re results in the exploration track.
Parametric requests lock `allow_nu_re_extrapolation = false`, `failure_exclusion_radius = 0.02`, and `max_consecutive_failures = 5`.
Parametric BO methods (`qlognehvi`, `qlognei`) lock `failure_model = gp_failure_handling_v1` (`p_min = 0.70`, water `T_buf = 5.0 K`, proactive activation `15.0 K`).
`sobol` records `failure_model = none`.
On water studies, automatic fine checks (both BO and `sobol`) apply online water bias thresholds starting from `15.0 K` subcooling and `6.0 K` property floors.
Each committed fine check with paired `rounded_coarse` and `fine` water margins updates both thresholds monotonically upward.
Frozen `optimization-input.json` records `failure_model` and `layer1_prescreen_policy` (`layer1_v1`: ordered stages `bounds_cell_grid_mass_vol`, `speed`, `l1c_inlet_re`, `l1a_air_df`, `l1b_rounded`).
`optimization.json` adds `failure_model_summary`, per-proposal BO failure diagnostics, per-row `water_subcooling_margin`, and `auto_fine_check_deferrals`.
`failure_model_summary` records `water_subcooling_T_buf_K`, `water_subcooling_activate_K`, and `fine_check_water_subcooling_tier_K`.
It also records `trigger_active_iterations`, `active_iterations`, `no_fittable_channel_iterations`, `margin_active_iterations`, `residual_active_iterations`, and `fallback_iterations`.
BO proposals record `failure_margin_channels`, `failure_residual_active`, `failure_guard_mode`, `failure_p_min`, `pool_p_usable_summary`, `base_acq_values`, and `acq_values`.
Each deferral records `tier_threshold_K`, `water_prop_upper_K`, `water_tmax_bias_K`, `raw_coarse_max_tmax_K`, `rounded_coarse_max_tmax_K`, and `bias_source_indices`.
`fine_check_summary` records `auto_checks_attempted`, `auto_fine_checks_attempted`, `auto_deferrals_count`, and `auto_deferred_indices`.
Inactive and `no_fittable_channel` BO rounds record `selected_p_usable = null`, `selected_log_p_usable = null`, `pool_p_usable_summary = null`, and `acq_values = base_acq_values`; Sobol proposals keep `sobol_cursor` and omit all BO failure keys.
`optimization.resume` strictly validates `optimization-input.json` and `optimization.json` (including `failure_model`, `layer1_prescreen_policy`, `auto_fine_check_deferrals`, consistent proposal diagnostics, and pool/guard binding for pending active BO proposals), while `optimization.repeat` validates standalone `optimization-input.json` only.
Both routes reject pre-4d archives (including old Sobol without `layer1_prescreen_policy`, `gp_usability_v1`, and `gp_margin_usability_v2`); uniform pre-4d completed archives open only through the read-only archive validator with `allow_pre_4d_archive=True`.
Mixing continuous-field keys (`field_spec`, `mass_requirements`) with parametric keys (`parametric_space`, `parametric_requirements`) fails validation.
To resume either format through the worker or CLI, give `optimization.resume` the `checkpoint_file` (`optimization.json`).
To repeat either format through the worker or CLI, give `optimization.repeat` the `input_file` (`optimization-input.json`).
Both routes dispatch on the saved `format` and require a new `output_dir`.
Coarse-grid parametric studies pause at condition and design boundaries.
They check cancellation through `cancel_check` callbacks.
Built-in automatic fine checks (`stage = fine_check`) run inside `optimization.study`, `optimization.resume`, and `optimization.repeat`.
They honor cancel and pause (including parent disconnect) at safe point and batch boundaries.
A pause inside a built-in fine batch points to the study `optimization.json` checkpoint.
On resume, an interrupted coarse batch reruns its unfinished condition from the start.
A paused fine-check stage continues within the remaining automatic budget.
To run an automatic or on-demand fine check on a completed parametric study, submit `optimization.fine_check`.
Route arguments are `study_dir`, `mode` (`single` or `auto`), `design_index` (required for `single`), `output_dir`, and `expected_revision`.
Optional tuning arguments are `fine_grid`, `fine_fixed_port_x_cells`, `fine_metric_tol`, `fine_dp_metric_tol`, `k_fine` (`1..3`), `max_extra_after_flips` (`0..2`), and `workers`.
`fine_metric_tol` (`<= 0.01`, default `0.01`) checks `Q_A`, `-Q_B`, `T_out_A`, and `T_out_B`.
`fine_dp_metric_tol` (`<= 0.02`, default `0.02`) checks `dP_A` and `dP_B`.
Requests on an existing study cannot change stored tolerances (`job.state_conflict`); start a new study for different tolerances.
Standalone `optimization.fine_check` supports cancel and does not support pause.
Both `single` and `auto` modes return an empty public `summary = {}`.
`mode = single` returns `outputs.report` (`optimization.json`) and `outputs.fine_check` (`fine_check.json`).
`mode = auto` returns `outputs.report` (`optimization.json`) only.
Before solving, fine checks round active outer dimensions (`L_dom_m`, `H_dom_m`, `Lz_m`) to `1 mm`.
They also round `L_cell_mm` to `0.1 mm` and `t_wall_mm` to `0.05 mm`.
For every local (non-`full_open`) port, they round both physical edges to `1 mm` on the rounded span.
Each edge rounds independently with half-up first; out-of-box results pick the nearest in-box integer edge pair.
Width becomes integer `mm`, and center lies on a `0.5 mm` step.
`full_open` studies skip port rounding.
The route checks box bounds and analytic feasibility first, then solves the rounded design on the coarse grid.
If the rounded coarse run fails or flips, it skips the fine solve.
When `output_dir` is set, the route copies `study_dir` read-only into a sibling staging directory without locking `study_dir`.
It moves that staging directory to `output_dir` only on final success.
In-place updates share one exclusive study lock.
They reject any automatic budget smaller than recorded automatic checks before writing (`job.state_conflict`).
Before commit, the writer audits all coarse and fine disk evidence, including `CaseData` configs and `results.h5` headers.
It checks `expected_revision` (`optimization.stale_recommendation`) and the study-wide automatic cap (`<= 5`).
It removes uncommitted attempt directories on write failure.
All four optimization routes accept an optional positive integer `workers` for the condition pool.
The pool respects the job CPU limit.
`records.py` (`read_record` and enrolled `bo_condition` records) supports `optimization_v1` and `optimization_parametric_v1`.
`pareto_io.py` (`export_pareto_data`) also supports both formats.
Parametric export requires `study_dir`.
It reads the current on-disk `optimization.json`, audits all disk evidence, and refuses stale or mismatched report objects.
It derives per-condition values from audited evidence; legacy `optimization_v1` export calls remain unchanged.
In the current release, GUI study submission, GUI resume, and `optimization.export_ntop` support continuous-field `optimization_v1` studies only.
GUI support for parametric studies belongs to PR 5.
Before GUI resume of a continuous-field study, the GUI reads the method, condition count, and dimension from the immutable input.
The job child runs the optimizer and its Torch code.
A large condition table uses the same file-backed submit as other job arguments, even when it exceeds 16 MiB.

Only the study that creates the destination can report its saved files. An existing destination gives
`job.output_exists`. The output roles `input` and `report` identify `optimization-input.json` and
`optimization.json` when present. Cancellation before the first save has no report. A pause requires a
saved pause record. A study record with `status = failed` gives `optimization.failed`. The optimize CLI returns 0 for completion,
2 for a failed study record, 3 for pause and 130 for cancellation. Other errors keep the original exception.

The child writes an immutable report on each stage change and at most once per second within that stage.
During that second, it keeps the most recent update. When the second ends, it publishes that report
and sends its revision even if the optimizer has sent no further update. The route cancels any
pending timer before it returns.
Each `update` names its `report_rev` and its `report_file`, `live/report-<rev>.json` relative to the
job directory. The child keeps the most recent three files and can leave an older file in place if it
cannot remove it. Counts and reasons come from the callback that wrote the file. The child takes reasons
from failed designs, then all conditions, the baseline (when present), and the report. It keeps the first occurrence of
each reason, selects the last 20 and cuts each to 240 characters. Later updates for the same revision
repeat those counts and reasons. Elapsed time, estimated time remaining and visible conditions come from
the current callback. It selects up to four rows, with active rows first, followed by stopped or failed,
waiting and completed rows. A condition ID has at most 120 characters in the update. Its stage can be
null before work starts.

The GUI handles the newest pending update for continuous-field (`optimization_v1`) studies. For a new revision, it reads the file and applies the text
and plot together. If that file is gone, it drops the update. Further samples for the displayed
revision reuse the report and refresh the text. The `optimization_live` view keeps the objective axes and mass
requirements. Each design has `batch.status = not_read_live`. Reading this view opens no batch or
condition files. At the end, the GUI opens only the advertised `report`. It uses the study directory
and the matching condition result to show the strict verdict, any study exception, and the inlet and
final bounds. A terminal event without a report opens no file. If the last save failed after a
study update, a saved report with status `running` shows the last saved progress. Its result controls stay disabled.

`optimization.export_ntop` supports continuous-field (`optimization_v1`) studies only and takes `study_dir`, `design_index`, `out_parent` and two or three sample
`counts`. Each export creates `ntop-design<index>-<UTC time>-<6 hex digits>` under the selected parent.
The `directory` role gives that folder. The roles `csv_L`, `csv_t`, `csv_geometry`, `csv_controls` and
`provenance` give `Lfield.csv`, `tfield.csv`, `geometry.csv`, `controls.csv` and `provenance.json`,
respectively. The first two CSV files are nTop scalar point maps. Each row contains
`X,Y,Z,S` in mm without a header. XY studies use Z = 0 mm. XYZ studies use the sampled Z.
The geometry and control tables have column headers. Cancelling a different study allows the export to finish.
