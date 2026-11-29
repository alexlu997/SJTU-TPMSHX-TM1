# TM1 worker protocol

[中文](protocol.zh-CN.md)

The desktop application starts one worker for each window. The source command is
`python main.py worker --job-store DIR [--native-library PATH] [--native-table-directory DIR]`.
The window uses a new UUID under the session manager's `jobs/` directory. The worker appends
diagnostics to `worker.log` there. The CLI calculation modes run in their own process.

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
handshake contains no library or store path. The worker advertises twelve operations and three routes:
`run.full`, `run.resume` and `quick_design.search`.

## Operations

The [schema files](../python/applications/protocol/schemas/v1) specify the fields.
Each operation file has `$defs/params` and `$defs/result`. The worker validates input with
JSON Schema Draft 2020-12 and local references. The contract tests also validate responses.
Each number schema gives its unit in `x-unit`. A count is an integer.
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
| `case.resolve_inlet_flow` | Normalized configuration | Both inlet speeds in m/s |
| `case.preflight` | Normalized configuration | Errors, warnings and information. Each finding has a code, message and details. A text-only finding has a null code. |
| `design.sensitivity_sweep` | Topology, fixed inputs, two different axes, screening metric and 3–25 steps | Axis values and a grid indexed by y, then x. A failed point is null. The response gives the failure count, first failure and scope note. |

One query thread owns native queries and cache warm-up. It processes requests in arrival order.
A short query behind a sweep waits until the sweep finishes. The GUI receives replies in its
event loop. Each form checks its revision before it displays a result. A manual grid keeps its
counts. A run retains its preflight token until the last confirmation. An edit, a cancellation
or a window close prevents an old confirmation from starting the run.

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
The point query maps rejection by `Sco2NuConfig.validate` to `input.invalid`. Preflight maps
`InvalidGeometryError` to the same code. An unclassified native exception gives an internal error.
Existing exception text can contain host paths.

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
`events.jsonl` before delivery. A restart drops an incomplete last line. Progress and iteration samples
are held in memory. Each sample records the preceding lifecycle sequence number in `after_seq`.
Lifecycle events use consecutive sequence numbers starting at 1. The submit reply includes all events up
to its `last_seq`. Later events arrive as `job.event` notifications. After reconnecting, the GUI reads
status, pages the lifecycle log up to that fixed sequence number, then applies buffered events in order.

The worker starts `main.py worker --job-child JOB_DIR` with private pipes. The child holds
`child.lock`, starts its control reader and sends `child.ready`. The worker records the running state
before sending `child.start`. That message contains the requested stop flags, the resolved native library
and the resolved table folder. A null table folder preserves the native driver's default. The child reads
the CPU limit from `job.json`. A null limit selects the automatic budget. On Windows the child uses
`CREATE_NEW_PROCESS_GROUP` and an unnamed Job Object. The worker creates the Job Object before the child.
It gives the child only the standard handles and the Job Object handle, which is also in `TM1_JOB_OBJECT`.
The venv `python.exe` can be a launcher that starts the real interpreter. As its first step, the real
interpreter assigns itself to the Job Object and closes the inherited handle. Thus each process that it
starts belongs to the Job Object. If this assignment fails, the child ends before `child.ready`. After the
start, the worker assigns the launcher and records the `spawned` event. If that assignment fails, the worker
stops the child, and the job fails with `worker.child_start_failed`. No child waits suspended for the worker.
On POSIX the child uses a new session. The worker detects the child exit from the process, because a
descendant can keep the output pipe open. After the exit, the original worker terminates any remaining
group members, so each copy of the pipe closes. Then it reads the pipe to its end and records the terminal
state after the last event of the child. The exit cancels the start deadline. A `child.ready` that the worker
reads after the exit starts nothing. A worker crash leaves the child free
to save at its next boundary. Each child writes its output to `child.log`. The GUI reads the last
500,000 bytes, skips leading UTF-8 continuation bytes and replaces invalid text.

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
| Planned `optimization.study`, `optimization.resume`, `optimization.repeat` | Yes | Yes | Pause | New `optimization.resume` job |
| Planned `optimization.export_ntop` | No | No | Finish | None |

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
`k_s_W_mK`, `prop_model`, `height_m` and `jobs`. It also needs exactly one of two outputs. A worker job gives
`output_dir`. The CLI `design` gives `workbook_file`. A worker submit without `output_dir` gives
`protocol.invalid_arguments`, and the worker registers no job. `jobs` is a nonzero joblib request: `-1` is all CPUs
and `-2` is all but one. A null `jobs` requests the CPU budget. The budget B is the native thread limit of the job
CPU limit. A search with two or more candidates uses W = min(request, B, candidates) loky processes. The
`RunControl` of each candidate in a process gets the budget B // W. Other searches run serially in the route
process with the budget B. These are W = 1, `jobs = 1`, fixed mode, and one or zero candidates. The Quick Design
native call does not take a thread count, so the budget does not set native threads. The handler creates the new
`output_dir`. An existing directory gives `job.output_exists` and no write. The worker form writes only
`quick_design.json` in that directory, with the output role `record`. The CLI form writes only the workbook, with
the role `workbook`. The summary is empty.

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
