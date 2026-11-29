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
handshake contains no library or store path. The worker has seven public operations and an empty
route list in this version.

## Operations

The [schema files](../python/applications/protocol/schemas/v1) specify the fields.
Each operation file has `$defs/params` and `$defs/result`. The worker validates input with
JSON Schema Draft 2020-12 and local references. The contract tests also validate responses.
Each number schema gives its unit in `x-unit`. A count is an integer.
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
kills it. A lost connection fails pending queries. A later query can start a replacement worker
in the same store after the previous process exits.

The public `job.event` and the private child notification schemas reserve the message formats
for jobs. A lifecycle event uses `seq`. A sample uses `after_seq`. Each private direction
accepts only its own notifications. An invalid private notification closes that channel.
The current worker starts no job children. The design for step 7.4 specifies Python
`Popen` with `CREATE_NEW_PROCESS_GROUP` for each Windows job child.
