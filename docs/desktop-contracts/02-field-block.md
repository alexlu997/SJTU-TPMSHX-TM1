# Contract 02: Temperature Field Block (`tm1.field-block/0`)

- **Status**: Frozen specification (`tm1.protocol/1`, wire format `tm1.field-block/0`)
- **Flow**: Engine Worker -> Desktop Shell (Tauri Rust) -> Frontend

## 1. Purpose

Transfer one completed run's primary grid and three scalar temperature fields in one immutable binary block. The Worker owns result interpretation. Rust owns transport, validation, and release. React renders cells, slices, and surfaces and probes the original values. Keep numerical arrays out of JSON, base64, and Worker stdout. Do not export HDF5 files, metrics, solver histories, arbitrary datasets, or display meshes through this contract.

## 2. RPC Inputs and Outputs

Advertise both operations in `protocol.hello.operations` under `tm1.protocol/1`. Use the existing framed JSON-RPC control channel with string request IDs. Reject unknown parameters with `-32602 protocol.invalid_arguments`. Section 11 specifies the complete success payload.

- `result.export_field_block({job_id, expected_result_id?})` -> descriptor. Both IDs are nonempty strings. Omit `expected_result_id` on first load if unknown. Always return `Ta`, `Tb`, and `Ts` together; accept no field selector or path parameter.
- `result.release_block({resource_id})` -> `{released: boolean}`. Only the owning Rust session calls this operation. It never deletes run outputs.
- React requests a descriptor from Rust by owned `job_id`, then requests bytes by `resource_id` only. Rust returns the unmodified file as a binary IPC response (`ArrayBuffer`), not a JSON byte list. Rust releases the Worker resource after copying, including on read failure. Cancel or discard through Rust if the view closes before reading. Do not expose generic RPC, filesystem paths, or raw filesystem APIs to React.

## 3. Units

`length_unit: "m"` applies to all edges. Each field has `unit: "K"`: `Ta` fluid A, `Tb` fluid B, `Ts` solid. Do not assume fluid A is hotter. Convert units only for display. Compute the shared color range from the three original arrays, not rounded labels.

## 4. Coordinates

Use the saved result grid, never the current editor state or a recomputed preview. `axis_order` is `["x","y"]` or `["x","y","z"]`; `dimension` equals its length. Use the same right-handed axes and minimum-corner origin as `tm1.grid-preview/0`. Omit `z` in 2D, even if the case specifies a physical depth. Each axis has `cell_shape[d] + 1` finite, strictly increasing edges from zero to the domain extent. Preserve nonuniform spacing. Cell `i` spans edges `i` and `i + 1`; use their midpoint for its center. For picks, use half-open intervals `[edge[i], edge[i+1])` except that the last cell includes its upper edge. Reject points outside the domain.

## 5. Binary Encoding

`dtype: "float64-le"` specifies IEEE 754 binary64, little-endian, 8 bytes per value, for edges and fields. The file starts at byte zero with the first `x` edge. It has no header, padding, compression, stride gaps, or trailer. The separate RPC descriptor is authoritative. Read with explicit little-endian decoding or a `Float64Array` on a little-endian host. Keep `float64` values for probes; GPU display buffers may use `float32`.

## 6. Shape and C-Order

`cell_shape` contains positive integer counts in `axis_order`, not requested counts. `edges` lists axis records in that order, then `fields` lists `Ta`, `Tb`, and `Ts` in that order. Each record specifies `shape` and zero-based `offset_bytes`. The first offset is `0`. Each next offset equals the previous offset plus `8 * product(previous.shape)`. `byte_length` equals the end of the last record and the exact file length. All sizes and offsets are safe JSON integers (`<= 2^53 - 1`). Use checked arithmetic before allocation or slicing.

`order: "C"` applies to each array. The last axis varies fastest. For a field with shape `[Nx, Ny]`, the element index is `i * Ny + j`; for `[Nx, Ny, Nz]`, it is `(i * Ny + j) * Nz + k`. Multiply by 8 and add the field offset. Do not transpose data to match the screen.

## 7. Association and Components

`tm1.field-block/0` accepts only `association: "cell-centered"` (TM1 `location="cell"`), `shape = cell_shape`, and `component: null` (scalar). Grid edge arrays are coordinates, not sampled fields.

Reserve `node-centered` for one extra sample along each axis and `face-centered-x`, `face-centered-y`, and `face-centered-z` for one extra sample along the named present normal axis. Future pressure scalars or vector velocity components must declare their actual association and use separate records with distinct `component` (`x`, `y`, `z`), not interleaved triples. Reject those extensions in `tm1.field-block/0`.

## 8. Identity and Version

The Worker resolves only a `completed` `run.full` or `run.resume` job's registered `outputs.result` and `outputs.metrics`. Use `load_result_header`, `load_result_field`, and `load_metrics`. Match the header `result_id` to each field's `source_result_id`, metrics `source_result_id` (not metrics `result_id`), and any `expected_result_id`. Verify field names, axes, grid edges, association, shape, and units against the same header. Do not combine different snapshots. Completion does not imply convergence or design qualification; keep those indicators separate.

Echo `job_id`, header `result_id`, `schema_version`, and `backend_version`. `format` versions the wire layout independently. Each export creates a fresh opaque `resource_id` (128 random bits, 32 lowercase hex digits), bound to the Worker session, job, result, and immutable descriptor. Never reuse a handle. Rust rejects unknown formats, unsolicited or mismatched descriptors, and stale handles. React matches the active request and result before displaying bytes and discards late replies.

## 9. Errors and Missing Data

On the Worker JSON-RPC boundary, return `error.data = {code, message, details}` with `-32602 protocol.invalid_arguments` for malformed parameters and `-32000` for the domain codes below. Include safe context such as `job_id`, `field`, `required_bytes`, or `limit_bytes`, never local disk paths. The Desktop Shell (Rust) validates descriptors, handles, and binary payloads locally and returns localized user-facing error strings over Tauri IPC rather than forwarding raw Worker error objects to React.

| Code (Worker RPC) | Condition |
| --- | --- |
| `job.not_found` / `result.not_ready` | Unknown job / wrong route or state |
| `result.missing` / `result.field_missing` | Missing registered result or metrics / absent required temperature |
| `result.identity_mismatch` | Expected, header, field, or metrics identity differs |
| `result.invalid` | Invalid source metadata, grid, arrays, or nonfinite values |
| `block.too_large` / `block.busy` | Block exceeds single-block cap / active reservations leave insufficient session capacity |
| `block.io` | Exchange write or cleanup fails |
| `block.unavailable` | Worker exchange session is not enabled |

Local Desktop Shell (Rust) validation additionally rejects unknown formats, mismatched/unsolicited descriptors, invalid or stale read handles, file-length/offset/encoding mismatches, and nonfinite or non-increasing edges before delivering bytes to the WebView.

All three fields and all samples are required. Reject NaN and infinity. Never zero-fill, omit a field, silently resample, or display partial results. Return no usable handle on export failure. A well-formed unknown or already released ID returns `released: false` on `result.release_block` without filesystem lookup or error.

## 10. Publication, Access, and Cleanup

1. Rust sets `TM1_FIELD_EXCHANGE_ROOT` only in the private Worker process environment to an app-private directory outside run directories. The Worker creates and authorizes a fresh, owner-only subdirectory named by a random 32-character lowercase hex token and returns that token as `protocol.hello.result.field_exchange_session` on the private channel. Rust validates the token and pins the directory under its known root. Without an authorized session, disable export. Do not accept a directory from React or any export request.
2. Limit each field block to **64 MiB (67,108,864 bytes)** and limit total outstanding exchange bytes **per Worker session to 128 MiB (134,217,728 bytes)** across `tm1.field-block/0` and `tm1.surface-mesh/0`, including in-progress reservations. Compute `8 * (sum(n + 1 for n in cell_shape) + 3 * product(cell_shape))` from the validated grid before loading field arrays or writing. Reserve atomically and reject overflow. A 2,000,000-cell field triplet uses 48,000,000 bytes before edges.
3. Create an exclusive temporary file in the session directory. Write and validate all arrays, verify final length, flush, sync, and close. Atomically publish to `<resource_id>.bin` in the same directory without replacing an existing file. Register before replying. On failure, remove temporary or unpublished files and release quota only after all owned files are removed.
4. Rust accepts only live IDs from its private descriptor registry, never a caller-provided filename or descriptor. Open relative to the pinned directory, rejecting symlinks, junctions/reparse points, hard links, and non-regular files. Validate containment and length on the opened handle, then read from that same handle within the cap. Check offsets, shape, encoding, finite values, and strictly increasing edges before delivery.
5. Consume once. Close the file before release, including on Windows. Rust serializes read and discard, releases in a cleanup path, and invalidates the local handle. The Worker unlinks only its registered file and returns `released: true`; retain a failed deletion for retry and keep it counted against the session cap until deletion succeeds. Release on view cancellation, replacement, and shutdown. On IPC disconnect, the Worker cleans the session including temporary files. On Worker exit, invalidate all handles. On next startup, reclaim only app-owned orphan session directories after acquiring their exclusive lifetime lock; skip live sessions and never follow links or touch saved runs.

## 11. Minimal Reference Example

Example RPC params: `result.export_field_block` with `{"job_id":"j1"}`. IDs and backend version are illustrative. Success `result`:

```json
{
  "format":"tm1.field-block/0", "resource_id":"0123456789abcdef0123456789abcdef",
  "job_id":"j1", "result_id":"r1", "schema_version":"three_module_v1", "backend_version":"example",
  "dimension":2, "axis_order":["x","y"], "cell_shape":[2,1], "length_unit":"m",
  "dtype":"float64-le", "order":"C", "byte_length":88,
  "edges":[
    {"axis":"x","shape":[3],"offset_bytes":0},
    {"axis":"y","shape":[2],"offset_bytes":24}
  ],
  "fields":[
    {"name":"Ta","unit":"K","association":"cell-centered","component":null,"shape":[2,1],"offset_bytes":40},
    {"name":"Tb","unit":"K","association":"cell-centered","component":null,"shape":[2,1],"offset_bytes":56},
    {"name":"Ts","unit":"K","association":"cell-centered","component":null,"shape":[2,1],"offset_bytes":72}
  ]
}
```

Reference bytes: `struct.pack("<11d", 0, 0.01, 0.03, 0, 0.02, 400, 390, 300, 310, 350, 348)`. Probe `(0.02, 0.01)` m -> cell `(1, 0)` -> `Ts = 348 K` at byte 80. `result.release_block` with `{"resource_id":"0123456789abcdef0123456789abcdef"}` returns `{"released":true}` on first release.
