# Agent hazard index

This index lists open hazards that need an action from the next worker.
It is not a history log. It has no Chinese companion.

- `engineering/scripts/pre_push_check.py` prints the rows whose path patterns match the changed files.
  The coordinator copies matching rows into task briefs. Agents do not load this file at each start.
- Remove a row when an automatic check stops the hazard and its failure output gives the fix,
  or when the dependency closes.
- The limit is 15 rows. At the limit, the coordinator reviews, merges, or assigns rows.
- The coordinator edits one row at a time. A row points only to an approved rule or check.
  Row IDs do not change. Do not use the ID of a removed row again.
  A row that adds or changes a required action for workers is a rule change.
  It needs two reviewers of different models ([AGENTS.md](../AGENTS.md#5-review-and-delivery)).
- Use only repository-relative paths and public CI links. Do not copy local logs, local paths, or personal data.
  `engineering/scripts/check_docs.py` checks the row count and rejects local absolute paths.

<!-- retired-ids: H2, H3 -->

| ID | Paths | Symptom | Cause | Action | Check | Owner | Opened |
| --- | --- | --- | --- | --- | --- | --- | --- |
| H1 | `python/applications/gui/*`, `python/development/runs/_smoke_boot.py`, `tests/python/conftest.py`, `tests/python/integration_tm1/*` | macOS GUI tests exit with code 139 (`Fatal Python error: Segmentation fault`) inside `ExpandedNavRail._rebuild` or `ReadoutStrip._rebuild`. | Cyclic garbage collection on a worker thread releases PySide6/Shiboken6 6.12.0 wrappers of main-thread objects (use after free in `mainThreadDeletionHandler`). PR #419 is the fix: `main_thread_gc.install` disables automatic collection and collects on the Qt main thread. | Call `main_thread_gc.install` at each new `QApplication` creation point (including fresh test subprocesses). Do not enable automatic collection again, and do not call `gc.collect()` on a worker thread. If the crash occurs again, do not add retries, skips, or quarantine. Send the run link to the coordinator. | `audit_import_graph.py` limits `QApplication()` in `python/` to `applications/gui/main.py` and `development/runs/_smoke_boot.py`, and forbids `gc.collect` or `gc.enable` in `python/` outside `main_thread_gc.py`. In `tests/python/` (excluding `conftest.py`), it requires `main_thread_gc.install` for bare `QApplication()` calls and for subprocess-capable test modules (ordinary in-process tests can reuse `instance() or QApplication(...)`). See `test_gui_app_disables_automatic_gc_with_main_thread_timer` and macOS CI integration tests. | Coordinator | 2026-11-24 |
| H4 | `tests/python/*`, `python/applications/gui/controllers/user_storage.py` | Fresh GUI subprocesses or packaged desktop runs write appearance and user files to the real user preferences directory. Later runs read them and change GUI state. | `tests/python/conftest.py` isolates in-process pytest sessions only. Child GUI subprocesses and packaged runs do not inherit Python monkeypatches. On Windows, changing `LOCALAPPDATA` alone does not redirect Qt `QStandardPaths`, and GUI startup creates directories through `user_storage._directory()`. | Before opening the GUI in a subprocess, target account, or isolated profile, confirm Qt path isolation. Every Qt `QStandardPaths` directory must resolve inside an approved temporary root. Stop that acceptance run if you cannot prove isolation. Do not use Qt test mode. | `tests/python/conftest.py` autouse fixture isolates in-process pytest (tested in `tests/python/test_user_storage.py`). No automated guard covers child subprocesses or packaged desktop runs yet. | Coordinator | 2026-11-27 |
| H5 | `tests/python/test_ui_*.py`, `tests/python/test_workbench_*.py`, `tests/python/gui_*_support.py` | A GUI test passes alone and fails after another test in the same worker. Example: `test_numeric_inputs_rule_a_left_aligned_with_unit_suffix` after `test_empty_state_preset_button_applies_shanghai`. | Tests share one main window and a test did not set the window state that it needs. | Set the window state that the test needs (dimension, mode, page) at its start, and restore it at the end. Run the complete changed test file, not only single nodes. | None yet (CI runs whole modules in one worker). | Coordinator | 2026-11-27 |
| H6 | `native/geometry/*`, `native/solver/*`, `native/include/*`, `python/cpp_interface/*` | A pytest run in a worktree hangs or fails to load a native library while the native images of the primary checkout are published again. | Worktrees link the native images of the primary checkout. A publish replaces the files while test processes use them. | Publish native images only with the [heavy-job slot](collaboration.md#heavy-job-slot) and while no test run uses them. Tell the workers that link the images. Run their affected tests again after the publish. | None yet (heavy-job slot rule). | Coordinator | 2026-11-27 |
