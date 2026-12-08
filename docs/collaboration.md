# Collaboration and task handoff

This agent procedure has no Chinese companion.

Use this guide with [AGENTS.md](../AGENTS.md).
Use [docs/README.en.md](README.en.md) and [docs/architecture.md](architecture.md) for current documents and module boundaries.
Use [docs/agent-hazards.md](agent-hazards.md) for active hazards matched to changed paths.
Keep all public text free of local absolute paths and private data.

## Start a task

1. Confirm scope, write boundaries, and open gates in the task brief.
2. Start a new task on a dedicated branch and worktree from `origin/main`.
   Import project code from that worktree, never from another checkout.
3. Run the [environment checks](../AGENTS.md#3-work-setup-and-environment) with the interpreter on line 1 of `.venv-path`.
   Repeat them only when the interpreter, lock, or installed packages change.
4. Keep test, build, and packaging caches inside the worktree `.cache/`.
   Do not write test, build, or packaging files into the user `LOCALAPPDATA` or home preferences directory.

### Worktree setup

Keep one worktree for each active branch.
Point `.venv-path` to the locked shared interpreter without installing this checkout editable into it.
Do not link `native/lib/<host>` with a symlink or junction.
`engineering/scripts/pre_push_check.py` rejects linked `native/lib` directories.
Copy validated published native images when a worktree needs isolated images.
Use the primary checkout images only during read-only tests.

Native builds use `engineering/scripts/build_native_dependencies.py`.
That build entry calls `python -m engineering.scripts.generate_native_model_coefficients` for model headers.
Both scripts require outputs under the build worktree's own `.cache/` (for example, `.cache/native-deps/generated/`).
Do not point `--cache` or `--output` at another worktree or at the primary `.cache/native-deps/`.
Never rebuild CoolProp or write into the primary `.cache/native-deps/` without explicit user approval.
Protect the recorded CoolProp archives listed in `.agents/rules/tm1-local-data.md`.

| Setting | Scope and rule |
| --- | --- |
| `TPMSHX_GEOMETRY_EXTENSION`, `TPMSHX_PREPARATION_EXTENSION`, `TPMSHX_RESULT_EXTENSION` | Select published extensions (at most one build per process). On Linux x86_64, set `TPMSHX_RESULT_EXTENSION` only. |
| `RunControl` (`native_library`, `native_table_directory`) or `--native-library`, `--native-table-directory` | Select the solver library and table directory for source solves (`TPMSHX_NATIVE_SOLVER_EXTENSION` does not select it). |
| `TPMSHX_NATIVE_SOLVER_EXTENSION` | Select the solver extension for native tests using `tests/python/native/shared_library.py`. |
| `TPMSHX_SOLVER_EXTENSION` | Select the solver extension for `tests/python/native/test_cpp_quick_design.py`. |
| `MPLCONFIGDIR`, `XDG_CACHE_HOME`, `PYINSTALLER_CONFIG_DIR` | Point tool and packaging caches into worktree `.cache/` instead of user home or `LOCALAPPDATA`. |

For GUI subprocesses and packaged desktop runs, point the user data root to a temporary directory.
Use `LOCALAPPDATA` on Windows, or `HOME` and `XDG_CONFIG_HOME` on macOS and Linux, so runs never touch real user preferences.

On Windows, set explicit UTF-8 encoding for text output and subprocess capture.
Repository and cache paths can contain non-ASCII characters.
Windows has no POSIX signal mask and can refuse unprivileged symlinks.

## Multi-agent work

Assign each active change task one owner, one branch, one worktree, and a disjoint write scope.
One shared file has only one active writer at a time.
Parallel writer count follows user decisions rather than a fixed number.
One writer per file, one heavy job per host, sequential merges, and the cache limit always apply.

The coordinator owns task assignment, shared-file arbitration, the heavy-job slot, and the merge queue.
Each worker brief must state the goal, base commit, worktree, branch, and write scope.
It must also list required checks, open gates, and matching hazards from `docs/agent-hazards.md`.
Wait for a dependency task to merge and pass `main` CI before starting dependent work.
Branch early only when the coordinator authorizes it.

### Heavy-job slot

Run only one heavy job at a time on a machine.
Heavy jobs cover native builds, image publication, full test suites, desktop packaging, timing runs, and full solver acceptance.
Track active heavy slots, process IDs, exit codes, and restart recovery in `.cache/coordinator/HEAVY-QUEUE.md` of the primary checkout.
Do not publish primary native images while another worktree runs tests against them.
Tell linked workers before a publish and run their affected tests again after it.

### Task status

Register each active task in `.cache/active-tasks/<task>.md` of the primary checkout.
Record owner, branch, worktree, write scope, checks, PR number, and open gates.
Read existing active-task files before you start so write scopes do not overlap.
Remove a task status file only after the task closes and all open gates pass.
Do not delete another task's status file during cleanup.
If a worktree is missing for an open record, confirm with the coordinator and ask the user before removal.

## Environment recovery

When a locked environment is missing or fails its checks, stop dependent work and recover under standing task authority:

1. Use the exact lock in `engineering/requirements/` (`base.txt` for shared solving, `desktop.txt` for desktop packaging, `bo.txt` for Bayesian optimization).
   Do not install `requirements.txt` into the shared solving environment, and do not install TM1 editable into it.
2. State the impact and keep a rollback path before you change any shared environment or `.venv-path`.
3. Create a fresh isolated environment from the exact lock instead of mutating an environment that another active task uses.
4. Run `python -m tm1.development.runs.tools.check_locked_environment` with the applicable lock and `python -m pip check`.
5. Switch `.venv-path` only after both checks pass.
   If dependency versions must change, update both `pyproject.toml` and the exact lock in the same PR.

## Related-change record

Trace every consumer along the real call chain before you edit code.
Update all affected callers, adapters, file readers, tests, and documents in the same PR.
A literal label test does not cover a unit, schema, or calculation change.
Trace dynamic names, string lookups, reflection, and cross-language C++/Python consumers manually.

Record these items in the PR Related-change section:

- Changed paths and affected public or native contracts.
- Direct-importer test files listed by `pre_push_check` and their run results.
- Indirect, dynamic, and cross-language consumers traced.
- Replaced code and exclusive files removed in the same PR.

### Complete code retirement

Remove replaced code, dead helpers, and exclusive tests or fixtures in the same PR.
Do not keep unused shims or old-format fallbacks unless the user asks for them.
If a replaced item must stay temporarily, record the owner, exact removal condition, and follow-up PR in Open gates.
Adopt exploratory code from `.cache/` into production only when it has a production caller and tests.
The adopted code must also have clean module boundaries and approved physical scope.

## Test scope

Run the existing tests for every changed file.
Add only minimal tests that fail without the fix and pass with it.
Test unit conversions and schema boundaries directly without combinatorial repetition.
Write test outputs to temporary directories, never to tracked paths or user data directories.

Do not add these test types:

- Offscreen Qt pixel coordinates or fixed layout margins.
- Internal mock call-count assertions that pin private implementation details.
- Tests that import deleted symbols to assert `ModuleNotFoundError`.
- Tests for impossible states already rejected by public contracts or types.

## Synchronize and review

The coordinator owns the merge queue.
Merge one PR at a time in sequential order.

1. Keep the branch synchronized with `origin/main` through clean merges or fast-forwards.
   Keep branch history. Do not force-push or overwrite another owner's commits.
2. Run every direct-importer test file printed by `pre_push_check`.
   Request the heavy-job slot if a check reports `pending heavy`.
   Trace indirect, dynamic, and cross-language consumers manually.
3. Run `python -m engineering.scripts.pre_push_check` on the clean committed head before review and push.
   A skipped check or `pending heavy` result is not a pass.
   Using `git push --no-verify` requires coordinator approval.
   A passing pre-push hook never replaces independent review.
4. Before solver, closure, or pipeline behavior changes merge, run the applicable numerical verification and experimental validation.
   Include Shanghai 2D and 3D air cases and water Nu checks when applicable.
   Run the full reference compare on the final head only.
   Repeat it only if a review fix changes code that the reference tool runs.
5. Wait until zero `main` CI runs are active and the PR branch is up to date with `origin/main`.
   Wait until review passes and all required PR CI checks pass.
   Merge with a merge commit. Do not bypass repository protection.
6. After merge, wait for merged-main CI to pass before starting the next merge.
   If `main` CI fails, keep the failure record, triage immediately, prioritize the fix PR, and hold unrelated merges.
7. Update the PR body and delivery record with `engineering/scripts/pr_evidence.py`:
   - Replace the `.github/PULL_REQUEST_TEMPLATE.md` Delivery evidence placeholder with `pr_evidence.py render` output before running `validate`.
   - Re-render a `draft` block in `--mode final` after PR CI passes, before final validation.
   - When rendering `--mode final` from the primary checkout or another worktree without `.cache/pre-push/<head>.txt`, pass `--pre-push-record <path>`.
   - Pass `--pr <n>` with `--mode main` for post-merge `main` CI evidence.
   - Report PR CI, merged-main CI, desktop acceptance, and experimental validation as four separate channels.
   - Each channel uses `not_run`, `not_applicable`, `passed`, or `failed`.
   - A `passed` desktop acceptance or experimental validation row must cite a recorded evidence source.
8. After merged-main CI passes, post the merge summary and fast-forward clean local `main` when ready.

### Batch delivery

When several small independent PRs share one milestone, track them in one delivery table.
Include PR number, head SHA, tier, review verdict, PR CI, and merged-main CI.
Merge them one by one under the sequential merge rules above.

### Independent review

Every PR needs an independent review of the latest commit in a fresh context without the author's chat history.
A clean merge from `origin/main` that keeps the exact patch identity does not invalidate a prior review of that patch.
Run review again if any conflict resolution or new code change occurs.

- **Cross-model review**: Required for changes to physics, numerics, units, file formats, public or native interfaces, platform behavior, or project rules.
- **Dual cross-model review**: Required for architecture plans (including off-Git plans) and agent-rule changes.
- **Advisory hint**: `pre_push_check` prints `review_tier_hint` as a suggestion only.
  The coordinator selects the actual review tier from the semantic criteria above.
- **Default pairing**: Neon reviews Astra, Astra reviews Neon, and Astra or Neon reviews Opus.
  If the default model is unavailable, use another different model and record the reason in the PR review table.
- **Docs-only exemption**: Spelling, link, or formatting edits with zero meaning change need no independent review.
  For this exemption, `check_docs.py` must pass and the PR must state the reason.
- **CI-repair exemption**: A narrow CI-repair fix of at most 10 changed lines in workflow or CI scripts can use one independent review.

Reviewers must validate claims against real code, diff, and test evidence, not author prose.
Each blocking finding must cite file, line or symbol, concrete defect, and required fix.
Use clear verdicts: `approve`, `approve with non-blocking notes`, or `request changes`.
Escalate to the coordinator if review reaches round 4, and to the user at round 5 or above.

## Handoff record

Keep private local handoffs in `.cache/<task>/HANDOFF.md` of the primary checkout.
Use a GitHub issue only for cross-machine handoffs, with zero local paths or private data.
For blocked, multi-PR, owner-change, or incomplete-retirement tasks, record all eight handoff fields in the PR or local handoff:

1. Goal and current status.
2. Base commit, branch, and head SHA.
3. Completed work and validated evidence.
4. Remaining work and exact next step.
5. Open gates, deferred items, and removal conditions.
6. Known hazards or environment constraints.
7. Exact file paths owned or touched.
8. Owner transfer or resume conditions.

<a id="storage-retention"></a>

## Storage retention

Protect all paths and archives listed in `.agents/rules/tm1-local-data.md` of the primary checkout.
This includes recorded CoolProp archives and `data/raw_data` junctions.
Resolve relative paths in `.agents/rules/tm1-local-data.md` from the primary checkout.
Never commit or upload `data/` or `.cache/` content to the public repository.
Never archive a whole `.cache/` directory recursively.

- **Deletion approval**: Deleting even a single research file requires user approval.
  Any bulk deletion (including rebuildable files, branches, or worktrees) requires an exact user-approved path list.
  Never select deletion targets by pattern, age, or directory.
  On Windows, move deleted local files to the Recycle Bin instead of permanent deletion.
- **Worktree and environment cleanup**: Confirm zero active consumers before you remove any worktree or environment.
  Close and delete merged branches only after merge, `main` CI, and evidence checks finish.
- **Evidence integrity**: Do a spot check of archive restores before deleting source copies.
  Keep raw data, paper and GCI evidence, and failure records.
  Never rewrite a failure verdict into success.
- **Shared files and space accounting**: Never hard-link mutable build outputs into saved evidence.
  Replace shared snapshots atomically through the TM1 writer, never in place.
  Deduplicate fixed snapshots with hard links without following junctions (`rmdir` only for a junction, never recursive delete).
  Report allocated bytes (counting each hard-linked file once) and the volume free-space delta after cleanup.

## Tool instruction entry points

`CLAUDE.md` must contain `@AGENTS.md` only (`check_docs.py` enforces this on every commit).
Do not put project rules in the user-home `.claude/CLAUDE.md` file or in ancestor `CLAUDE.md` files.
Claude loads those files automatically and causes silent drift.
