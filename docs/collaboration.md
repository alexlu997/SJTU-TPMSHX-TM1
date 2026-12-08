# Collaboration and task handoff

This agent procedure has no Chinese companion.

Codex, Claude, and Antigravity use the same [project rules](../AGENTS.md), [setup instructions](../README.en.md), and [architecture](architecture.md).
Use [docs/agent-hazards.md](agent-hazards.md) for active hazards matched to changed paths.
Keep task decisions in a handoff record. A chat's private context is not a handoff record.
Existing authorization and open acceptance conditions stay valid when the owner or tool changes.
Keep all public text free of local absolute paths and private data.

Use the [standing task authority](../AGENTS.md#1-task-scope-and-authority) for Git actions.
Follow the user's limits for each task.
For a broad goal, investigate and propose a direction with acceptance conditions.
Get the user's direction before implementation.
Then complete the agreed work, including retirement and necessary validation, without approval at each step.

## Start a task

1. For a change task, name one owner, the write scope, a coordinator, and a reviewer if the task needs review.
   If the user names no other coordinator, the owner is the coordinator.
   Use one worktree and branch for each independent change task, and use them again for continued work on that task.
   Read-only work does not need a new worktree. Keep one writer for each file.
   For a heavy job, use the [heavy-job slot](#heavy-job-slot).
2. The coordinator does a check of the primary checkout and fast-forwards a clean `main` to `origin/main`.
   Record the base commit. Keep local changes or diverged history for inspection before selecting an integration action.
3. Start the task branch from that commit and record the worktree and branch in the [task status](#task-status) file.
4. Select the interpreter through the task's ignored `.venv-path`.
   Shared environments contain dependencies only and stay outside task worktrees.
   Share an environment only when its applicable lock files match.
   Do the [environment checks](../AGENTS.md#3-work-setup-and-environment) before environment-dependent work.
   Use passing results again only while the interpreter, the lock, and the installed dependencies stay the same.
   Repeat both checks after an environment failure.
5. Import project source from the current worktree. Start applications with `python main.py` from the worktree root.
   For Matplotlib, Qt smoke, packaging, and pytest commands, set `MPLCONFIGDIR`, `XDG_CACHE_HOME`, and `PYINSTALLER_CONFIG_DIR` to ignored `.cache/` paths.
   Keep native table caches in that worktree's ignored `.cache/`.
   Record the actual native library, its source commit, its build identity, and the data revision separately.
   Do a check for references to a worktree that you will remove.

### Worktree setup

A new worktree has no published native libraries and can have no `.venv-path`.

1. If `.venv-path` is missing, set it to the accepted shared interpreter for the task lock.
   If it exists, do a check of it against the same lock.
2. If the task changes native code, build and publish the new libraries before you use them as evidence.
3. If the task does not change native code, use the matching libraries of the primary checkout as follows:

| Setting | Scope and rule |
| --- | --- |
| `TPMSHX_GEOMETRY_EXTENSION`, `TPMSHX_PREPARATION_EXTENSION`, `TPMSHX_RESULT_EXTENSION` | Select published extensions (at most one build per process). For independent result evaluation on Linux x86_64, set `TPMSHX_RESULT_EXTENSION` only. |
| `RunControl` (`native_library`, `native_table_directory`) or `--native-library`, `--native-table-directory` | Select the solver library and table directory for a source solve (`TPMSHX_NATIVE_SOLVER_EXTENSION` does not select it). |
| `TPMSHX_NATIVE_SOLVER_EXTENSION` | Select the solver extension for native tests using `tests/python/native/shared_library.py` or reading the variable directly. |
| `TPMSHX_SOLVER_EXTENSION` | Select the solver extension for `tests/python/native/test_cpp_quick_design.py`. |
| `MPLCONFIGDIR`, `XDG_CACHE_HOME`, `PYINSTALLER_CONFIG_DIR` | Point tool and packaging caches into worktree `.cache/`. |

4. Do not link `native/lib/<host>` with a symbolic link or junction in the worktree (`pre_push_check.py` rejects linked `native/lib` entries).

Native builds use `engineering/scripts/build_native_dependencies.py`, which calls `python -m engineering.scripts.generate_native_model_coefficients` for model headers.
`build_native_dependencies.py` requires its `--cache` build tree under the build worktree's own `.cache/`.
Its `publish` command writes built images to `native/lib/<host>`.
`generate_native_model_coefficients` requires `--output` and `--df-output` headers under the build worktree's own `.cache/`.
Do not point `--cache`, `--output`, or `--df-output` at another worktree or at the primary `.cache/native-deps/`.
Never rebuild CoolProp or write into the primary `.cache/native-deps/` without explicit user approval.
Protect the recorded CoolProp archives listed in `.agents/rules/tm1-local-data.md`.

On Windows, changing `LOCALAPPDATA` alone does not redirect Qt `QStandardPaths` (`GenericConfigLocation`, `GenericDataLocation`, `DocumentsLocation`, `GenericCacheLocation`).
GUI startup creates directories at those Qt paths through `user_storage._directory()`.
Before opening the GUI in a subprocess, target account, or isolated profile, confirm Qt path isolation.
Every Qt `QStandardPaths` path must resolve inside an approved temporary root.
Stop that acceptance run if you cannot prove isolation. Do not use Qt test mode.

On Windows, set explicit UTF-8 encoding for text output and subprocess capture.
Repository and cache paths can contain non-ASCII characters.
Windows has no POSIX signal mask and can refuse unprivileged symlinks.

## Multi-agent work

Use this section when a coordinator runs two or more workers, for example in an Orca run.

1. The coordinator divides the work into tasks and gives each worker one task, one worktree, one branch, and one disjoint write scope.
2. Give each shared helper, manifest, or test support file one owner. Transfer it only after that owner releases it.
3. Parallel writer count follows user decisions rather than a fixed cap.
   Use fewer writers when tasks share files, depend on each other, or wait for review.
   One writer per file, one heavy job per host, sequential merges, and the cache limit always apply.
4. The coordinator owns base commit, write scopes, reviewer assignment, heavy-job slot, merge queue, batch PRs, `main` CI repair, and primary checkout update.
   The coordinator does not edit files in the write scope of a worker.
5. Give each worker a brief with these items:
   - Goal, base commit, worktree, branch, and write scope.
   - Dependencies, agreed limits, and user decisions (upstream task, owner, accepted upstream merge commit, and dependent downstream test nodes).
   - Matching rows of [docs/agent-hazards.md](agent-hazards.md).
   - Applicable lock, native library paths, and checks.
   - Delivery target (reviewed branch or own PR), stop conditions, and report format.
6. A worker that must change a file outside its write scope asks the coordinator first.
   A worker sends questions for the user, blockers, review requests, and results to the coordinator.
7. In an authorized run, messages between a worker and its coordinator need no other approval.
   Messages to other chats need user approval.
8. For a dependency on another task, only the acceptance steps of the dependent downstream nodes wait.
   Independent work continues.
   A downstream branch delivers after it includes the upstream merge commit and the dependent nodes pass.

### Heavy-job slot

A heavy job is a native build, desktop packaging, a full test run, or a heavy numerical run.
Native builds include `build` and `publish` of `build_native_dependencies.py`.
Heavy numerical runs include solves, benchmarks, and byte comparison runs.
Classify a test run by the work that it starts.
A targeted pytest file that starts native solves or native subprocesses is a heavy job.
Targeted pytest files that start no heavy work, `ruff`, `audit_import_graph`, `check_docs.py`, and the [light pre-push check](#light-pre-push-check) are light jobs and can run in parallel.

1. One coordinator approves the heavy-job slot for all runs on a machine.
   Track active slot holder, process IDs, exit codes, and restart recovery in `.cache/coordinator/HEAVY-QUEUE.md` of the primary checkout.
   The slot is held from approval or claim until withdrawal before start, or until the computation and all its subprocesses have stopped.
2. Read `.cache/coordinator/HEAVY-QUEUE.md` before starting a heavy job.
   Planned acceptance jobs can claim an idle slot under standing coordinator rules.
   For all other heavy jobs, ask the coordinator and start only after approval.
3. Do not start or approve a heavy job while another job holds the slot.
4. When a job completes or fails, wait until the computation and all its subprocesses have stopped.
   Then release the slot, record the PID and exit code, and tell the coordinator the result.
5. If you withdraw a job before it starts, release the slot at once and tell the coordinator.
6. If you cancel a running job, keep the slot held until the computation and all its subprocesses have stopped.
   Then release the slot and tell the coordinator.
7. After a restart, the coordinator finds the current slot holder and its process state before approving new work.
8. Do not publish primary native images while another worktree runs tests against them.
   Tell linked workers before a publish and run their affected tests again after it.

### Task status

A task status file in `.cache/active-tasks/<task>.md` of the primary checkout tracks active write scopes, open gates, and handoffs.
The first entry in `git worktree list --porcelain` identifies the primary checkout.
It is a local file. Do not commit it, and do not copy its local paths into a PR.
The task name is the branch name with each `/` replaced by `-` (or a unique short name without a branch).

1. Read existing `.cache/active-tasks/*.md` files before starting a change task so write scopes do not overlap.
2. Create `.cache/active-tasks/<task>.md` with owner, branch, worktree, write scope, checks, PR number, state, open gates, and next action.
   Only the task owner writes this file, except coordinator closeout under step 5.
3. Update the file when the task pauses, resumes, finishes checks, opens a PR, or changes owner or tool.
4. At task closeout, update the PR description or handoff record, confirm open gates, and remove the file.
   A batch worker removes its file after the coordinator accepts its branch.
5. A missing worktree does not show that its task is closed.
   If a file names a missing worktree, the coordinator examines branch, PR, owner, and evidence.
   The coordinator tells the user and removes the file only after user approval.
   If a file seems out of date for another reason, keep it and tell the user.

Status files need no storage measurement when created, updated, or removed.
Do not remove another task's status file during cache cleanup.

## Environment recovery

Standing task authority includes recovery or creation of the locked environment an agreed task needs.
Do these steps before dependent project work starts again (see [first-run.en.md](first-run.en.md)):

1. Explain the failure, affected tasks, planned changes, and recovery method.
   Record the applicable lock, original interpreter and pointers, and active consumers.
   Keep the old environment and its source revision available (if none is usable, record that limit and keep original files).
2. Use the applicable exact lock in `engineering/requirements/` (`base.txt` for shared solving, `desktop.txt` for desktop packaging, `bo-windows.txt` on Windows, `bo-macos.txt` on macOS).
   Build the replacement at its final location outside task worktrees using an existing compatible host Python.
   Record its absolute path and version. This is the explicit recovery exception to `.venv-path`.
   Use the replacement interpreter for installation and recovery checks.
3. Run `python -m tm1.development.runs.tools.check_locked_environment` with the applicable lock and `python -m pip check` from repository root with worktree-local caches.
   Complete the smoke checks and prewarm for the environment's purpose.
   BO and desktop build environments use their own locks and acceptance checks.
4. Switch only the pointer of the affected idle task after these checks pass.
   Keep active consumers on their original environment. Do not modify, rebuild, or remove an environment while another project Python process uses it.
   Do a check of the task through the new pointer.
   If this check fails, restore the original pointer and keep the failure record.
5. Record the replacement, results, changed pointers, and recovery paths.
   Keep the previous environment until the switch passes its checks and active consumers are zero.
   Do the archive and removal checks before later removal.

Install only `engineering/requirements/base.txt`, not `requirements.txt`, in a shared base environment.
Do not install TM1 editable into a shared environment.
Routine launchers install no packages.
A dependency version change needs a scoped PR updating `pyproject.toml` and the applicable lock together.
Keep one accepted environment for each active role: base, BO, and minimal postprocessing.

## Related-change record

Before implementation, trace consumers along the real call chain.
Include relevant configuration, saved files, tests, fixtures, exports, packaging, examples, GUI and CLI labels, documentation, comments, and docstrings.
Trace dynamic names, string lookups, reflection, and cross-language C++/Python consumers manually.
A contract is a behavior, interface, default, unit, limit, command, or file format.
A contract change needs a check of related current text, including Markdown, TXT, and other relevant text files.

Record related changes in the PR description:

- If the change alters no contract, write one sentence that says so. Do not list unchanged items.
- For a contract change, record affected contracts, updates, covering checks, and open items.
- Name the check that covers each consumer. A test that only fixes a literal label does not cover a unit change.
- Give a reason for an unchanged consumer when the reason is not obvious or no check covers it.
- Record direct-importer test files listed by `pre_push_check`, indirect/dynamic/cross-language consumers traced, and replaced code or exclusive files removed.

The reviewer traces consumers from the requirement and diff, then compares them with this record.

## Complete code retirement

For a replacement or removal task, record old code to retire (and new behavior for a replacement) before implementation.

1. Trace public and internal callers, dynamic names, CLI and GUI entries, saved-file readers, exports, packaging, tests, fixtures, and documentation.
   Do a check of actual use. A name such as `legacy` or `old`, a filename, or a search with no hits is not enough evidence.
2. Validate the replacement against current consumer needs and physical, data, and platform requirements.
   Test current save and load together.
   C++ numerical execution and Python application interfaces stay current product capabilities.
3. In the same PR, move consumers and regression coverage to the replacement and remove the replaced code and exclusive files.
   Update entry points, build lists, configuration, exports, and documentation together.
   Do not keep duplicate backup files, unused shims, or old-format fallbacks unless the user asks for them.
4. Do a check of remaining references and run consumer and regression checks.
   For each kept item, record its consumer, reason, and exact removal condition.
   If retirement is incomplete, report implementation and retirement states separately.

During implementation, record each out-of-scope defect with evidence.
After delivery, fix each defect in a separate PR under standing authority.
Explicit read-only tasks stay read-only.

For exploratory code, record the question, success criteria, and adoption or retirement conditions in the task record.
Keep it on `main` only for a stated product, research, or independent-reference use, with its consumer and reassessment condition recorded.
Keep necessary conclusions and uncommitted evidence before retirement.
Keep units, model and algorithm identity and version, metric definitions, and validity states readable in current results.
A change to a reading need does not give authority to remove a supported resume or execution interface.
Give evidence, options, and a recommendation before the user selects a product or algorithm change.

## Test scope

Apply these rules when you add or change regression tests:

1. Add only minimal tests for meaningful behavior added or changed, or for a demonstrated failure fixed.
   Reuse an existing check when it covers that behavior or failure.
   Prefer a few mapping checks, keep combinations that separate independent failure conditions, and update affected existing tests.
2. Do not repeat `dtype` or option combinations after a validated conversion boundary.
   Test conversion at that boundary and keep representative end-to-end cases.
3. Write temporary JSON, NPZ, or HDF5 files only if the test reads them, inside temporary directories.
   Do not copy public adapters into `ctypes` mirrors.
4. Do not test offscreen pixel coordinates, fixed margin values, or internal mock call counts.
   Do not add `ModuleNotFoundError` tests for deleted symbols.
   Do not add defensive tests for states the program cannot enter.
   Test state changes, physical requirements, resource cleanup, and documented contracts.

## Synchronize and review

The owner does steps 1 to 4. The coordinator sets the merge order for steps 5 to 8.
If the user names no other coordinator, the owner is the coordinator.

1. Complete relevant checks and commit only changes in task scope.
   Run the [light pre-push check](#light-pre-push-check) on the clean, committed task tree before review and before the first push.
   Run every test file under `tests/python` that imports a changed module (including all direct-importer tests printed by `pre_push_check`).
   Also run tests for other importers, targeted tests, and `tests/python/architecture/test_three_module_imports.py`, even when unselected or recorded as `pending heavy`.
   Use the [heavy-job slot](#heavy-job-slot) if any test starts heavy work, and trace indirect, dynamic, and cross-language consumers manually.
2. Start the necessary [independent review](#independent-review) of the head commit without a user reminder.
   A PR that only corrects spelling, links, or formatting in documents needs no review.
   It must not change the meaning of a rule, command, or contract.
   `engineering/scripts/check_docs.py` must pass, and the PR must state this reason.
   Record who did the review. Do not describe an agent review as independent human approval.
3. Push the task branch, open or update the PR, and put the [delivery record](#handoff-record) in the PR description with zero local absolute paths.
   For [batch delivery](#batch-delivery), give the reviewed branch, evidence, and related-change record to the coordinator and open no PR.
4. Wait for required CI on the latest PR commit.
   Fix task-related failures under standing authority, repeat affected checks, and update the review result.
   An open failure outside the write scope needs a recorded next action.
   Before solver, closure, or pipeline behavior changes merge, run the applicable numerical verification and experimental validation.
   Include Shanghai 2D and 3D air cases and water Nu checks when applicable.
   Run the full reference compare on the final head only.
   Repeat it only if a review fix changes code that the reference tool runs.
   After review approval, a CI repair needs no new review round if all of these conditions are true:
   - It changes only existing test files under `tests/` and changes no production code, workflow, or CI script.
   - All repair commits after the approved head add and delete 10 lines or fewer in total.
     Sum `git diff --numstat` of each repair commit against its first parent, excluding merges of `origin/main`.
   - It does not remove a check, weaken an assertion, change a tolerance or contract value, or add `skip` or `xfail`.
   - The coordinator does a check of the diff against these conditions.
     The PR records that result, the counted lines, the approved head, the repaired head, and the failed check.
   - The [light pre-push check](#light-pre-push-check) and all required PR CI pass on the repaired head.
   For a batch PR, the approved head is the batch head compared in batch delivery step 3. Other repairs need a normal review round.
5. Wait for the merge turn from the coordinator.
   Merge one PR at a time, and start a merge only when zero `main` CI runs are in progress.
6. Merge the current `origin/main` into the task branch and resolve conflicts.
   Keep branch history. Do not force-push or overwrite another owner's changes.
   Compare the task diff with the reviewed diff plus repairs accepted under step 4.
   Skip the review round only if the merge is clean and the task patch is identical to that diff.
   Related behavior and contracts must also stay the same.
   Otherwise, get a narrow review of the affected paths, repeat affected checks, and wait for required PR CI.
7. Merge with a merge commit when review, tests, CI, and repository protection conditions pass.
   Do not bypass repository protection.
8. Wait for required CI on the resulting `main` commit.
   Add the merge commit and `main` CI result to the PR in a comment without overwriting the PR CI record.
   After `main` CI passes, the coordinator fast-forwards the clean primary checkout to the accepted commit before the next merge starts.

If required `main` CI fails, keep the failure record.
The coordinator runs a recoverable job again.
If a code fix is necessary, its PR gets the next merge slot.
Hold unrelated merges until the fix passes `main` CI.

Update the PR body and post-merge comment with `engineering/scripts/pr_evidence.py`:

- Replace the `.github/pull_request_template.md` Delivery evidence placeholder with `pr_evidence.py render` output before running `validate`.
- Re-render a `draft` block in `--mode final` (with `--pr <n>` and `--run-id <id>` or `--run-json <file>`) after PR CI passes, before final validation.
- When rendering `--mode final` from the primary checkout or another worktree without `.cache/pre-push/<head>.txt`, pass `--pre-push-record <path>`.
- For post-merge `main` CI evidence, render with `--mode main --head <merge-sha> --pr <n> --run-id <id>` and post it as a PR comment.
- Report PR CI, merged-main CI, desktop acceptance, and experimental validation as four separate channels.
- `desktop_acceptance` and `experimental_validation` use `not_run`, `not_applicable`, `passed`, or `failed`.
- PR CI and merged-main CI use `pr_evidence.py` rendered states (`pending CI`, `passed`, `fill after merge`, `see PR body`).
- Authors and reviewers must manually confirm a recorded evidence source for any `passed` desktop acceptance or experimental validation row.

### Light pre-push check

Run `python -m engineering.scripts.pre_push_check` from repository root on the clean committed head before review and push.
Put its summary line from `.cache/pre-push/<head>.txt` in the review request and PR description.
A skipped check, `not collected` node, or `pending heavy` result is not a pass ("light check passed" does not mean all required checks passed).
Add a consumer node or verified-light file to `pre_push_check.py` only after you examine its call chain.
The chain must start no native solve and no long-running subprocess.
Do not use `git push --no-verify` without coordinator approval, and record the reason in the PR.
A passing `engineering/hooks/pre-push` hook never replaces independent review.

### Batch delivery

The coordinator can deliver two or more reviewed branches in one PR with one CI run:

1. Start the batch branch from current `origin/main`.
2. Merge each reviewed branch with its own merge commit.
3. Compare the first-parent diff of each merge commit with its reviewed diff.
4. If a conflict fix changes reviewed lines, get a narrow review of those lines.
5. Run the integration checks that the combined changes affect.
6. Open one PR with a table listing each branch, base, reviewed head, reviewer model, rounds, checks, and verdict, plus each branch's related-change record.
7. Deliver the batch PR through steps 4 to 8 of the merge procedure.

### Independent review

In an Orca run, the coordinator starts the reviewer as a separate, read-only worker.
The reviewer did not implement the change and has no inherited author chat history.

Select the reviewer as follows:

- **Cross-model review**: Required for changes to physics, numerics, units, file formats, public or native interfaces, test-bridge ABI, platform behavior, or project rules.
- **Other work**: Use the independent reviewer with the shorter queue (can use the same model in a fresh context).
- **Dual cross-model review**: Required for architecture plans (including off-Git plans) and agent-rule changes, using two reviewers of different models.
- **Advisory hint**: `pre_push_check` prints `review_tier_hint` as a suggestion only. The coordinator selects the actual review tier from the semantic criteria above.
- **Default pairing**: Neon reviews Astra, Astra reviews Neon, and Astra or Neon reviews Opus.
  If the default model is unavailable, record the reason and use another different model covering the same scope.

1. Give the reviewer the requirement, accepted constraints, worktree, base and head commits, applicable rules, test evidence, related-change record, light pre-push summary, and relevant prior decisions.
   Keep the reviewed worktree unchanged until the reviewer returns.
2. The reviewer traces connected consumers from the requirement and diff first, then compares them with the author's related-change record.
   The reviewer confirms the pre-push run record matches the reviewed head commit and has no failed, skipped, or not-collected required node.
   Read relevant code and model documents beyond the author's file list.
3. Do a separate check of correctness (physical requirements, data, consumers, evidence coverage, incomplete retirement, extra abstractions).
   Keep necessary copies, physical validation, independent test references, and useful reference implementations.
4. Each blocking finding must state a stable ID, location, reachable consumer or maintenance case, consequence, minimum correction, and applicable or missing check.
   Style preferences, unsupported suspicions, and unrelated historical issues do not block delivery.
5. The owner fixes findings or gives evidence for kept code. The reviewer examines disputed evidence.
   Non-blocking advice needs a disposition and does not cause another review round.
   The reviewer does not edit files or write to Git.
6. Count the first substantive review and each substantive later review as one round, reusing the same reviewer when available.
   A change of reviewer or a PR split keeps the findings and the round count.
   When two reviewers review the same commit range, their reports count as one round, and each records its own conclusion.
   If blocking findings stay open after round 3, start round 4 without user approval.
   In round 4, review only the changes that fix those findings.
   If any findings stay open after round 4, report them to the user.
   Give the open findings, commit range, evidence, options, and smallest correction.
   Round 5 or a later round requires user approval for a named finding and commit range.
7. Update coverage for later commits, `main` synchronization, and conflict resolution.
   A clean synchronization uses no round only when the task patch matches the reviewed patch plus step-4 repairs.
   Related behavior and contracts must also stay the same.
   Otherwise, review the affected paths again. Keep valid test evidence, and do not repeat heavy numerical runs without a specific need.
   Missing review capability or necessary evidence leaves the review incomplete.
   Do not call the author's own check an independent review.

Record reviewed commit, reviewer model, rounds, open findings, evidence, and conclusion.
Report correctness as `no blocking finding`, `blocking finding`, or `incomplete check` (no blocking finding is not proof of zero defects).
Report delivery conclusion as `ready for subsequent checks`, `needs correction`, `needs a user decision`, or `review incomplete`.
A round limit does not cancel physical, data, platform, or CI requirements.
An implementation must not lower its own review requirements to pass.

## Handoff record

Each record has one owner:

| Record | Contents |
| --- | --- |
| [Task status](#task-status) file | Current writer, write scope, state, open gates, and next action |
| PR description | Shared delivery record |
| `.cache/<task>/HANDOFF.md` | Local evidence, local paths, and blockers |

Every PR description includes the change, related-change record, checks, tested commit, and light pre-push summary.
It also includes the review result, reviewer model, reviewed commit, rounds (or exemption reason), PR CI result, and open acceptance conditions.
After merge, add the merge commit and `main` CI result in a PR comment.

Add all eight fields below to the public PR description when any of these conditions apply:
the task spans more than one PR or session, stops on a blocker, changes owner or tool, or has incomplete retirement.

| Field | Necessary information |
| --- | --- |
| Task | Goal, write scope, and authorization scope |
| People or tools | Owner, reviewer, and coordinator |
| Code | Base commit, branch, current commit, reviewed commit, and PR |
| Related changes | Affected contracts and consumers, updates and covering checks, reasons for non-obvious or uncovered unchanged consumers, retirement scope, and reasons for kept items |
| Review | Reviewer model and context method, commit coverage, findings and dispositions, rounds, and conclusion |
| Runtime | Applicable lock, environment purpose, native build, and data revision |
| Evidence | Check, tested commit, result, and local evidence record name |
| State | Completed work, failures, open gates, and pending approvals |

Create `.cache/<task>/HANDOFF.md` only when the task has local evidence or a blocker, using the task name for `<task>`.
Keep local worktree, interpreter, native library, data-link targets, evidence paths, blocked transfers, and unfinished retirement there.
Keep original failure and not-started states.
Cite private evidence by record name in shared records.
At handoff, the next owner reads the shared record and status file and does a check of local paths before commands.
If another machine must continue a task before a PR exists, use a designated GitHub issue for the shared handoff.
Keep that issue free of local paths and private data.

## Archive and remove

Before removing a worktree, identify its owner, active writers and processes, uncommitted or unpushed content, runtime consumers, and ignored evidence.
Keep necessary commits and local material outside the removal set.
Record original paths, commits, locks, file membership, and link targets, and do not follow raw-data links while archiving.

Compare archived files with their originals, restore a representative report, input file, and output file, and read each restored file.
Record existing missing or malformed material without changing its historical verdict.
A same-disk archive is not an independent backup, and an app's Git snapshot does not keep ignored evidence.

Remove a worktree or environment only after these checks pass and active consumers are zero.
Close out branches last, after necessary commits have a recovery entry.

<a id="storage-retention"></a>

## Storage retention

Apply these rules before writing data to or cleaning TM1 caches, at task closeout, and during authorized cleanup.
The `.cache/` name does not make research evidence disposable.
Resolve relative paths in `.agents/rules/tm1-local-data.md` from the primary checkout, and protect every path and archive listed there (including recorded CoolProp archives and `data/raw_data` junctions).
Never commit or upload `data/` or `.cache/` content to the public repository (authorized backups use the designated private backup repository only).

Routine tool caches (`MPLCONFIGDIR`, `XDG_CACHE_HOME`, pytest caches, and status files) need no measurement before a write.
On a machine with a cache limit (from current host decisions and `.agents/rules/tm1-local-data.md`), measure combined allocation at each gate.
Measure before non-routine data writes, before and after cleanup, and at closeout of every task that wrote `.cache/` (even when no files are removed).
For each measurement, first list all covered cache locations (`.cache/` in the primary checkout, all linked worktrees, and other covered TM1 caches).
Deduplicate hard-linked files across those roots (count each volume and file ID once) and measure symlinks and junctions without following them.
If allocation exceeds the limit or reaches the stop-write threshold, stop writes.
Record the excess and next action in the handoff, and notify the coordinator.

1. Keep raw data, active paper and GCI evidence, selected designs, and key failure samples.
   Keep their inputs, methods, final fields, metrics, validity limits, study parameters, seeds, scalar observations, constraints, and original verdicts.
   Never turn stopped, rejected, or unstarted work into successful work during cleanup.
2. Give kept intermediate fields and checkpoints a specific analysis or continuation use.
   Record which fields or checkpoints are removed and which recovery operations are no longer available.
   Keep unfinished work until its owner decides its status.
3. Put temporary output in the task worktree when selectable.
   After checks pass, list this task's temporary scripts, test outputs, build products, and rebuildable caches.
   Remove them before handoff (bulk deletes still need an exact user-approved list).
   Keep files needed by another task, the application, or kept research.
   Keep research scripts needed to interpret or reproduce kept evidence.
   Never archive a whole `.cache/` directory or another task's archive recursively.
4. Keep one accepted environment for each active role (base, BO, minimal postprocessing).
   Record consumers and removal conditions for packaging or historical environments.
   Before retiring a predecessor environment, keep exact package versions, source revision, locks, and unique local files.
5. Share identical fixed snapshots with hard links when filesystem attributes allow it, keeping saved relative paths.
   Do not follow junctions (`rmdir` only for a junction, never recursive delete).
   Never hard-link mutable build outputs into saved evidence.
   Replace shared files atomically through the TM1 writer, never in place.
   Do a check of kept results and representative recovery paths before removing source material.
6. Record kept material, consumer, removal or review condition, added/removed/remaining allocation, and volume free-space change in the task handoff.
   Without user approval, delete only named rebuildable caches and this task's own temporary files.
   Deleting research material needs user approval, even for one file.
   Any bulk delete (also rebuildable caches, task-owned temporary files, branches, or worktrees) needs an exact user-approved list.
   Never select deletion targets by pattern, age, or directory.
   On Windows, move deleted local files to the Recycle Bin instead of permanent deletion.

## Tool instruction entry points

`CLAUDE.md` must contain `@AGENTS.md` only (`check_docs.py` checks this during pre-push, CI, and test runs).
Do not put project rules in the user-home `.claude/CLAUDE.md` file or in ancestor `CLAUDE.md` files, because Claude Code loads them and skips `AGENTS.md`.
Do a check of the loaded project instructions in the actual client at onboarding, and keep all rules in `AGENTS.md`.
