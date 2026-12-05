# SJTU-TPMSHX agent instructions

Develop TM1 as a stable engineering design tool with complete changes, clear decisions, and tested results.
Codex, Claude, and Antigravity use these rules.
The [collaboration guide](docs/collaboration.md) has the procedures.

## 1. Task scope and authority

- Follow the user's task limits.
  A request for analysis or a proposal gives authority for that work only.
- For a broad goal, investigate first.
  Propose a direction and acceptance conditions before implementation.
- Before a large refactor or an approach change, write a plan.
  Wait for user approval.
- Implementation tasks include standing authority for branches, commits, pushes, PRs, CI fixes, and merges under [section 5](#5-review-and-delivery).
- Ask the user before you delete or overwrite a file outside the task's changes.
  Any bulk delete, also of rebuildable files, branches, or worktrees, needs an exact list that the user approved.
  Do not select by pattern, age, or directory.
- Record each out-of-scope defect with evidence.
  After delivery, fix each defect in a separate PR.
- A change of owner, tool, or instructions keeps existing scope, authority, evidence, and open gates.

## 2. Engineering and data requirements

- The user is the only developer and user of TM1.
  Do not add old-version or old-file compatibility unless the user asks for it.
- Do not add fallbacks, defensive wrappers, or speculative abstractions unless the user asks for them.
  Add a dependency only when the task needs it.
  Keep validation that protects physical correctness, data integrity, or a demonstrated failure mode.
- If physical scope is unclear, read the model documents.
  For an open physical, data, or acceptance decision, give evidence, options, and a recommendation.
  Pause only the dependent work.
- Keep production code, regression tests, and current documents in Git.
  Keep raw data in `data/raw_data/` and exploratory scripts and reports in ignored `.cache/`.
- Do not commit or upload `data/` or `.cache/` content to the public repository.
  Before a cache write or cleanup, follow the [storage rules](docs/collaboration.md#storage-retention).
  If the primary checkout has `.agents/rules/tm1-local-data.md`, protect the files that it lists.

## 3. Work setup and environment

- Use one owner, worktree, branch, and write scope for each change task.
  Read and keep your status file in `.cache/active-tasks/` of the primary checkout.
  Run one heavy job at a time on each machine.
- Use the absolute interpreter on line 1 of `.venv-path` with `python -m` from the repository root.
- Before environment-dependent work, run `python -m tm1.development.runs.tools.check_locked_environment` with the applicable lock.
  Then run `python -m pip check`.
  If a check fails, stop dependent work and follow [environment recovery](docs/collaboration.md#environment-recovery).

## 4. Code and checks

- Organize modules by responsibility.
  Do not duplicate correlations or physical constants between layers.
  Keep independent test references.
- In C++ and nanobind (`native/bindings/`), hold the GIL to access or call Python.
  Release the GIL during long native calculations.
  Keep each callback and its input storage alive during the native call.
  Before native release, copy or detach each output that stays in use after release.
- Automated checks enforce import layers, cycles, Qt and smoke-tool allowlists, stage DTO construction, and `extensions.py` loading.
  They also enforce GUI temperature-unit and `main_thread_gc` guards, document links, and the hash-test ban.
  Run `python -m engineering.scripts.pre_push_check` before review and push.
- Trace consumers along the actual call chain before implementation.
  Update them in the same change.
  Remove replaced code and its exclusive files in the same PR.
- Resolve conflicts between code and text against approved requirements, public contracts, and validation evidence.
  Do not change documentation to accept an implementation defect.
- Run the existing tests for changed files.
  Add only minimal tests for meaningful behavior changes or demonstrated failures.
  Prefer mapping checks, and avoid redundant or defensive tests.
- Run broader numerical validation only when solver, closure, or pipeline behavior changes.

## 5. Review and delivery

- Before delivery, get an [independent review](docs/collaboration.md#independent-review) of the latest commit without a user reminder.
  Each reviewer uses a fresh context without the author's chat.
- Some changes need a reviewer of a different model.
  These are changes to physics, numerics, units, file formats, public or native interfaces, platform behavior, or project rules.
  Use two reviewers of different models for architecture plans and agent-rule changes.
- Follow the round limits, exemptions, and sequential merge steps in the [delivery workflow](docs/collaboration.md#synchronize-and-review).
  Merge one PR at a time.
  Do not force-push.
- Wait for required CI on the latest PR commit and on the merged `main` commit.
  Report PR CI, merged-main CI, desktop acceptance, and experimental validation as separate results.
  Keep the final report short.

## 6. Language

- Write to the user in Chinese.
  Write GUI text in Chinese.
- Use ASD-STE100 Issue 9 for English technical text, comments, and docstrings.
  Follow the [writing rules and terms](docs/README.en.md#双语文档与术语).
  Keep Chinese companions consistent.
- Current text describes supported behavior.
  Mark historical text with its version or date.
