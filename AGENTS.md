# SJTU-TPMSHX agent instructions

Develop TM1 as a stable engineering design tool with complete changes, clear decisions, and tested results.
Codex, Claude, and Antigravity use these rules. Procedures live in [docs/collaboration.md](docs/collaboration.md).

## 1. Task scope and authority

- Follow the user's task limits. Analysis or proposal requests authorize that work only.
- For a broad goal, investigate first, then propose a direction and acceptance conditions before implementation. Before a large refactor or approach change, write a plan and wait for approval.
- Implementation tasks include standing authority for branches, commits, pushes, PRs, CI fixes, and sequential merges under [section 5](#5-review-and-delivery).
- Ask before you delete or overwrite files outside the task's changes. Any bulk delete needs an exact list that the user approved.
- Record out-of-scope defects with evidence and fix each in a separate PR after delivery. A change of owner, tool, or instructions keeps existing scope, authority, evidence, and open gates.

## 2. Engineering and data requirements

- The user is the only developer and user of TM1. Do not add old-version or old-file compatibility, fallbacks, defensive wrappers, or speculative abstractions unless asked. Keep validation that protects physical correctness, data integrity, or a demonstrated failure mode.
- If physical scope is unclear, read the model documents. For an open physical, data, or acceptance decision, give evidence, options, and a recommendation; pause only dependent work.
- Keep production code, regression tests, and current docs in Git; raw data in `data/raw_data/`; exploratory scratch in ignored `.cache/`. Never commit or upload `data/` or `.cache/` to the public repo. Protect the paths listed in `.agents/rules/tm1-local-data.md` of the primary checkout.

## 3. Work setup and environment

- Use one owner, worktree, branch, and write scope per change task. Read and maintain `.cache/active-tasks/` in the primary checkout, and run one heavy job at a time per machine.
- Use the absolute interpreter on line 1 of `.venv-path` with `python -m` from the repository root. Run `python -m tm1.development.runs.tools.check_locked_environment` (with the applicable lock) and `python -m pip check` before environment-dependent work; stop on failure and follow [environment recovery](docs/collaboration.md#environment-recovery).

## 4. Code and checks

- Organize modules by responsibility; do not duplicate correlations or physical constants between layers. Keep independent test references.
- In C++/nanobind (`native/bindings/`), hold the GIL to access or call Python, release it during long native calculations, keep callbacks and input storage alive during native calls, and copy or detach outputs that outlive native release.
- Automated checks (`audit_import_graph.py`, `check_docs.py`, `check_types.py`, `ruff`, and `engineering.scripts.pre_push_check`) enforce import layers, cycles, Qt and smoke-tool allowlists, stage DTO construction boundaries, `extensions.py` loading, H1/H3 code guards, link/line checks, and the hash-test ban. Run `engineering.scripts.pre_push_check` before review and push.
- Trace consumers along the actual call chain and update them in the same change. Retire replaced code and its exclusive files in the same PR.
- Resolve conflicts between code and text against approved requirements, public contracts, and validation evidence; never edit docs to accept a bug.
- Run existing tests for changed files and add only minimal tests needed for meaningful behavior changes or demonstrated failures (prefer mapping checks; avoid redundant or defensive tests). Run broader numerical validation only when solver, closure, or pipeline behavior changes.

## 5. Review and delivery

- Get an [independent fresh-context review](docs/collaboration.md#independent-review) of the latest commit before delivery without a user reminder. Use a different model for changes to physics, numerics, units, file formats, public or native interfaces, platform behavior, or project rules; use two different models for architecture plans and agent-rule changes.
- Follow the round limits, exemptions, and sequential merge workflow in [docs/collaboration.md](docs/collaboration.md#synchronize-and-review). Merge one PR at a time without force-push.
- Wait for required CI on the PR head and on the merged `main` commit. Report PR CI, merged-main CI, desktop acceptance, and experimental validation separately, and keep final reports short.

## 6. Language

- Write to the user and GUI text in Chinese.
- Use ASD-STE100 Issue 9 for English technical text, comments, and docstrings; keep Chinese companions consistent. Current text describes supported behavior; mark historical text with its version or date.
