# SJTU-TPMSHX agent instructions

Develop TM1 with complete, tested changes.
Codex, Claude, and Antigravity use these rules and [collaboration.md](docs/collaboration.md).

## 1. Task scope and authority

- Follow task limits. Analysis or proposals authorize only that work.
- Investigate broad goals first. Propose direction and acceptance.
- Plan and get user approval before large refactors or approach changes.
- Implementation tasks cover branches, commits, pushes, PRs, CI fixes, and merges ([section 5](#5-review-and-delivery)).
- Ask before changing or deleting out-of-scope files. Bulk deletes need a user-approved exact list, never pattern, age, or directory rules.
- Log out-of-scope defects for separate PRs. Handoffs keep scope, authority, evidence, and gates.

## 2. Engineering and data

- Single user: no old-version compatibility, fallbacks, wrappers, or speculative abstractions unless asked. Add packages only if needed.
- Keep validation for physics, data integrity, or real failures.
- Read model documents if scope is unclear. Give evidence, options, and advice for open physical, data, or acceptance decisions. Pause dependent work only.
- Keep code, tests, and current documents in Git, raw data in `data/raw_data/`, and scratch files in `.cache/`.
- Never commit or upload `data/` or `.cache/`. Follow [storage](docs/collaboration.md#storage-retention) and protect `.agents/rules/tm1-local-data.md`.

## 3. Work setup and environment

- One owner, worktree, branch, and write scope per task. One heavy job per host.
- Run `python -m` from repo root with line 1 of `.venv-path`.
- Run `check_locked_environment` and `pip check` first. On failure, stop and follow [recovery](docs/collaboration.md#environment-recovery).

## 4. Code and checks

- Split by responsibility. Never duplicate correlations or constants. Keep independent test references.
- In `native/bindings/`, hold GIL for Python calls and release it for native work. Keep callbacks and inputs alive. Copy or detach outputs before release.
- Run `engineering.scripts.pre_push_check` before review and push.
- Update call-chain consumers and remove replaced code and files in one PR.
- Resolve conflicts by approved contracts and evidence. Never edit documents to accept defects.
- Run changed-file tests. Add minimal tests for behavior or failures. Run numerical and experimental checks on solver, closure, or pipeline changes.

## 5. Review and delivery

- Get fresh-context [independent review](docs/collaboration.md#independent-review) of the latest commit without reminder.
- Physics, numerics, units, file formats, public/native interfaces, platform behavior, and project rules need another model. Plans and agent-rule changes need two. `review_tier_hint` is advisory.
- Follow [delivery](docs/collaboration.md#synchronize-and-review). Merge one PR at a time. Never force-push or bypass protection.
- Wait for PR and main CI. Use `pr_evidence.py`. Report PR CI, main CI, desktop acceptance, and experimental validation separately. Keep reports short.

## 6. Language

- Write to the user and GUI text in Chinese.
- Use ASD-STE100 Issue 9 for English text, comments, and docstrings ([rules](docs/README.en.md#双语文档与术语)). Align Chinese companions.
- Current text states supported behavior. Mark historical text with version or date.
