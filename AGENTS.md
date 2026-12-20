# SJTU-TPMSHX-TM1 agent instructions

Keep TM1 concise, physically accurate, and directly testable.

## Core rules

- Follow the user's task scope. Propose a brief plan before large refactors or bulk deletions.
- Do not add speculative abstractions, defensive fallbacks, or old-version compatibility layers unless requested.
- Do not duplicate physical constants or correlations across C++ and Python layers.
- Keep raw experimental data in `data/raw_data/` and local runs in ignored `.cache/`. Never commit `data/` or `.cache/`.
- Protect local data files listed in `.agents/rules/tm1-local-data.md` of the primary checkout when present.

## Environment and checks

- Run Python with the interpreter on line 1 of `.venv-path` from the repository root (`python -m ...`).
- In a linked worktree without local native builds, pass the primary checkout's published libraries (`TPMSHX_*_EXTENSION` or `--native-library` / `--native-table-directory`).
- In C++ nanobind bindings (`native/bindings/`), hold the GIL for Python access, release the GIL for long native runs, and detach/copy outputs before release.
- Run `python -m ruff check .` and the relevant `pytest` tests before pushing or finishing a change.

## Language

- Communicate with the user in Chinese; keep GUI text in Chinese.
- Write English documentation, comments, and docstrings in concise, active-voice technical English (ASD-STE100).
