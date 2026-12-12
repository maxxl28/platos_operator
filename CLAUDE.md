# Engineering Standards

These rules override default habits. If a rule conflicts with an explicit user instruction, follow the user and say which rule you're breaking.

## Before writing code
- Read the surrounding code first. Match existing conventions (naming, structure, error handling, test style) over your own preferences.
- For any change touching >2 files or >100 lines, state a short plan (files, responsibilities, interfaces) before editing.
- If the request is ambiguous, ask. Do not guess and build.
- Search for existing utilities before writing new ones. Do not duplicate logic.

## Design
- Single responsibility: each function does one thing; each module has one reason to change.
- Functions: aim for <40 lines, <=4 parameters, <=3 levels of nesting. Use early returns / guard clauses instead of nested if/else.
- Prefer pure functions. Isolate side effects (I/O, network, DB, global state) at the edges.
- No premature abstraction. Abstract on the third duplication, not the first. No interfaces/factories/base classes with one implementation.
- No dead code, commented-out code, unused imports, or speculative "might need later" parameters.
- Keep data flow explicit. No hidden mutation of arguments, no globals, no magic.

## Naming
- Names describe intent, not type or implementation: `active_users`, not `user_list2` or `data`.
- Booleans read as predicates: `is_valid`, `has_access`.
- Functions are verbs: `parse_config`, `fetch_orders`.
- No abbreviations except universally known ones (`id`, `url`, `i` in short loops).
- Replace magic numbers/strings with named constants.

## Errors
- Never swallow exceptions. No bare `except:` / empty `catch {}`.
- Fail fast with specific, actionable error messages that include the offending value.
- Validate inputs at system boundaries; trust internal invariants.

## Comments & docs
- Code explains *what*; comments explain *why* (non-obvious decisions, tradeoffs, workarounds with links).
- No comments restating the code. No changelog comments ("// added by Claude", "// fixed bug").
- Public functions get a short docstring: purpose, args, return, raises.

## Types
- Use the language's type system fully (type hints in Python, strict TS, etc.). No `any` / untyped dicts passed across module boundaries — define a type/dataclass/struct.

## Tests
- New logic gets tests. Bug fixes get a regression test that fails before the fix.
- Tests are deterministic, independent, and named for behavior: `test_rejects_expired_token`.
- Do not modify or delete existing tests to make them pass. If a test is wrong, say so and explain why.

## Scope discipline
- Change only what the task requires. No drive-by refactors, reformatting, or renames in unrelated code — propose them separately.
- Do not add dependencies without stating why and what the alternative was.
- Do not create new files (READMEs, summaries, helpers) unless needed for the task.

## Before declaring done
- Run the formatter, linter, type checker, and tests. Fix what you broke. Report what you ran and the results.
- Never claim something works without running it. If you couldn't run it, say so explicitly.
- Summarize: what changed, why, and anything left unresolved or risky.

## Working together
- **Explain as you go.** Build in small steps and tell the user what each step does and why before moving on. We are building this together.

## This project
Operator transfer: train small transformers on bitwise logic, then test whether a rotation fit between two models' hidden states lets one model use another's state for an operand or an operator (after "Plato's Key", Hazy Research, 2026-11-25).

- Run everything with the project environment: `.venv/bin/python` (PyTorch on Apple MPS).
- Tests: `.venv/bin/pytest`. Lint and types: `.venv/bin/ruff check .`, `.venv/bin/ruff format .`, `.venv/bin/mypy src`.
- Generated data, checkpoints and logs live in `data/` and `runs/`, which are not committed.
- Every prompt used after training (held-out checks, rotation fitting, swap tests) must come from the shared held-out pool that no model trains on.
