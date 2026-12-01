# Native Python verification

The development toolchain is `uv`, Ruff, **ty 1.0.0**, and pytest. The lockfile owns every tool; no global type checker is used.

## Canonical command

```bash
uv sync --frozen --group dev
PROP_PRODUCTION_ROOT=/absolute/path/to/verified/prop-production \
  bash scripts/verify_research.sh
```

The existing cross-engine fixtures resolve the Prop checkout. Set `PROP_PRODUCTION_ROOT` when using isolated worktrees; the verifier prints the resolved path and commit. This source companion supplies Guardian and test fixtures. Installed `copytrade-kernel` and `copytrade-pm` remain at the production compatibility revisions already recorded in `pyproject.toml` and `uv.lock`.

Format edited Python with `uv run --frozen --group dev ruff format <paths>` before verification. The verifier runs the existing Ruff lint gate, pinned ty, and the complete native pytest suite in that order. Repository-wide formatting is not an acceptance gate: retained studies have pre-existing formatting differences, and this migration does not reformat unrelated files. A type PASS requires an actual successful invocation and one positive `INFO Indexed` count equal to the Git-owned Python inventory. An empty filtered scope cannot emit `RESEARCH_TYPES_DONE`. The verifier clears `TY_CONFIG_FILE` so a caller cannot silently substitute a different scope.

For focused behavior work, run the same static check before the relevant pytest module; run the full verifier before integration. All commands use `uv run --frozen --group dev`.

## Coverage and boundaries

`[tool.ty.src]` includes every Python file in `src/`, `scripts/`, `studies/`, and `tests/`, including retained historical readers, research adapters, operational helpers, and the shared-kernel integration fixtures. There are no excluded owned Python files and no diagnostic baseline. Test helpers are checked alongside production code. Ordinary `type: ignore` comments do not suppress ty, and blanket ty ignores are errors.

The configured minimum Python version is 3.14, matching this project's runtime contract. The Prop companion source paths are passed explicitly by the native verifier. The checker does not replace runtime validation or prove completeness of unannotated interfaces; its native defaults are recorded in `pyproject.toml`.

`tests/test_ty_contracts.py` invokes the real locked checker against temporary programs. Regressions cover incorrect arguments and returns, unsafe optional values, invalid assignments, missing attributes, incompatible protocols, dataclass construction, valid and invalid shared-kernel construction, and an empty filtered scope. Persisted CUSUM fields also have negative runtime tests.

## Safety and interpretation

The migration narrows structured data and optional values at their owners. Invalid persisted state or missing source proof fails closed. It preserves financial formulas, event ordering, PIT clocks, fixed-k sizing, data permissions, production dependency revisions, and the existing synthetic cross-engine acceptance suite.

Passing this workflow establishes **ENGINEERING_VERIFIED** for the checked candidate. It does not establish scientific qualification, executable follower returns, live execution authority, or deployment. Do not run scored studies or access protected datasets to validate development tooling.
