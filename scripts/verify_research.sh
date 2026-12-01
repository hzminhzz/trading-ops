#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Resolve the same real Prop checkout as the existing cross-engine fixtures.
# Callers can select an isolated, verified companion with PROP_PRODUCTION_ROOT.
PROP_PRODUCTION_ROOT="$(uv run --frozen --group dev python -c '
import sys
sys.path.insert(0, "tests")
from research_fixtures import resolve_prop_production_root
root = resolve_prop_production_root()
if root is None:
    raise SystemExit("PROP_PRODUCTION_ROOT_REQUIRED")
print(root.resolve())
')"
export PROP_PRODUCTION_ROOT
prop_sha="$(git -C "$PROP_PRODUCTION_ROOT" rev-parse HEAD)"
printf 'RESEARCH_COMPANION prop=%s root=%s\n' "$prop_sha" "$PROP_PRODUCTION_ROOT"

# All owned Python, including retained historical readers and test helpers.
uv run --frozen --group dev ruff check src scripts studies tests
unset TY_CONFIG_FILE
[[ "$(uv run --frozen --group dev ty --version)" == "ty 1.0.0" ]] || {
    echo 'RESEARCH_TYPES_VERSION_MISMATCH' >&2
    exit 1
}
expected="$(git ls-files --cached --others --exclude-standard -- '*.py' '*.pyi' | sort -u | wc -l)"
types_log="$(mktemp)"
trap 'rm -f "$types_log"' EXIT
uv run --frozen --group dev ty check --project "$ROOT" \
    --extra-search-path "$PROP_PRODUCTION_ROOT/src" \
    --extra-search-path "$PROP_PRODUCTION_ROOT/tests" \
    --output-format concise -v 2>&1 | tee "$types_log"
actual="$(awk '/^INFO Indexed [0-9]+ file\(s\) in / {print $3}' "$types_log")"
[[ "$actual" =~ ^[1-9][0-9]*$ && "$actual" -eq "$expected" ]] || {
    printf 'RESEARCH_TYPES_SCOPE_MISMATCH expected=%s indexed=%s\n' "$expected" "$actual" >&2
    exit 1
}
printf 'RESEARCH_TYPES_DONE checker=ty version=1.0.0 files=%s prop=%s\n' "$actual" "$prop_sha"

uv run --frozen --group dev pytest -q
