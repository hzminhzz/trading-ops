"""Executable static-contract regressions; invalid programs live only in temporary files."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

INDEXED = re.compile(r"INFO Indexed ([1-9][0-9]*) file\(s\)")


def check_program(
    tmp_path: Path, program: str, *, include: str = "case.py"
) -> subprocess.CompletedProcess[str]:
    source = tmp_path / "case.py"
    source.write_text(program)
    config = tmp_path / "ty.toml"
    config.write_text(
        f'[src]\ninclude = ["{include}"]\n[analysis]\nrespect-type-ignore-comments = false\n'
    )
    return subprocess.run(
        [
            str(Path(sys.executable).with_name("ty")),
            "check",
            "--project",
            str(tmp_path),
            "--config-file",
            str(config),
            "--python",
            sys.executable,
            "--output-format",
            "concise",
            "-v",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


@pytest.mark.parametrize(
    ("program", "diagnostic"),
    [
        ("def f(value: int) -> int:\n    return value\nf('wrong')\n", "invalid-argument-type"),
        ("def f() -> int:\n    return 'wrong'\n", "invalid-explicit-return"),
        ("def f(value: int | None) -> int:\n    return value + 1\n", "unsupported-operator"),
        ("value: int = 'wrong'\n", "invalid-assignment"),
        ("class A:\n    pass\nA().missing()\n", "missing-attribute"),
        (
            (
                "from typing import Protocol\n"
                "class Broker(Protocol):\n    def cancel(self, order_id: str) -> bool: ...\n"
                "class WrongBroker:\n    def cancel(self, order_id: int) -> str: return 'yes'\n"
                "def use(broker: Broker) -> None: pass\nuse(WrongBroker())\n"
            ),
            "invalid-argument-type",
        ),
        (
            (
                "from dataclasses import dataclass\n"
                "@dataclass\nclass Order:\n    quantity: int\nOrder('wrong')\n"
            ),
            "invalid-argument-type",
        ),
        (
            "from copytrade_kernel.money import FixedKSizing\nFixedKSizing(k='1')\n",
            "invalid-argument-type",
        ),
    ],
)
def test_ty_rejects_unsafe_contracts(tmp_path: Path, program: str, diagnostic: str) -> None:
    result = check_program(tmp_path, program)
    output = result.stdout + result.stderr
    assert result.returncode == 1, output
    assert f"error[{diagnostic}]" in output, output
    assert INDEXED.search(output), output


def test_ty_accepts_valid_shared_kernel_interface(tmp_path: Path) -> None:
    result = check_program(
        tmp_path,
        "from decimal import Decimal\n"
        "from copytrade_kernel.money import FixedKSizing\n"
        "sizing = FixedKSizing(k=Decimal('1'), diagnostic_source_nav=None)\n",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert INDEXED.search(result.stdout + result.stderr)


def test_empty_filtered_scope_is_not_execution_evidence(tmp_path: Path) -> None:
    result = check_program(tmp_path, "value: int = 1\n", include="elsewhere.py")
    # ty 1.0.0 returns zero for an empty scope. The native verifier also requires
    # this positive indexed-file marker before emitting RESEARCH_TYPES_DONE.
    assert result.returncode == 0, result.stdout + result.stderr
    assert not INDEXED.search(result.stdout + result.stderr)


@pytest.mark.parametrize(
    "invalid",
    [{"status": "APPROVED"}, {"s_decay": None}, {"episodes_observed": {}}],
)
def test_cusum_restore_rejects_invalid_persisted_fields(invalid) -> None:
    from pod_constructor import RosterCUSUMState

    with pytest.raises((TypeError, ValueError)):
        RosterCUSUMState.from_dict({"alias": "fixture", **invalid})
