#!/usr/bin/env python3
"""Smoke test: every shipped Python script parses.

This is deliberately the weakest useful check. It compiles each tracked script
to bytecode without importing or running it, so it needs no third-party
packages and no data tree. It catches syntax errors and nothing else — it does
NOT verify that any analysis is correct, or that a rebuilt panel reproduces the
numbers quoted in README.md. See "Reproducibility and verification status"
there for what is and is not verified.

Run directly:
    python tests/test_scripts_compile.py

Or under pytest:
    pytest tests/
"""

from __future__ import annotations

import py_compile
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_ROOT = REPO_ROOT / "Technical"


def iter_scripts() -> list[Path]:
    """Every Python file shipped under Technical/, sorted for stable output."""
    return sorted(SCRIPT_ROOT.rglob("*.py"))


def compile_all() -> tuple[int, list[tuple[Path, str]]]:
    """Compile every script. Returns (attempted, [(path, error), ...])."""
    scripts = iter_scripts()
    failures: list[tuple[Path, str]] = []
    # Write bytecode to a scratch file so we never touch the working tree.
    with tempfile.TemporaryDirectory() as tmp:
        cfile = str(Path(tmp) / "smoke.pyc")
        for script in scripts:
            try:
                py_compile.compile(str(script), cfile=cfile, doraise=True)
            except py_compile.PyCompileError as exc:
                failures.append((script, str(exc)))
    return len(scripts), failures


def test_all_scripts_compile() -> None:
    """Every shipped script must parse."""
    attempted, failures = compile_all()
    assert attempted > 0, f"no Python scripts found under {SCRIPT_ROOT}"
    assert not failures, "scripts failed to compile:\n" + "\n".join(
        f"  {path.relative_to(REPO_ROOT)}: {err}" for path, err in failures
    )


if __name__ == "__main__":
    total, failed = compile_all()
    for path, err in failed:
        print(f"FAIL {path.relative_to(REPO_ROOT)}: {err}")
    print(f"{total - len(failed)}/{total} scripts compiled")
    raise SystemExit(1 if failed else 0)
