"""AST import boundary tests for all Frontrow packages."""

from __future__ import annotations

import ast
from pathlib import Path
import sys

SRC_ROOT = Path(__file__).resolve().parents[1] / "src"

GLOBAL_FORBIDDEN_IMPORTS = frozenset({"ultralytics", "fcntl"})

PACKAGE_FORBIDDEN_IMPORTS: dict[str, frozenset[str]] = {
    "camera_handler": frozenset(
        {
            "stock_system",
            "user_interface",
            "orchestrator",
            "onnxruntime",
            "safetensors",
            "torch",
            "torchvision",
            "transformers",
            "sahi",
            "fastapi",
            "uvicorn",
        }
    ),
    "stock_system": frozenset(
        {
            "camera_handler",
            "user_interface",
            "orchestrator",
            "torch",
            "torchvision",
            "transformers",
            "sahi",
            "httpx",
            "fastapi",
            "uvicorn",
        }
    ),
    "stock_system.slot_proposer": frozenset(
        {
            "camera_handler",
            "user_interface",
            "orchestrator",
            "httpx",
            "fastapi",
            "uvicorn",
        }
    ),
    "user_interface": frozenset(
        {
            "camera_handler",
            "stock_system",
            "orchestrator",
            "onnxruntime",
            "cv2",
            "safetensors",
            "torch",
            "torchvision",
            "transformers",
            "sahi",
        }
    ),
    "orchestrator": frozenset(
        {
            "user_interface",
            "torch",
            "torchvision",
            "transformers",
            "sahi",
            "fastapi",
            "uvicorn",
        }
    ),
}


def _collect_top_level_imports(py_file: Path) -> set[str]:
    """Parse a Python file and return all top-level imported module names."""
    source_text = py_file.read_text(encoding="utf-8")
    tree = ast.parse(source_text, filename=str(py_file))
    imported_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_names.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                imported_names.add(node.module.split(".", 1)[0])
    return imported_names


def _iter_python_files(root_dir: Path) -> list[Path]:
    """Return all Python source files under root_dir in sorted order."""
    return sorted(root_dir.rglob("*.py"))


def test_no_global_forbidden_imports() -> None:
    """Check that no source file imports banned packages or OS-only syscalls."""
    violations: list[str] = []
    for py_file in _iter_python_files(SRC_ROOT):
        found = _collect_top_level_imports(py_file) & GLOBAL_FORBIDDEN_IMPORTS
        if found:
            rel_path = py_file.relative_to(SRC_ROOT).as_posix()
            violations.append(f"{rel_path}: {sorted(found)}")
    assert not violations, f"Forbidden global imports found: {violations}"


def test_shared_uses_stdlib_only() -> None:
    """Check that src/shared imports only shared and the Python standard library."""
    allowed_roots = set(sys.stdlib_module_names) | {"shared"}
    shared_dir = SRC_ROOT / "shared"
    violations: list[str] = []
    for py_file in _iter_python_files(shared_dir):
        disallowed = _collect_top_level_imports(py_file) - allowed_roots
        if disallowed:
            rel_path = py_file.relative_to(SRC_ROOT).as_posix()
            violations.append(f"{rel_path}: {sorted(disallowed)}")
    assert not violations, f"Non-stdlib imports in src/shared: {violations}"


def test_package_import_boundaries() -> None:
    """Check that each subsystem follows its frozen import boundary."""
    violations: list[str] = []
    for py_file in _iter_python_files(SRC_ROOT):
        rel_parts = py_file.relative_to(SRC_ROOT).parts
        if rel_parts[0] == "shared":
            continue
        if rel_parts == ("orchestrator.py",):
            rule_key = "orchestrator"
        elif rel_parts == ("stock_system", "slot_proposer.py"):
            rule_key = "stock_system.slot_proposer"
        else:
            rule_key = rel_parts[0]

        forbidden = PACKAGE_FORBIDDEN_IMPORTS.get(rule_key, frozenset())
        found = _collect_top_level_imports(py_file) & forbidden
        if found:
            rel_path = py_file.relative_to(SRC_ROOT).as_posix()
            violations.append(f"{rel_path} ({rule_key}): {sorted(found)}")

    assert not violations, f"Package boundary violations found: {violations}"
