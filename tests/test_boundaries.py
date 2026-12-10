"""The engine must never import the UI or Qt (PLAN.md §5.3)."""
import ast
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[1] / "engine"
FORBIDDEN = ("ui", "PySide6", "PySide2", "PyQt5", "PyQt6", "shiboken6", "qtpy")


def test_engine_has_no_ui_imports():
    bad = []
    for path in ENGINE.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                names = [node.module]
            for n in names:
                if n.split(".")[0] in FORBIDDEN:
                    bad.append(f"{path.relative_to(ENGINE.parent)}: {n}")
    assert not bad, "engine imports UI/Qt: " + ", ".join(bad)
