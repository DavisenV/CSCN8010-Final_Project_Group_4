"""Streamlit app (WP3): app.py is valid and, optionally, builds without errors.

Quick checks always run. The full build (starts the app and loads every model)
is opt-in, because it can take minutes:

    RUN_GUI_TESTS=1 uv run pytest tests/test_gui.py -v

It runs in a separate process with a hard time limit, so it can never hang pytest.
"""
import ast
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_HERE = Path(__file__).resolve().parent
ROOT = _HERE.parent
APP_FILE = ROOT / "src" / "gui" / "app.py"
BUILD_TIMEOUT_S = int(os.environ.get("GUI_TEST_TIMEOUT", "300"))

pytestmark = pytest.mark.skipif(
    not APP_FILE.exists(), reason="src/gui/app.py not found (WP3 not merged yet)"
)


def test_app_file_is_valid_python():
    compile(APP_FILE.read_text(), str(APP_FILE), "exec")


def test_app_imports_are_installed():
    """Every module app.py imports can be found, without running the app."""
    tree = ast.parse(APP_FILE.read_text())
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module)
    sys.path.insert(0, str(ROOT))
    try:
        missing = [n for n in sorted(names) if importlib.util.find_spec(n.split(".")[0]) is None]
    finally:
        sys.path.remove(str(ROOT))
    assert not missing, f"app.py imports modules that aren't installed: {missing}"


_BUILD_SCRIPT = """
import json, sys
from streamlit.testing.v1 import AppTest
at = AppTest.from_file(sys.argv[1], default_timeout=float(sys.argv[2]))
at.run()
print("RESULT " + json.dumps({
    "exceptions": [str(e.value) for e in at.exception],
    "prompt_boxes": len(at.text_area) + len(at.text_input),
    "buttons": [b.label for b in at.button],
}))
"""


@pytest.fixture(scope="module")
def built_app():
    if os.environ.get("RUN_GUI_TESTS") != "1":
        pytest.skip("full app build is opt-in: set RUN_GUI_TESTS=1")
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _BUILD_SCRIPT, str(APP_FILE), str(BUILD_TIMEOUT_S)],
            cwd=ROOT, capture_output=True, text=True, timeout=BUILD_TIMEOUT_S + 30,
        )
    except subprocess.TimeoutExpired:
        pytest.fail(f"app did not finish building within {BUILD_TIMEOUT_S}s")
    lines = [l for l in proc.stdout.splitlines() if l.startswith("RESULT ")]
    if not lines:
        pytest.fail(f"app build crashed:\n{proc.stderr[-3000:]}")
    return json.loads(lines[-1][len("RESULT "):])


def test_app_builds_without_exceptions(built_app):
    assert not built_app["exceptions"], built_app["exceptions"]


def test_app_has_prompt_box_and_buttons(built_app):
    assert built_app["prompt_boxes"] >= 1, "no prompt box"
    # CHECK: Submit, Improve and Eraser buttons from the protocol mock-up.
    assert len(built_app["buttons"]) >= 2, built_app["buttons"]
