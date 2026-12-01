"""Repository checks: notebooks in sync with sources, no em dashes, no secrets, no outputs in student notebooks."""
import importlib
import pkgutil
import re
import sys
from pathlib import Path

import nbformat
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import build_notebooks  # noqa: E402

NB_NAMES = sorted(m.name for m in pkgutil.iter_modules([str(ROOT / "tools" / "nb")]))
TEXT_SUFFIX = {".py", ".md", ".yml", ".yaml", ".toml", ".txt", ".cff", ".sh", ".ipynb", ".cfg"}
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "src/semcomlab.egg-info"}


def sources(nb):
    return [(c.cell_type, c.source) for c in nb.cells]


@pytest.mark.parametrize("name", NB_NAMES)
@pytest.mark.parametrize("instructor", [False, True])
def test_committed_notebooks_match_sources(name, instructor):
    mod = importlib.import_module(f"nb.{name}")
    folder = ROOT / ("instructor/notebooks" if instructor else "notebooks")
    committed = nbformat.read(folder / f"{name}.ipynb", as_version=4)
    expected = build_notebooks.build(mod, instructor)
    assert sources(committed) == sources(expected), "run: python tools/build_notebooks.py"


@pytest.mark.parametrize("name", NB_NAMES)
def test_student_notebooks_have_todos_and_no_outputs(name):
    nb = nbformat.read(ROOT / "notebooks" / f"{name}.ipynb", as_version=4)
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert all(not c.outputs for c in code_cells)
    assert any("TODO" in c.source for c in code_cells)
    assert sum("## Discussion questions" in c.source for c in nb.cells if c.cell_type == "markdown") == 1


@pytest.mark.parametrize("name", NB_NAMES)
def test_every_notebook_has_objectives_and_three_questions(name):
    nb = nbformat.read(ROOT / "instructor/notebooks" / f"{name}.ipynb", as_version=4)
    assert "Learning objectives" in nb.cells[0].source
    last = nb.cells[-1].source
    assert len(re.findall(r"^\d\. ", last, flags=re.M)) == 3


def repo_text_files():
    for p in ROOT.rglob("*"):
        if p.is_file() and p.suffix in TEXT_SUFFIX and not (set(p.relative_to(ROOT).parts) & SKIP_DIRS) \
                and "egg-info" not in str(p) and ".ipynb_checkpoints" not in str(p):
            yield p


def test_no_em_dashes_anywhere():
    bad = [str(p.relative_to(ROOT)) for p in repo_text_files() if chr(0x2014) in p.read_text(errors="ignore")]
    assert not bad, bad


def test_no_obvious_secrets():
    pat = re.compile(r"(sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{30,}|api[_-]?key\s*=\s*['\"][^'\"]+['\"])", re.I)
    bad = [str(p.relative_to(ROOT)) for p in repo_text_files()
           if p.name != "test_repo_hygiene.py" and pat.search(p.read_text(errors="ignore"))]
    assert not bad, bad
