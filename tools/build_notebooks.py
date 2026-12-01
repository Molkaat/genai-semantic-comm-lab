"""Generate student and instructor notebooks from one source of truth.

Usage:  python tools/build_notebooks.py

Each notebook lives in tools/nb/nbXX_*.py and defines TITLE, MINUTES, OBJECTIVES,
CELLS and QUESTIONS. Cells are md(...), code(...) or todo(student=..., solution=...).
Student notebooks get the TODO stubs; instructor notebooks get the solutions.
"""
from __future__ import annotations

import importlib
import pkgutil
import sys
import textwrap
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))

SETUP = '''\
# Setup: works locally and on Colab
import sys, subprocess
try:
    import semcomlab
except ImportError:  # e.g. fresh Colab runtime
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                           "git+https://github.com/Molkaat/genai-semantic-comm-lab.git"])
    import semcomlab

import numpy as np, torch, matplotlib.pyplot as plt
from semcomlab import channels as ch
from semcomlab.utils import set_seed, env_check, check, fast_mode, scale, log_result
plt.rcParams.update({"figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.3})
SEED = 0
set_seed(SEED)
FAST = fast_mode()   # SEMCOM_FAST=1 shrinks every experiment (used by CI)
'''


def md(text):
    return ("md", textwrap.dedent(text).strip())


def code(text):
    return ("code", textwrap.dedent(text).strip())


def todo(student, solution):
    return ("todo", textwrap.dedent(student).strip(), textwrap.dedent(solution).strip())


def build(mod, instructor: bool):
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    who = "Instructor solutions" if instructor else "Student notebook"
    head = f"# {mod.TITLE}\n\n*{who}. About {mod.MINUTES} minutes. Runs on CPU.*\n\n**Learning objectives**\n\n"
    head += "\n".join(f"- {o}" for o in mod.OBJECTIVES)
    cells = [nbf.v4.new_markdown_cell(head), nbf.v4.new_code_cell(SETUP)]
    for c in mod.CELLS:
        if c[0] == "md":
            cells.append(nbf.v4.new_markdown_cell(c[1]))
        elif c[0] == "code":
            cells.append(nbf.v4.new_code_cell(c[1]))
        else:
            cell = nbf.v4.new_code_cell(c[2] if instructor else c[1])
            cell.metadata["tags"] = ["solution" if instructor else "todo"]
            cells.append(cell)
    q = "## Discussion questions\n\n" + "\n".join(f"{i}. {t}" for i, t in enumerate(mod.QUESTIONS, 1))
    cells.append(nbf.v4.new_markdown_cell(q))
    nb.cells = cells
    return nb


def main():
    (ROOT / "notebooks").mkdir(exist_ok=True)
    (ROOT / "instructor" / "notebooks").mkdir(parents=True, exist_ok=True)
    names = sorted(m.name for m in pkgutil.iter_modules([str(Path(__file__).parent / "nb")]))
    for name in names:
        mod = importlib.import_module(f"nb.{name}")
        for instructor, folder in [(False, ROOT / "notebooks"), (True, ROOT / "instructor" / "notebooks")]:
            nbf.write(build(mod, instructor), folder / f"{name}.ipynb")
        print("built", name)


if __name__ == "__main__":
    main()
