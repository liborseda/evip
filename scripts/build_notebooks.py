"""Execute the guides, notebooks/*.md (MyST notebooks), into docs/guides/*.ipynb.

    python scripts/build_notebooks.py            # all guides
    python scripts/build_notebooks.py 01 03      # only those whose name starts so

The executed notebooks are what the documentation site shows; they are not
committed. Numbers quoted in markdown are fields, ``{{expr:format}}``, evaluated
in the kernel right after the cell's place in the notebook (so after the code
above it).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import jupytext
import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
SRC, OUT = ROOT / "notebooks", ROOT / "docs" / "guides"
FIELD = re.compile(r"\{\{(.+?)\}\}")


def with_field_cells(cells):
    """After each markdown cell with fields, a code cell that prints their values."""
    out = []
    for c in cells:
        out.append(c)
        if c.cell_type == "markdown" and (fields := FIELD.findall(c.source)):
            values = ", ".join("f" + repr("{" + f + "}") for f in fields)
            out.append(nbformat.v4.new_code_cell(f"print(__import__('json').dumps([{values}]))",
                                                 metadata={"fields": True}))
    return out


def fill_fields(cells):
    """Put the printed values into the markdown and drop the field cells."""
    out = []
    for c in cells:
        if c.metadata.get("fields"):
            text = "".join(o.text for o in c.outputs if o.get("name") == "stdout")
            values = iter(json.loads(text))
            out[-1].source = FIELD.sub(lambda m: next(values), out[-1].source)
        else:
            out.append(c)
    return out


def build(paths):
    OUT.mkdir(exist_ok=True)
    for path in paths:
        nb = jupytext.read(path)
        nb.metadata.pop("jupytext", None)
        nb.cells = with_field_cells(nb.cells)
        NotebookClient(nb, timeout=600, resources={"metadata": {"path": str(OUT)}}).execute()
        nb.cells = fill_fields(nb.cells)
        nbformat.write(nb, OUT / f"{path.stem}.ipynb")
        print("built", path.stem)


if __name__ == "__main__":
    pre = sys.argv[1:]
    build([p for p in sorted(SRC.glob("*.md")) if not pre or p.name.startswith(tuple(pre))])
