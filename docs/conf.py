"""Sphinx configuration of the documentation site, https://liborseda.github.io/evip/.

    python scripts/build_notebooks.py               # execute the guides into docs/guides
    sphinx-build -W docs docs/_build/html
"""

import evip

project = "evip"
author = "Libor Seda"
copyright = f"2026, {author}"
release = evip.__version__

extensions = ["myst_nb", "sphinx.ext.autodoc"]
exclude_patterns = ["_build"]
nb_execution_mode = "off"  # scripts/build_notebooks.py executes the guides
myst_enable_extensions = ["dollarmath"]
autodoc_member_order = "bysource"

html_theme = "furo"
html_title = f"evip {release}"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
