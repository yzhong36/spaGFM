"""Sphinx configuration for the spaGFM documentation."""

from __future__ import annotations

import os
import shutil
import sys
import tomllib
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent

# Import spaGFM straight from the repository (no install needed) and make the
# local extension in ``_ext`` importable.
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE / "_ext"))

# -- Project information -----------------------------------------------------

with open(ROOT / "pyproject.toml", "rb") as f:
    _meta = tomllib.load(f)["project"]

project = "spaGFM"
author = "spaGFM developers"
copyright = f"{datetime.now():%Y}, {author}"
release = _meta["version"]
version = ".".join(release.split(".")[:2])

repository_url = "https://github.com/yzhong36/spaGFM"
repository_branch = "main"

# -- Content pulled in from the rest of the repository -------------------------
# The notebooks and the model figure live outside ``docs/``. They are copied in
# at build time so there is one source of truth; the copies are git-ignored.

_NOTEBOOK_DIR = HERE / "tutorials" / "notebooks"
_NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)
for _nb in sorted((ROOT / "tutorials").glob("*.ipynb")):
    shutil.copy2(_nb, _NOTEBOOK_DIR / _nb.name)

_IMG_DIR = HERE / "_static" / "img"
_IMG_DIR.mkdir(parents=True, exist_ok=True)
shutil.copy2(ROOT / "fig" / "model.png", _IMG_DIR / "model.png")

# -- General configuration ---------------------------------------------------

extensions = [
    "myst_nb",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx_design",
    "sphinx_copybutton",
    "argparse_cli",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "**.ipynb_checkpoints"]
# ".rst" comes first on purpose: autosummary writes its stub pages with the
# first suffix listed here, and those stubs are reStructuredText.
source_suffix = {
    ".rst": "restructuredtext",
    ".md": "myst-nb",
    ".ipynb": "myst-nb",
}
nitpicky = False

# MyST / notebooks. Notebooks are rendered with the outputs stored in them;
# they need a GPU and multi-GB checkpoints, so they are never executed here.
myst_enable_extensions = ["colon_fence", "deflist", "dollarmath", "substitution"]
myst_heading_anchors = 3
myst_substitutions = {"release": release}
nb_execution_mode = "off"
nb_merge_streams = True
nb_output_stderr = "remove"  # hide logging and warning noise saved in the notebooks

# API reference. The heavy runtime dependencies (PyTorch, PyG, scGPT, ...) are
# mocked, so the docs build in a small environment without a GPU.
autosummary_generate = True
autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_default_options = {"show-inheritance": True}
autoclass_content = "both"
autodoc_inherit_docstrings = False
napoleon_google_docstring = True
napoleon_numpy_docstring = True
autodoc_mock_imports = [
    "anndata",
    "concept",
    "cudf",
    "cuml",
    "einops",
    "h5py",
    "numpy",
    "pandas",
    "scanpy",
    "scgpt",
    "scipy",
    "sklearn",
    "torch",
    "torch_cluster",
    "torch_geometric",
    "torchmetrics",
    "tqdm",
    "umap",
    "wandb",
]

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "torch": ("https://docs.pytorch.org/docs/stable", None),
    "torch_geometric": ("https://pytorch-geometric.readthedocs.io/en/latest", None),
    "anndata": ("https://anndata.readthedocs.io/en/stable", None),
    "scanpy": ("https://scanpy.readthedocs.io/en/stable", None),
}
intersphinx_timeout = 10

# Do not copy the shell prompt when a reader clicks "copy" on a code block.
copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True

# -- HTML output -------------------------------------------------------------

html_theme = "sphinx_book_theme"
html_title = "spaGFM"
html_static_path = ["_static"]
html_css_files = ["css/custom.css"]
html_favicon = "_static/img/spagfm-mark.svg"
html_show_sphinx = False
# Read the Docs sets the canonical URL itself; this is the GitHub Pages address.
html_baseurl = os.environ.get("READTHEDOCS_CANONICAL_URL", "https://yzhong36.github.io/spaGFM/")

html_theme_options = {
    "repository_url": repository_url,
    "repository_branch": repository_branch,
    "path_to_docs": "docs",
    "use_repository_button": True,
    "use_issues_button": True,
    "use_edit_page_button": True,
    "use_download_button": False,
    "navigation_with_keys": False,
    "show_toc_level": 2,
    "home_page_in_toc": False,
    "logo": {
        "text": "spaGFM",
        "image_light": "_static/img/spagfm-mark.svg",
        "image_dark": "_static/img/spagfm-mark-dark.svg",
        "alt_text": "spaGFM documentation - Home",
    },
    "icon_links": [
        {
            "name": "GitHub",
            "url": repository_url,
            "icon": "fa-brands fa-github",
        },
        {
            "name": "Hugging Face model zoo",
            "url": "https://huggingface.co/tinywind123/spaGFM",
            "icon": "fa-solid fa-cube",
        },
    ],
}


# -- Hooks -------------------------------------------------------------------


def _class_signature_from_init(app, what, name, obj, options, signature, return_annotation):
    """Show the real ``__init__`` signature for the model classes.

    ``torch.nn.Module`` is mocked during the build, which makes autodoc fall
    back to ``(*args, **kwargs)``. Read the signature from ``__init__`` instead.
    """
    import inspect

    if what != "class" or "__init__" not in vars(obj):
        return None
    try:
        sig = inspect.signature(vars(obj)["__init__"])
    except (TypeError, ValueError):
        return None
    # Drop ``self``; types are listed in the parameter descriptions instead.
    params = [p.replace(annotation=inspect.Parameter.empty) for p in list(sig.parameters.values())[1:]]
    return str(sig.replace(parameters=params, return_annotation=inspect.Signature.empty)), None


def setup(app):
    app.connect("autodoc-process-signature", _class_signature_from_init)
