# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#
import html
import os
import sys
from docutils import nodes
from docutils.parsers.rst import Directive
sys.path.insert(0, os.path.abspath('..'))     # import hyperseti from the repository for autodoc

# -- Project information -----------------------------------------------------

project = 'hyperseti'
copyright = '2023-2026, Danny C. Price'
author = 'Danny C. Price'

# The full version, including alpha/beta/rc tags (read from pyproject.toml)
import re
with open(os.path.join(os.path.dirname(__file__), '..', 'pyproject.toml')) as fh:
    release = re.search(r'^version\s*=\s*"([^"]+)"', fh.read(), re.M).group(1)
version = release

# hyperseti.version reads the installed package version. The docs build imports hyperseti
# from the source tree without installing it, so fall back to the pyproject.toml version
# when the package is not installed.
import importlib.metadata as _metadata
_installed_version = _metadata.version
def _version(name):
    try:
        return _installed_version(name)
    except _metadata.PackageNotFoundError:
        if name == 'hyperseti':
            return release
        raise
_metadata.version = _version

# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    'myst_nb',
    'sphinx_rtd_theme',
    'sphinx_copybutton',
    'sphinx.ext.autodoc',
    'sphinx.ext.napoleon',      # Google-style docstrings (Args:, Returns:)
    'sphinx.ext.mathjax',
    'sphinx.ext.viewcode',
]

# Notebook rendering (render pre-executed notebook outputs without requiring a GPU on RTD/CI)
nb_execution_mode = "off"
nb_merge_streams = True

# autodoc: mock packages that need a GPU or are optional, so the API reference builds
# on machines without CUDA (e.g. Read the Docs)
autodoc_mock_imports = ['cupy', 'cupyx', 'setigen', 'hdf5plugin', 'capnp', 'jetsum', 'mcp', 'anyio']
autodoc_member_order = 'bysource'
autodoc_typehints = 'description'
napoleon_google_docstring = True
napoleon_numpy_docstring = False

# Generate anchors for headings down to level 3, so pages can link to sections
myst_heading_anchors = 3

# Enable $...$ and $$...$$ math syntax in MyST Markdown
myst_enable_extensions = [
    'dollarmath',
    'amsmath',
    'colon_fence',
]
myst_fence_as_directive = ['mermaid']

html_css_files = ["extra.css"]
html_js_files = [
    "https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.min.js",
    "mermaid_init.js",
]

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store', '**.ipynb_checkpoints']

html_logo = "_static/hyperseti-logo-128px.png"

# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = 'sphinx_rtd_theme'
html_theme_options = {
    'collapse_navigation': False,
    'navigation_depth': 2,
}

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ['_static']

# -- Docstring clean-up for autodoc -------------------------------------------
# hyperseti docstrings are written as plain text, not reStructuredText. This hook, which runs
# after napoleon, makes them parse:
#   - module docstrings are dropped (the usage pages cover the same ground);
#   - ``` fences, and indented blocks that follow a top-level line (method lists, usage
#     examples), are shown verbatim as literal blocks;
#   - elsewhere '|' is escaped, so '|x|' is not read as a substitution.
def _indent(line):
    return len(line) - len(line.lstrip())


def _clean_docstring(app, what, name, obj, options, lines):
    if what == 'module':
        lines[:] = []
        return
    out = []
    in_fence = False          # inside a ``` fence
    block_indent = None       # indent of the line that opened an indented literal block
    for line in lines:
        if line.strip().startswith('```'):
            if not in_fence:
                out.extend([line[:_indent(line)] + '::', ''])
            else:
                out.append('')
            in_fence = not in_fence
            continue
        if in_fence:
            out.append('    ' + line)
            continue
        if block_indent is not None and line.strip() and _indent(line) <= block_indent:
            out.append('')                      # end of literal block
            block_indent = None
        prev = out[-1] if out else ''
        if (block_indent is None and line.strip() and prev.strip()
                and _indent(prev) == 0 and _indent(line) > 0
                and not prev.startswith((':', '..', '* ', '- ')) and not prev.endswith('::')):
            out[-1] = prev[:-1] + '::' if prev.endswith(':') else prev + '::'
            out.append('')
            block_indent = 0
        out.append(line if block_indent is not None else line.replace('|', r'\|'))
    lines[:] = out


class _MermaidDirective(Directive):
    """Render ```mermaid fences and .. mermaid:: blocks for client-side Mermaid.js."""

    has_content = True

    def run(self):
        code = html.escape('\n'.join(self.content))
        node = nodes.raw('', f'<pre class="mermaid">\n{code}\n</pre>', format='html')
        return [node]


def setup(app):
    app.add_directive('mermaid', _MermaidDirective)
    app.connect('autodoc-process-docstring', _clean_docstring)
