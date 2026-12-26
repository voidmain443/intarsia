"""Sphinx configuration. Build the site from the repository root with::

uv run --isolated --group docs sphinx-build -W --keep-going docs build/docs
"""

from __future__ import annotations

import importlib
import inspect
import re
import types
from html import escape
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from docutils import nodes
from docutils.statemachine import StringList
from sphinx.application import Sphinx
from sphinx.ext.autosummary import Autosummary
from sphinx.transforms import SphinxTransform

import intarsia as ia

HERE = Path(__file__).parent

project = "intarsia"
author = "intarsia contributors"
project_copyright = "intarsia contributors"
version = release = ia.__version__

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx_copybutton",
    "sphinx_design",
]
exclude_patterns = ["assets"]
nitpicky = False

# ---- Markdown

myst_enable_extensions = ["colon_fence", "deflist"]
myst_heading_anchors = 3
suppress_warnings = ["myst.strikethrough"]
copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True

# ---- API reference

autosummary_generate = False
autodoc_default_options = {
    "members": True,
    "undoc-members": True,
    "show-inheritance": False,
}
autodoc_member_order = "bysource"
autodoc_typehints = "none"  # the signatures repeat what the parameter lists say
autodoc_preserve_defaults = True
napoleon_google_docstring = False
napoleon_use_rtype = False
napoleon_use_ivar = True  # attributes are part of the class description, not objects

# ---- HTML

REPOSITORY = "https://github.com/voidmain443/intarsia"
PYPI = "https://pypi.org/project/intarsia/"
DESCRIPTION = (
    "Process mining for Python in small pieces: any event data in, "
    "beautiful pictures and experiments out."
)

HOME_TITLE = "intarsia: process mining for Python in small pieces"

html_theme = "pydata_sphinx_theme"
html_title = "intarsia"
html_baseurl = "https://voidmain443.github.io/intarsia/"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_favicon = "_static/favicon.svg"
html_show_sourcelink = False
html_copy_source = False  # the source of a page is one click away, in the repository
templates_path = ["_templates"]
html_context = {
    # "Edit on GitHub" of the theme
    "github_user": "voidmain443",
    "github_repo": "intarsia",
    "github_version": "main",
    "doc_path": "docs",
    # the footer
    "repository_url": REPOSITORY,
    "pypi_url": PYPI,
}
html_theme_options = {
    "logo": {
        "text": "intarsia",
        "image_light": "_static/logo-mark.svg",
        "image_dark": "_static/logo-mark-dark.svg",
        "alt_text": "",  # the name stands next to the mark
    },
    "icon_links": [
        {"name": "GitHub", "url": REPOSITORY, "icon": "fa-brands fa-github"},
        {"name": "PyPI", "url": PYPI, "icon": "fa-solid fa-cube"},
    ],
    "navbar_align": "left",
    "header_links_before_dropdown": 6,
    "show_toc_level": 2,
    "navigation_with_keys": False,
    "use_edit_page_button": True,
    # The first page and the 404 page use the full width; their edit link is in the footer.
    "secondary_sidebar_items": {
        "**": ["page-toc", "edit-this-page"],
        "index": [],
        "404": [],
    },
    "footer_start": ["copyright", "footer-about"],
    "footer_end": ["footer-links"],
}
# Pages without subpages have no use for the left column.
html_sidebars: dict[str, list[str]] = {
    page: []
    for page in (
        "index",
        "getting-started",
        "gallery",
        "pm4py",
        "algorithms",
        "glossary",
        "faq",
        "changelog",
        "contributing",
        "dev/architecture",
        "404",
    )
}


def unwrap_pieces() -> None:
    """Show pieces to autodoc as the plain functions they were written as.

    A piece is a callable object; without this, autodoc would describe the object and not
    the function with its signature and docstring.
    """
    names = [f"intarsia.{name}" for name in ia._SUBMODULES]
    names += ["intarsia.plot.charts", "intarsia.conform.rules", "intarsia.experiment.stats"]
    for name in names:
        module = importlib.import_module(name)
        for public in getattr(module, "__all__", ()):
            function = getattr(getattr(module, public), "__wrapped__", None)
            if isinstance(function, types.FunctionType):
                setattr(module, public, function)


def footnotes_as_list(
    _app: Any, _what: str, _name: str, _obj: Any, _opt: Any, lines: list[str]
) -> None:
    """Turn the numbered references of a docstring into a list.

    Inside a Markdown page docutils cannot connect ``[1]_`` with ``.. [1]``.
    """
    for i, line in enumerate(lines):
        lines[i] = re.sub(r"\[(\d+)\]_", r"[\1]", re.sub(r"^\.\. \[(\d+)\]", r"-  [\1]", line))


class PublicNames(Autosummary):
    """``.. public-names:: intarsia.stats``: a table of everything the module exports."""

    required_arguments = 1
    has_content = False

    def run(self) -> list[nodes.Node]:
        module = importlib.import_module(self.arguments[0])
        names = [
            f"~{self.arguments[0]}.{name}"
            for name in sorted(module.__all__, key=str.lower)
            if not isinstance(getattr(module, name), types.ModuleType | str | int | tuple | dict)
            and not self.belongs_to_core(getattr(module, name))
        ]
        self.content = StringList(names, source=self.arguments[0])
        self.options["nosignatures"] = None
        # Names are absolute, whatever module the page described last.
        context = self.env.ref_context
        outer = context.pop("py:module", None)
        try:
            return super().run()
        finally:
            if outer is not None:
                context["py:module"] = outer

    def belongs_to_core(self, value: object) -> bool:
        """A class of ``intarsia.core`` that a subpackage exports again is described there only."""
        home = getattr(value, "__module__", "") if isinstance(value, type) else ""
        return home.startswith("intarsia.core") and self.arguments[0] != "intarsia.core"

    def get_items(self, names: list[str]) -> list[tuple[str, str | None, str, str]]:
        """Use the first paragraph where the first sentence was cut inside a literal."""
        items = []
        for name, signature, summary, real_name in super().get_items(names):
            if summary.count("``") % 2:
                module, _, attribute = real_name.rpartition(".")
                text = inspect.getdoc(getattr(importlib.import_module(module), attribute)) or ""
                summary = " ".join(text.split("\n\n")[0].split())
            items.append((name, signature, summary, real_name))
        return items


class DarkPictures(SphinxTransform):
    """Add ``name-dark.svg`` next to ``name.svg``; the theme shows the one that fits.

    Pages refer to the light picture with plain Markdown, so they also read well outside
    the site.
    """

    default_priority = 200

    def apply(self, **_: Any) -> None:
        page = Path(self.env.doc2path(self.env.docname))
        for image in list(self.document.findall(nodes.image)):
            light = Path(image["uri"])
            dark = light.with_name(f"{light.stem}-dark{light.suffix}")
            if not (page.parent / dark).is_file():
                continue
            twin = image.deepcopy()
            image["classes"].append("only-light")
            twin["uri"] = dark.as_posix()
            twin["classes"].append("only-dark")
            image.parent.insert(image.parent.index(image) + 1, twin)


def describe(doctree: nodes.document | None) -> str:
    """The first paragraph of a page, for search engines and link previews."""
    if doctree is not None:
        for paragraph in doctree.findall(nodes.paragraph):
            text = " ".join(paragraph.astext().split())
            if len(text) > 200:
                text = text[:199].rsplit(" ", 1)[0] + "…"
            if text:
                return text
    return DESCRIPTION


def head_tags(
    app: Sphinx, pagename: str, _template: str, context: dict[str, Any], doctree: Any
) -> None:
    """Add the description and the Open Graph and Twitter card tags of a page.

    The 404 page is served for any missing address, so its relative links are resolved
    from the root of the site with ``<base>``.
    """
    base = app.config.html_baseurl
    title = context.get("title") or project
    title = re.sub(r"<[^>]+>", "", title)
    if pagename == app.config.root_doc:
        title = HOME_TITLE
        context["home_title"] = HOME_TITLE  # for <title>, see _templates/layout.html
    else:
        title = f"{title} | {project}"
    korean = pagename.startswith("ko/")
    if korean:
        context["language"] = "ko"
    tags = {
        "og:type": "website",
        "og:site_name": project,
        "og:title": title,
        "og:description": describe(doctree),
        "og:url": base + app.builder.get_target_uri(pagename),
        "og:image": base + "_static/social-card.png",
        "og:image:width": "1200",
        "og:image:height": "630",
        "og:image:alt": "intarsia: a process map drawn by the library",
        "og:locale": "ko_KR" if korean else "en_US",
    }
    twitter = {
        "twitter:card": "summary_large_image",
        "twitter:title": title,
        "twitter:description": tags["og:description"],
        "twitter:image": tags["og:image"],
    }
    lines = [f'<meta name="description" content="{escape(tags["og:description"])}" />']
    lines += [f'<meta property="{k}" content="{escape(v)}" />' for k, v in tags.items()]
    lines += [f'<meta name="{k}" content="{escape(v)}" />' for k, v in twitter.items()]
    static = context["pathto"]
    lines += [
        f'<link rel="icon" type="image/png" sizes="32x32" '
        f'href="{static("_static/favicon-32.png", 1)}" />',
        f'<link rel="apple-touch-icon" sizes="180x180" '
        f'href="{static("_static/apple-touch-icon.png", 1)}" />',
    ]
    if pagename == "404":
        lines.insert(0, f'<base href="{escape(urlsplit(base).path)}" />')
        lines.append('<meta name="robots" content="noindex" />')
    context["metatags"] = context.get("metatags", "") + "\n".join(lines) + "\n"


def sitemap_and_robots(app: Sphinx, exception: Exception | None) -> None:
    """Write ``sitemap.xml`` and ``robots.txt`` next to the pages."""
    if exception is not None or app.builder.format != "html":
        return
    base = app.config.html_baseurl
    pages = sorted(app.env.found_docs - {"404"})
    urls = [base + app.builder.get_target_uri(page) for page in pages]
    urls = [re.sub(r"(^|/)index\.html$", r"\1", url) if url != base else url for url in urls]
    entries = "".join(f"  <url><loc>{escape(url)}</loc></url>\n" for url in urls)
    sitemap = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        f"{entries}</urlset>\n"
    )
    out = Path(app.outdir)
    (out / "sitemap.xml").write_text(sitemap, encoding="utf-8")
    (out / "robots.txt").write_text(
        f"User-agent: *\nAllow: /\n\nSitemap: {base}sitemap.xml\n", encoding="utf-8"
    )


def setup(app: Sphinx) -> dict[str, Any]:
    unwrap_pieces()
    app.add_directive("public-names", PublicNames)
    app.connect("autodoc-process-docstring", footnotes_as_list, priority=900)
    app.add_transform(DarkPictures)
    app.connect("html-page-context", head_tags)
    app.connect("build-finished", sitemap_and_robots)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
