"""Render graph JSON as a self-contained interactive HTML page.

No system dependencies: the layout runs in the browser, so this works in a
notebook, in a wheel-only environment, on a cluster without sudo, and in
browser Python (Pyodide, JupyterLite) where a subprocess is impossible.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from bigraph_viz.interactive.graph_json import to_graph_json, unwrap_document

ASSETS = Path(__file__).parent / "assets"


def _asset(name: str) -> str:
    return (ASSETS / name).read_text(encoding="utf-8")


SUMMARY_KEY = "__summary__"


def _array_summary(value):
    """Describe a big array instead of carrying it.

    A 121×121 field is 14,641 numbers nobody will read, and in a document of
    any size they are nearly all of the bytes. Compute the statistics here,
    where the data is, and embed the sentence.
    """
    shape, dtype = getattr(value, "shape", None), getattr(value, "dtype", None)
    try:
        if shape is not None and dtype is not None:  # numpy, duck-typed
            flat = value.reshape(-1)
            dims = "×".join(str(d) for d in shape)
            if flat.size == 0:
                return f"array {dims} ({dtype}), empty"
            return (
                f"array {dims} ({dtype}), {_num(flat.min())} … {_num(flat.max())}, "
                f"{int((flat != 0).sum())} non-zero"
            )
        dims, probe = [], value
        while isinstance(probe, (list, tuple)):
            dims.append(len(probe))
            probe = probe[0] if probe else None
        flat, numeric = [], True
        stack = [value]
        while stack:
            item = stack.pop()
            if isinstance(item, (list, tuple)):
                stack.extend(item)
            elif isinstance(item, bool) or not isinstance(item, (int, float)):
                numeric = False
            else:
                flat.append(item)
        dim_text = "×".join(str(d) for d in dims)
        if numeric and flat:
            nonzero = sum(1 for x in flat if x != 0)
            return (
                f"array {dim_text}, {_num(min(flat))} … {_num(max(flat))}, "
                f"{nonzero} non-zero"
            )
        return f"array {dim_text}"
    except Exception:
        return "array"


def _num(x):
    x = float(x)
    if x == 0:
        return "0"
    if abs(x) >= 1000 or abs(x) < 0.001:
        return f"{x:.3e}"
    return f"{round(x, 4):g}"


def _prune(value, max_items, max_chars=600):
    """Replace values too big to read with a one-line summary.

    Two things dominate a real document's bytes: numeric fields, and model
    source embedded in a process config (an SBML string runs to hundreds of
    kilobytes). Both are summarized; everything else is carried as it is.
    """
    if isinstance(value, str) and len(value) > max_chars:
        head = value[:max_chars].rstrip()
        return {SUMMARY_KEY: f"{head}\n… ({len(value):,} characters)"}
    if getattr(value, "shape", None) is not None and getattr(value, "dtype", None) is not None:
        if getattr(value, "size", 0) > max_items:
            return {SUMMARY_KEY: _array_summary(value)}
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _prune(v, max_items, max_chars) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        total, probe = len(value), value[0] if value else None
        while isinstance(probe, (list, tuple)):
            total *= len(probe)
            probe = probe[0] if probe else None
        if total > max_items:
            return {SUMMARY_KEY: _array_summary(value)}
        return [_prune(v, max_items, max_chars) for v in value]
    return value


def _json_for_script(data) -> str:
    """JSON safe to embed in a <script> block."""
    text = json.dumps(data, allow_nan=False, default=str)
    return text.replace("</", "<\\/").replace("\u2028", "\\u2028").replace(
        "\u2029", "\\u2029")


def render_html(graph, *, document=None, title=None, height=620,
                max_array_items=64, max_string_chars=600) -> str:
    """Build the full HTML page for a graph JSON document.

    Parameters
    ----------
    graph : dict
        Graph JSON, from ``to_graph_json`` or ``graph_dict_to_json``.
    document : dict, optional
        The original document, shown in the JSON panel beside the diagram.
    title : str, optional
        Heading for the page.
    height : int
        Height of the figure in a notebook, in pixels.
    max_array_items : int
        Arrays larger than this are embedded as a one-line summary rather than
        in full, which is what keeps a page over a spatial model small.
    max_string_chars : int
        Strings longer than this are truncated with their full length noted —
        an embedded SBML or CellML model, typically.
    """
    payload = {
        "graph": graph,
        "document": (_prune(document, max_array_items, max_string_chars)
                     if document is not None else None),
        "title": title or (graph.get("meta") or {}).get("title") or "bigraph",
    }
    template = _asset("viewer.html")
    return (
        template
        .replace("/*__VIEWER_CSS__*/", _asset("viewer.css"))
        .replace("/*__VIEWER_JS__*/", _asset("viewer.js"))
        .replace('"__PAYLOAD__"', _json_for_script(payload))
        .replace("__HEIGHT__", str(int(height)))
    )


def plot_interactive(
    state,
    schema=None,
    core=None,
    *,
    out=None,
    title=None,
    height=620,
    include_document=True,
    max_array_items=64,
    max_string_chars=600,
):
    """Draw a bigraph as an interactive figure.

    In a notebook, the return value displays itself. With ``out`` it writes a
    self-contained HTML file that opens in any browser.

    >>> fig = plot_interactive(document)                  # notebook
    >>> plot_interactive(document, out='model.html')      # file

    Neither path needs Graphviz.
    """
    graph = to_graph_json(state, schema=schema, core=core, title=title)
    html = render_html(
        graph,
        document=unwrap_document(state) if include_document else None,
        title=title,
        height=height,
        max_array_items=max_array_items,
        max_string_chars=max_string_chars,
    )
    figure = InteractiveBigraph(html, graph, height=height)
    if out:
        path = os.fspath(out)
        Path(path).write_text(html, encoding="utf-8")
        figure.path = path
    return figure


def render_gallery(items, *, title=None, height=620, max_array_items=64,
                   max_string_chars=600):
    """One page carrying several models, with a picker to switch between them.

    Useful for documentation, and for comparing the variants of a study —
    control against each perturbation — without opening three pages.

    Parameters
    ----------
    items : mapping or sequence
        ``{title: document}``, or a sequence of ``(title, document)``.
    """
    pairs = list(items.items()) if hasattr(items, "items") else list(items)
    examples = []
    for name, document in pairs:
        document = unwrap_document(document)
        examples.append({
            "title": name,
            "graph": to_graph_json(document, title=name),
            "document": _prune(document, max_array_items, max_string_chars),
        })
    payload = {
        "examples": examples,
        "title": title or (examples[0]["title"] if examples else "bigraph"),
    }
    template = _asset("viewer.html")
    return (
        template
        .replace("/*__VIEWER_CSS__*/", _asset("viewer.css"))
        .replace("/*__VIEWER_JS__*/", _asset("viewer.js"))
        .replace('"__PAYLOAD__"', _json_for_script(payload))
        .replace("__HEIGHT__", str(int(height)))
    )


def plot_gallery(items, *, out=None, title=None, height=620, **kwargs):
    """Build a gallery page; see :func:`render_gallery`."""
    html = render_gallery(items, title=title, height=height, **kwargs)
    figure = InteractiveBigraph(html, {"meta": {"counts": {}}}, height=height)
    if out:
        figure.write(out)
    return figure


class InteractiveBigraph:
    """An interactive figure. Displays itself in a notebook."""

    def __init__(self, html: str, graph: dict, *, height: int = 620):
        self.html = html
        self.graph = graph
        self.height = height
        self.path = None

    def _repr_html_(self) -> str:
        # srcdoc keeps the page's scripts and styles out of the notebook.
        escaped = (
            self.html.replace("&", "&amp;").replace('"', "&quot;")
        )
        return (
            f'<iframe srcdoc="{escaped}" style="width:100%;height:{self.height}px;'
            'border:1px solid rgba(128,128,128,.25);border-radius:8px" '
            'sandbox="allow-scripts"></iframe>'
        )

    def write(self, path):
        Path(os.fspath(path)).write_text(self.html, encoding="utf-8")
        self.path = os.fspath(path)
        return self.path

    def __repr__(self) -> str:
        counts = (self.graph.get("meta") or {}).get("counts", {})
        inner = ", ".join(f"{v} {k}" for k, v in counts.items())
        return f"<InteractiveBigraph: {inner}>"
