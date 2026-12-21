"""Interactive, dependency-free rendering of bigraphs.

The Graphviz backend stays the right tool for a publication-quality static
figure. This backend covers the other case: looking at a document, including
one too large to read, with nothing to install.

    from bigraph_viz.interactive import plot_interactive

    plot_interactive(document)                   # inline in a notebook
    plot_interactive(document, out='model.html') # a file to open or share
"""

from bigraph_viz.interactive.graph_json import (
    graph_dict_to_json,
    to_graph_json,
    unwrap_document,
)
from bigraph_viz.interactive.render import (
    InteractiveBigraph,
    plot_gallery,
    plot_interactive,
    render_gallery,
    render_html,
)

__all__ = [
    "InteractiveBigraph",
    "graph_dict_to_json",
    "plot_gallery",
    "plot_interactive",
    "render_gallery",
    "render_html",
    "to_graph_json",
    "unwrap_document",
]
