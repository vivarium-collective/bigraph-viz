"""Tests for automatic layout fitting (``fit=`` on plot_bigraph).

A bigraph with many stores wired to a few processes lays out as one very wide
rank, which is unreadable when scaled to fit a page or column. ``fit=True``
staggers it with graphviz ``unflatten`` to bring the aspect ratio toward a
target, while leaving already-compact graphs untouched.
"""
import re

from bigraph_viz import plot_bigraph


def _aspect(rg):
    svg = rg._graph.pipe(format='svg').decode()
    wm = re.search(r'<svg[^>]*\bwidth="([0-9.]+)pt"', svg)
    hm = re.search(r'<svg[^>]*\bheight="([0-9.]+)pt"', svg)
    assert wm and hm, "graphviz SVG should carry width/height in pt"
    return float(wm.group(1)) / float(hm.group(1))


def _wide_state(n=14):
    """One hub process wired to ``n`` sibling stores -> one very wide rank."""
    state = {'hub': {'_type': 'process',
                     'inputs': {f'in{i}': [f's{i}'] for i in range(n)},
                     'outputs': {}}}
    state.update({f's{i}': 0.0 for i in range(n)})
    return state


def test_fit_reduces_wide_graph_aspect():
    state = _wide_state()
    unfit = _aspect(plot_bigraph(state))
    fit = _aspect(plot_bigraph(state, fit=True))
    assert unfit > 2.4, f"precondition: test graph should be wide (got {unfit:.2f})"
    assert fit < unfit, f"fit should reduce aspect ({fit:.2f} not < {unfit:.2f})"
    assert fit <= 2.4, f"fit should bring aspect within the default max (got {fit:.2f})"


def test_fit_leaves_compact_graph_unchanged():
    state = {'A': {'_type': 'process', 'inputs': {'in': ['s']}, 'outputs': {'out': ['t']}},
             's': 0.0, 't': 0.0}
    base = _aspect(plot_bigraph(state))
    fitted = _aspect(plot_bigraph(state, fit=True))
    assert fitted == base, f"compact graph should be untouched ({fitted:.2f} != {base:.2f})"
