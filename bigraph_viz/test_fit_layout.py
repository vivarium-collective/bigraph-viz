"""Tests for automatic layout fitting (``fit=`` on plot_bigraph).

A bigraph with many stores wired to a few processes lays out as one very wide
rank, which is unreadable when scaled to fit a page or column. ``fit=True``
staggers it with graphviz ``unflatten`` to bring the aspect ratio toward a
target, while leaving already-compact graphs untouched.

``unflatten`` is a heuristic whose restructuring of a given shape varies across
graphviz versions (an older ``apt`` graphviz may leave a fan-in star untouched
where a newer one staggers it). So the contract ``fit_layout`` guarantees on
*every* version is only "never render worse than the original"; it reduces the
aspect wherever this graphviz can stagger the shape. The tests below pin that
contract: the robust guarantee always, the reduction where supported (skipped
otherwise), and the fallback when ``unflatten`` fails to help.
"""
import re

import graphviz
import pytest

from bigraph_viz import plot_bigraph
from bigraph_viz.visualize_types import fit_layout, _svg_aspect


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


def test_fit_never_worsens_wide_graph():
    """The cross-version guarantee: fitting never renders worse than the original."""
    state = _wide_state()
    unfit = _aspect(plot_bigraph(state))
    fit = _aspect(plot_bigraph(state, fit=True))
    assert unfit > 2.4, f"precondition: test graph should be wide (got {unfit:.2f})"
    assert fit <= unfit + 1e-9, f"fit should never worsen aspect ({fit:.2f} > {unfit:.2f})"


def test_fit_reduces_wide_graph_where_graphviz_can_stagger():
    """Where this graphviz actually staggers the shape, the aspect drops within max."""
    state = _wide_state()
    base = plot_bigraph(state)
    fitted = plot_bigraph(state, fit=True)
    unfit, fit = _aspect(base), _aspect(fitted)
    if fitted._graph.source == base._graph.source:
        pytest.skip("this graphviz's unflatten does not restructure a fan-in star")
    assert fit < unfit, f"a restructured graph should be less wide ({fit:.2f} not < {unfit:.2f})"
    assert fit <= 2.4, f"fit should bring aspect within the default max (got {fit:.2f})"


def test_fit_falls_back_when_unflatten_does_not_help(monkeypatch):
    """If unflatten returns a graph that renders no narrower, keep the original.

    This reproduces the older-graphviz behaviour where ``unflatten`` leaves a
    fan-in star untouched: the decoy renders identically to the original (a
    distinct object, same aspect), so fit_layout must return the original.
    """
    state = _wide_state()
    base = plot_bigraph(state)._graph

    # Distinct object, identical dot -> identical render -> no aspect improvement.
    no_help = graphviz.Source(base.source)
    assert _svg_aspect(no_help) == pytest.approx(_svg_aspect(base))
    monkeypatch.setattr(type(base), 'unflatten', lambda self, **kw: no_help)

    result = fit_layout(base)
    assert result is base, "fit_layout should fall back to the original when unflatten does not reduce aspect"


def test_fit_leaves_compact_graph_unchanged():
    state = {'A': {'_type': 'process', 'inputs': {'in': ['s']}, 'outputs': {'out': ['t']}},
             's': 0.0, 't': 0.0}
    base = _aspect(plot_bigraph(state))
    fitted = _aspect(plot_bigraph(state, fit=True))
    assert fitted == base, f"compact graph should be untouched ({fitted:.2f} != {base:.2f})"
