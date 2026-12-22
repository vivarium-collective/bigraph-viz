"""Tests for the formalism drawing primitives: open sites/holes, template
placeholder nodes, and rewrite (redex => reactum) pairs.

Graph-dicts are hand-assembled in the real shape get_graphviz_fig consumes
(`state_nodes` / `process_nodes` with `{'name','path','value','type'}` node
specs), augmented with the new `site` / `template` node attributes. Assertions
read the Graphviz `.source` (the dot) directly — no subprocess, no image diff.
"""
from bigraph_viz import plot_rewrite
from bigraph_viz.visualize_types import get_graphviz_fig


def _src(graph_dict, **kw):
    return get_graphviz_fig(graph_dict, **kw).source


def _gd(state_nodes, process_nodes=None):
    return {'state_nodes': state_nodes, 'process_nodes': process_nodes or []}


# ---- Task 1: open site / hole -------------------------------------------------

def test_site_node_gets_distinct_style():
    gd = _gd([
        {'name': 'virus', 'path': ('virus',), 'value': None, 'type': None, 'site': True},
        {'name': 'H', 'path': ('H',), 'value': 1.0, 'type': 'float'},
    ])
    src = _src(gd)
    assert 'virus' in src
    assert 'dashed' in src          # the site carries a dashed stroke (open hole)


def test_unmarked_state_nodes_have_no_dashed_style():
    # additive invariant: an ordinary edge-free state graph has no dashed styling
    gd = _gd([{'name': 'H', 'path': ('H',), 'value': 1.0, 'type': 'float'}])
    assert 'dashed' not in _src(gd)


def test_site_on_process_node_is_styled():
    # a site marker styles a process node too, not only a state node
    gd = _gd(
        state_nodes=[],
        process_nodes=[{'name': 'RulesProcess', 'path': ('rules',), 'site': True}],
    )
    assert 'dashed' in _src(gd)


# ---- Task 2: template / placeholder node --------------------------------------

def test_template_node_gets_distinct_fill():
    gd = _gd([
        {'name': 'price_ode', 'path': ('price_ode',), 'value': None, 'type': None, 'template': True},
        {'name': 'H', 'path': ('H',), 'value': 1.0, 'type': 'float'},
    ])
    src = _src(gd)
    assert 'price_ode' in src
    assert 'filled' in src          # template carries a fill distinct from the default


def test_site_and_template_on_one_node_is_well_defined():
    gd = _gd([{'name': 'x', 'path': ('x',), 'value': None, 'type': None,
               'site': True, 'template': True}])
    src = _src(gd)
    assert 'dashed' in src and 'filled' in src   # site shape/stroke + template fill


# ---- Task 3: rewrite (redex => reactum) pairs ---------------------------------

def test_plot_rewrite_two_sides_and_arrow():
    L = _gd([{'name': 'H', 'path': ('H',), 'value': 1.0, 'type': 'float'}])
    R = _gd([{'name': 'I', 'path': ('I',), 'value': 1.0, 'type': 'float'}])
    dot = plot_rewrite(L, R, label='becomes').source
    assert 'cluster' in dot
    assert dot.count('cluster') >= 2       # two clustered subgraphs
    assert 'becomes' in dot                # the rewrite arrow label


def test_plot_rewrite_shared_names_stay_distinct():
    S = _gd([{'name': 'x', 'path': ('x',), 'value': 1.0, 'type': 'float'}])
    dot = plot_rewrite(S, S, label='⇒').source
    assert dot.count("x") >= 2             # both sides present, not collapsed to one id


def test_plot_rewrite_empty_side_ok():
    L = _gd([{'name': 'H', 'path': ('H',), 'value': 1.0, 'type': 'float'}])
    empty = _gd([])
    dot = plot_rewrite(L, empty, label='⇒').source
    assert '⇒' in dot                      # arrow/label still drawn, no crash


def test_plot_rewrite_preserves_link_bonds():
    # a link-graph bond on a side must survive the id-prefixing (review Important #1)
    L = {
        'state_nodes': [
            {'name': 'a', 'path': ('a',), 'value': 1.0, 'type': 'float'},
            {'name': 'b', 'path': ('b',), 'value': 1.0, 'type': 'float'},
        ],
        'process_nodes': [],
        'place_link_endpoints': [
            {'endpoint_path': ('a',), 'anchor': 'bond1'},
            {'endpoint_path': ('b',), 'anchor': 'bond1'},
        ],
    }
    R = _gd([{'name': 'c', 'path': ('c',), 'value': 1.0, 'type': 'float'}])
    dot = plot_rewrite(L, R, label='⇒').source
    assert '__link__bond1' in dot          # the bond midpoint is drawn, not silently dropped


# ---- Review Focus #1: one figure, site + template + ordinary, each distinct ----

def _node_line(src, node_id_substr):
    return next(l for l in src.splitlines() if node_id_substr in l and '[label' in l)


def test_mixed_site_template_ordinary_each_distinct():
    gd = _gd([
        {'name': 'virus', 'path': ('virus',), 'value': None, 'type': None, 'site': True},
        {'name': 'price_ode', 'path': ('price_ode',), 'value': None, 'type': None, 'template': True},
        {'name': 'H', 'path': ('H',), 'value': 1.0, 'type': 'float'},
    ])
    src = _src(gd)
    assert 'dashed' in _node_line(src, "'virus'")        # the SITE node carries the dash
    assert 'filled' in _node_line(src, "'price_ode'")    # the TEMPLATE node carries the fill
    ordinary = _node_line(src, "'H'")
    assert 'dashed' not in ordinary and 'filled' not in ordinary   # ordinary unchanged
