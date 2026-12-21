"""Tests for the interactive backend.

None of these need Graphviz — that is the point of the backend, so the suite
would be misleading if it quietly depended on it.
"""

import json
import sys

import pytest

from bigraph_viz.interactive import (
    graph_dict_to_json,
    plot_interactive,
    render_html,
    to_graph_json,
)
from bigraph_viz.interactive.graph_json import _prune_unwired, unwrap_document
from bigraph_viz.interactive.render import _prune, SUMMARY_KEY


NESTED = {
    'environment': {
        'glucose': 12.0,
        'cell_0': {
            'mass': 1.0,
            'species': {'A': 0.5, 'B': 0.2},
            'grow': {
                '_type': 'process', 'address': 'local:Grow',
                'config': {'rate': 0.03}, 'interval': 1.0,
                'inputs': {'mass': ['mass'], 'glucose': ['..', 'glucose']},
                'outputs': {'mass': ['mass']}},
            'ode': {
                '_type': 'process', 'address': 'local:Tellurium',
                'interval': 0.1,
                'inputs': {'species': ['species']},
                'outputs': {'species': ['species']}},
        },
    },
    'report': {
        '_type': 'step', 'address': 'local:Report',
        'inputs': {'glucose': ['environment', 'glucose']}},
}


def _by_id(graph):
    return {node['id']: node for node in graph['nodes']}


def test_place_graph_becomes_nesting():
    """A store inside a store is a child, not a sibling."""
    nodes = _by_id(to_graph_json(NESTED))
    assert nodes['environment']['parent'] is None
    assert nodes['environment/cell_0']['parent'] == 'environment'
    assert nodes['environment/cell_0/species']['parent'] == 'environment/cell_0'
    assert nodes['environment/cell_0/grow']['parent'] == 'environment/cell_0'


def test_nesting_survives_three_levels():
    graph = to_graph_json(NESTED, prune_unwired=False)
    nodes = _by_id(graph)
    assert nodes['environment/cell_0/species/A']['parent'] == \
        'environment/cell_0/species'


def test_a_step_is_not_a_process():
    nodes = _by_id(to_graph_json(NESTED))
    assert nodes['report']['kind'] == 'step'
    assert nodes['environment/cell_0/grow']['kind'] == 'process'


def test_address_and_interval_are_carried():
    grow = _by_id(to_graph_json(NESTED))['environment/cell_0/grow']
    assert grow['address'] == 'local:Grow'
    assert grow['interval'] == 1.0


def test_a_port_that_reads_and_writes_is_one_bidirectional_wire():
    """`mass` is wired in both directions; it should not appear twice."""
    edges = to_graph_json(NESTED)['edges']
    mass = [e for e in edges if e['target'] == 'environment/cell_0/mass']
    assert len(mass) == 1
    assert mass[0]['direction'] == 'both'


def test_a_relative_wire_reaches_out_of_its_parent():
    edges = to_graph_json(NESTED)['edges']
    assert any(
        e['source'] == 'environment/cell_0/grow'
        and e['target'] == 'environment/glucose'
        and e['direction'] == 'read'
        for e in edges)


def test_unwired_leaf_stores_are_dropped_but_counted():
    graph = to_graph_json(NESTED)
    assert 'environment/cell_0/species/A' not in _by_id(graph)
    assert graph['meta']['hidden'] >= 2
    # the parent is kept: something wires to it
    assert 'environment/cell_0/species' in _by_id(graph)


def test_pruning_keeps_an_unwired_process():
    """An unwired process is a fact worth seeing, not noise."""
    nodes = {
        'p': {'id': 'p', 'kind': 'process', 'parent': None, 'path': ['p']},
        's': {'id': 's', 'kind': 'store', 'parent': None, 'path': ['s']},
    }
    kept, removed = _prune_unwired(nodes, [])
    assert set(kept) == {'p'}
    assert removed == 1


def test_pruning_runs_to_a_fixed_point():
    """A container emptied by pruning is itself pruned."""
    nodes = {
        'a': {'id': 'a', 'kind': 'store', 'parent': None, 'path': ['a']},
        'a/b': {'id': 'a/b', 'kind': 'store', 'parent': 'a', 'path': ['a', 'b']},
    }
    kept, removed = _prune_unwired(nodes, [])
    assert kept == {}
    assert removed == 2


def test_a_saved_composite_is_unwrapped():
    """Otherwise the whole model is drawn inside one box called `state`."""
    document = {'state': {'x': 1.0}, 'schema': {}, 'global_time_precision': None}
    assert unwrap_document(document) == {'x': 1.0}


def test_a_lone_state_key_is_unwrapped():
    """compose-api returns {'state': …} with nothing beside it."""
    assert unwrap_document({'state': {'x': 1.0}}) == {'x': 1.0}


def test_a_store_really_called_state_is_left_alone():
    """Among other stores, `state` is a store like any other."""
    document = {'state': {'x': 1.0}, 'medium': {'glucose': 2.0}}
    assert unwrap_document(document) == document


def test_graph_dict_to_json_accepts_a_bare_graph_dict():
    """The renderer-facing contract works without re-walking the document."""
    graph_dict = {
        'process_nodes': [{'name': 'p', 'path': ('p',)}],
        'state_nodes': [{'name': 's', 'path': ('s',), 'value': 1.0}],
        'place_edges': [],
        'input_edges': [{'edge_path': ('p',), 'target_path': ('s',),
                         'port': 'x', 'type': 'inputs'}],
        'output_edges': [],
    }
    graph = graph_dict_to_json(graph_dict, title='bare')
    assert graph['meta']['counts'] == {
        'processes': 1, 'steps': 0, 'stores': 1, 'wires': 1}


def test_big_arrays_are_summarized_not_embedded():
    field = [[float(i % 3) for i in range(60)] for _ in range(60)]
    pruned = _prune({'field': field}, 64)
    assert SUMMARY_KEY in pruned['field']
    assert '60×60' in pruned['field'][SUMMARY_KEY]
    assert 'non-zero' in pruned['field'][SUMMARY_KEY]


def test_small_arrays_are_kept_whole():
    assert _prune({'v': [1.0, 2.0, 3.0]}, 64) == {'v': [1.0, 2.0, 3.0]}


def test_long_strings_are_truncated_with_their_length():
    """An SBML model in a config is most of a document's bytes."""
    pruned = _prune({'model': 'x' * 5000}, 64, max_chars=100)
    assert '5,000 characters' in pruned['model'][SUMMARY_KEY]


def test_the_page_is_self_contained():
    html = render_html(to_graph_json(NESTED), document=NESTED, title='t')
    assert html.lstrip().startswith('<!DOCTYPE html>')
    assert '__PAYLOAD__' not in html
    assert '/*__VIEWER_JS__*/' not in html and '/*__VIEWER_CSS__*/' not in html
    # one optional CDN script for layout, and nothing else fetched
    assert html.count('https://') == 1


def test_the_payload_parses_as_json():
    html = render_html(to_graph_json(NESTED), document=NESTED)
    body = html.split('<script id="payload" type="application/json">')[1]
    payload = json.loads(body.split('</script>')[0])
    assert payload['graph']['nodes']
    assert payload['document']['environment']['glucose'] == 12.0


def test_a_closing_tag_in_the_data_cannot_break_out_of_the_script():
    html = render_html(to_graph_json(NESTED), document={'note': '</script><b>'})
    assert '</script><b>' not in html


def test_a_big_document_makes_a_small_page():
    """The summaries are what keep this usable on a spatial model."""
    document = dict(NESTED)
    document['field'] = [[0.0] * 121 for _ in range(121)]
    html = render_html(to_graph_json(document), document=document)
    assert len(html) < 300_000


def test_plot_interactive_writes_a_file(tmp_path):
    out = tmp_path / 'model.html'
    figure = plot_interactive(NESTED, out=out, title='model')
    assert out.exists()
    assert figure.path == str(out)
    assert '<iframe' in figure._repr_html_()


def test_the_interactive_backend_does_not_need_graphviz():
    """Importing it must not pull Graphviz in, directly or by side effect."""
    for name in list(sys.modules):
        if name.startswith('bigraph_viz.interactive'):
            del sys.modules[name]
    had_graphviz = sys.modules.pop('graphviz', None)
    sys.modules['graphviz'] = None  # any import of it now raises
    try:
        import importlib

        importlib.import_module('bigraph_viz.interactive')
    finally:
        if had_graphviz is not None:
            sys.modules['graphviz'] = had_graphviz
        else:
            sys.modules.pop('graphviz', None)


@pytest.mark.parametrize('name', ['viewer.html', 'viewer.css', 'viewer.js'])
def test_the_assets_ship_with_the_package(name):
    from bigraph_viz.interactive.render import ASSETS

    assert (ASSETS / name).is_file()
