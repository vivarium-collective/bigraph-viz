"""Graph JSON — the renderer-independent description of a bigraph.

``generate_graph_dict`` already produces the hard part: the place graph
(``place_edges``), the link graph (``input_edges`` / ``output_edges``) and the
node lists. This module flattens that into a small, self-describing JSON
document that any renderer can consume — the Graphviz backend, the interactive
HTML viewer, or anything written later.

The shape is deliberately boring::

    {
      "nodes": [
        {"id": "cell_0/species", "name": "species", "kind": "store",
         "parent": "cell_0", "path": ["cell_0", "species"],
         "typeName": "map[float]", "summary": "12 keys"}
      ],
      "edges": [
        {"source": "cell_0/ode", "target": "cell_0/species",
         "direction": "write", "port": "species"}
      ],
      "meta": {"title": "...", "counts": {...}}
    }

``parent`` carries the place graph, so a renderer that understands nesting can
draw containment instead of flattening everything into one plane.
"""

from __future__ import annotations

PROCESS_KINDS = ("process", "step")

# Values larger than this are summarized rather than carried into the JSON.
MAX_INLINE_ITEMS = 24


def _id(path) -> str:
    """A stable node id from a path tuple."""
    return "/".join(str(p) for p in path) if path else "<root>"


def _summarize(value, *, max_items: int = MAX_INLINE_ITEMS):
    """A short, human-readable stand-in for a value too big to inline.

    Big numeric arrays are the normal case in spatial models — a 121x121
    field is 14,641 numbers that no one will read. Describe it instead.
    """
    if value is None:
        return None
    # numpy without importing it: duck-type on shape/dtype.
    shape = getattr(value, "shape", None)
    if shape is not None and getattr(value, "dtype", None) is not None:
        try:
            nonzero = int((value != 0).sum())
            return (
                f"array {'×'.join(str(d) for d in shape)} ({value.dtype}), "
                f"{nonzero} non-zero"
            )
        except Exception:
            return f"array {'×'.join(str(d) for d in shape)}"
    if isinstance(value, (list, tuple)):
        if len(value) > max_items:
            return f"list of {len(value)}"
        return list(value)
    if isinstance(value, dict):
        if len(value) > max_items:
            return f"{len(value)} keys"
        return {str(k): _summarize(v, max_items=max_items) for k, v in value.items()}
    if isinstance(value, str) and len(value) > 200:
        return value[:200] + f"… ({len(value)} chars)"
    if isinstance(value, (int, float, bool)):
        return value
    return str(value)


def _node_record(entry, kind):
    path = tuple(entry.get("path") or ())
    record = {
        "id": _id(path),
        "name": entry.get("name") or (path[-1] if path else "<root>"),
        "kind": kind,
        "path": list(path),
        "parent": _id(path[:-1]) if len(path) > 1 else None,
    }
    type_name = entry.get("type")
    if type_name:
        record["typeName"] = type_name if isinstance(type_name, str) else str(type_name)
    if kind in PROCESS_KINDS:
        for key in ("address", "interval"):
            if entry.get(key) is not None:
                record[key] = entry[key]
    else:
        summary = _summarize(entry.get("value"))
        if summary is not None:
            record["summary"] = summary
    return record


#: Keys that mark a dict as a saved composite rather than a bare document.
COMPOSITE_KEYS = frozenset(
    {"schema", "composition", "global_time_precision", "bridge", "interface"})


def unwrap_document(document):
    """Return the bigraph inside a saved composite.

    A document written out by ``Composite.save`` is ``{'state': …,
    'schema': …}``, and compose-api returns ``{'state': …}`` alone. Drawing
    either as given puts the whole model inside one box called "state".

    The wrapper is recognized only when ``state`` is the sole key or sits
    beside another composite key, so a model with a store genuinely named
    ``state`` among others is left alone.
    """
    if not isinstance(document, dict) or not isinstance(document.get("state"), dict):
        return document
    if len(document) == 1 or COMPOSITE_KEYS & set(document):
        return document["state"]
    return document


def _at_path(state, path):
    """The document value at a path, or None."""
    node = state
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    return node


def _enrich_from_state(nodes, state):
    """Attach address, interval and the process/step distinction.

    ``generate_graph_dict`` records a process as name/path only; what kind of
    edge it is, and what it runs, are in the document.
    """
    if not isinstance(state, dict):
        return
    for record in nodes.values():
        if record["kind"] not in PROCESS_KINDS:
            continue
        value = _at_path(state, record["path"])
        if not isinstance(value, dict):
            continue
        if value.get("_type") == "step":
            record["kind"] = "step"
        for key in ("address", "interval"):
            if value.get(key) is not None:
                record[key] = value[key]


def _prune_unwired(nodes, edges):
    """Drop leaf stores nothing wires to, repeatedly.

    A container whose children all disappear becomes a leaf itself, so this
    runs to a fixed point. Processes and steps are always kept, however they
    are wired — an unwired process is a fact worth seeing.
    """
    wired = set()
    for edge in edges:
        wired.add(edge["source"])
        wired.add(edge["target"])

    kept = dict(nodes)
    removed = 0
    while True:
        parents = {n["parent"] for n in kept.values() if n["parent"]}
        doomed = [
            node_id for node_id, node in kept.items()
            if node["kind"] == "store"
            and node_id not in wired
            and node_id not in parents
        ]
        if not doomed:
            return kept, removed
        for node_id in doomed:
            del kept[node_id]
        removed += len(doomed)


def graph_dict_to_json(graph_dict, state=None, *, title=None, prune_unwired=True):
    """Convert a ``generate_graph_dict`` result into graph JSON.

    Parameters
    ----------
    graph_dict : dict
        The result of ``core.generate_graph_dict(schema, state, ())`` — with
        ``state_nodes``, ``process_nodes``, ``place_edges``, ``input_edges``,
        ``output_edges`` and ``bidirectional_edges``.
    state : dict, optional
        The document, used to recover each process's address, interval and
        whether it is a step.
    title : str, optional
        Shown in the viewer's header.
    prune_unwired : bool
        Drop leaf stores that nothing wires to. A document holds every scalar
        in the model; a wiring diagram wants the ones that are wired. The
        count of what was dropped is reported in ``meta['hidden']``.
    """
    nodes = {}

    for entry in graph_dict.get("process_nodes", []) or []:
        # generate_graph_dict does not distinguish a step from a process;
        # _enrich_from_state does, from the document.
        record = _node_record(entry, entry.get("kind") or "process")
        nodes[record["id"]] = record

    for entry in graph_dict.get("state_nodes", []) or []:
        record = _node_record(entry, "store")
        # A path can appear in both lists; the process record wins.
        nodes.setdefault(record["id"], record)

    # The place graph. generate_graph_dict records it as parent/child pairs,
    # which is more reliable than slicing paths, because a store can be
    # introduced by a wire that points inside it.
    for edge in graph_dict.get("place_edges", []) or []:
        parent, child = _id(tuple(edge["parent"])), _id(tuple(edge["child"]))
        if child in nodes and parent in nodes:
            nodes[child]["parent"] = parent

    # Drop parents that were never emitted as nodes, so no edge dangles.
    for record in nodes.values():
        if record["parent"] is not None and record["parent"] not in nodes:
            record["parent"] = None

    edges = []
    # A port that both reads and writes the same store is merged by
    # generate_graph_dict into one bidirectional edge — the ordinary case for a
    # process that integrates a variable it also observes.
    for key, direction in (
        ("input_edges", "read"),
        ("output_edges", "write"),
        ("bidirectional_edges", "both"),
    ):
        for edge in graph_dict.get(key, []) or []:
            source, target = _id(tuple(edge["edge_path"])), _id(tuple(edge["target_path"]))
            if source not in nodes or target not in nodes:
                continue
            port = edge.get("port") or ""
            edges.append({
                "source": source,
                "target": target,
                "direction": direction,
                "port": port.replace("bridge_", "", 1) if port.startswith("bridge_") else port,
                **({"bridge": True} if str(edge.get("type", "")).startswith("bridge_") else {}),
            })
    # The edge lists carry no address, interval or process/step distinction;
    # those live in the document.
    _enrich_from_state(nodes, state)

    disconnected = []
    for key, direction in (
        ("disconnected_input_edges", "read"),
        ("disconnected_output_edges", "write"),
    ):
        for edge in graph_dict.get(key, []) or []:
            source = _id(tuple(edge["edge_path"]))
            if source in nodes:
                disconnected.append(
                    {"node": source, "port": edge.get("port", ""), "direction": direction})

    hidden = 0
    if prune_unwired:
        nodes, hidden = _prune_unwired(nodes, edges)
        edges = [e for e in edges if e["source"] in nodes and e["target"] in nodes]

    node_list = list(nodes.values())
    counts = {
        "processes": sum(1 for n in node_list if n["kind"] == "process"),
        "steps": sum(1 for n in node_list if n["kind"] == "step"),
        "stores": sum(1 for n in node_list if n["kind"] == "store"),
        "wires": len(edges),
    }
    return {
        "nodes": node_list,
        "edges": edges,
        "disconnected": disconnected,
        "meta": {"title": title, "counts": counts, "hidden": hidden},
    }


def to_graph_json(state, schema=None, core=None, *, title=None, prune_unwired=True):
    """Build graph JSON straight from a document.

    This is the one call a renderer needs. It requires ``process_bigraph``
    (a pure-Python dependency) but no system packages and no Graphviz.
    """
    if core is None:
        from process_bigraph import allocate_core

        from bigraph_viz import register_types

        core = register_types(allocate_core())
    state = unwrap_document(state)
    schema = schema or {}
    # Realize fills in the schema from registered types where it can. A
    # document naming addresses this installation does not have still draws —
    # the structure is all the diagram needs.
    try:
        schema, state, _ = core.realize(schema, state)
    except Exception:
        pass
    graph_dict = core.call_method("generate_graph_dict", schema, state, ())
    return graph_dict_to_json(
        graph_dict, state, title=title, prune_unwired=prune_unwired)
