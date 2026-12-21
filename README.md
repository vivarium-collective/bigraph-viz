# Bigraph-viz

[![PyPI](https://img.shields.io/pypi/v/bigraph-viz.svg)](https://pypi.org/project/bigraph-viz/)
[![GitHub Pages](https://img.shields.io/badge/GitHub%20Pages-Tutorial-brightgreen)](https://vivarium-collective.github.io/bigraph-viz/notebooks/basics.html)

**Bigraph-viz** is an easy-to-use plotting tool for compositional bigraph schema, built on top of Graphviz. 

<p align="center">
    <img src="https://github.com/vivarium-collective/bigraph-viz/blob/main/doc/_static/cell_structure_function.png?raw=true" width="600" alt="Bigraph-viz example">
</p>

## Compositional Schemas and Milner Bigraphs

Compositional Bigraph Schemas (CBS) are based on a mathematical formalism introduced by 
<a href="https://www.google.com/search?q=the+space+and+motion+of+communicating+agents+by+robin+milner" target="_blank">Robin Milner in 2009</a>
, and used in Vivarium. 
Bigraphs consist of networks with embeddable nodes that can be placed *within* other nodes and dynamically restructured.
CBS reimagines the bigraph concept. Variables are contained within Stores (the circles in the figure), which can be embedded
in a hierarchy, as shown by the dark edges. Instead of Milner's hyperedges, CBS employs Processes (the rectangles) which 
connect via wires (dashed edges) to shared variables within the Stores. Processes and Stores form a type of bipartite graph, 
as illustrated by the dashed edges.

In Vivarium, the CBS is used to structure a modular multiscale simulation. Bigraph-viz is part of an effort to
standardize this structure, so that it can be used as an exchange format for multiscale simulations.

## Getting Started

### Installation

```console
pip install bigraph-viz
```

That is everything the **interactive backend** needs — no system packages.

### Two backends

| | needs | best for |
|---|---|---|
| `interactive.plot_interactive` | nothing beyond pip | looking at a model, including one too big to read; notebooks; sharing a page |
| `plot_bigraph` (Graphviz) | the `graphviz` extra **and** the Graphviz system binaries | a publication-quality static SVG or PDF |

The `graphviz` package on PyPI is a thin wrapper around the `dot` executable,
which is a separate system install. That is why it is an extra rather than a
hard dependency: it cannot be satisfied by pip alone, and it cannot work at
all in browser Python (Pyodide, JupyterLite) where there is no subprocess.

For the Graphviz backend, install both halves:

```console
pip install 'bigraph-viz[graphviz]'
```

| | |
|---|---|
| Ubuntu/Debian | `sudo apt-get install -y graphviz` |
| macOS | `brew install graphviz` |
| conda | `conda install graphviz` |
| Windows | the [installer](https://graphviz.org/download/), with the `bin` directory on your `PATH` |

### The interactive viewer

```python
from bigraph_viz.interactive import plot_interactive

plot_interactive(document)                     # inline in a notebook
plot_interactive(document, out='model.html')   # a page to open or share
```

The page draws the **place graph as containment** — a store nested in a store
is drawn inside it — and the **link graph as wires** between what those boxes
hold, which is the structure the formalism describes. Layout is ELK's layered
algorithm, the same family as Graphviz `dot`, run in the browser; with no
network it falls back to a built-in layout rather than showing nothing.

Alongside the diagram is the document itself, with large arrays and embedded
model source (SBML and the like) reduced to one-line summaries — which is what
keeps a page over a spatial model to a few hundred kilobytes rather than the
document's several megabytes. The page also accepts a `.pbg` dropped onto it,
so one copy serves any document.

Two defaults worth knowing: repeated units (sixteen copies of a cell) collapse
to one node with a `×16` badge, and leaf stores that nothing wires to are
hidden. Both are reported in the header and switchable.

For a renderer of your own, `to_graph_json(document)` returns the whole
structure — nodes with their nesting, and wires with direction and port — as
plain JSON, built from the same `generate_graph_dict` the Graphviz backend
uses.

<!-- BEGIN NOTEBOOKS -->
## Notebooks

All notebooks are tested in CI and published as HTML to GitHub Pages: **[Browse all notebooks](https://vivarium-collective.github.io/bigraph-viz/notebooks/)**

| Notebook                                                                                            | Description                                                |
|-----------------------------------------------------------------------------------------------------|------------------------------------------------------------|
| [Basics](https://vivarium-collective.github.io/bigraph-viz/notebooks/basics.html)                   | Tutorial covering stores, processes, wires, and composites |
| [Basics2](https://vivarium-collective.github.io/bigraph-viz/notebooks/basics2.html)                 | Extended basics with cell structure example                |
| [Basics Pres](https://vivarium-collective.github.io/bigraph-viz/notebooks/basics_pres.html)         | Presentation-style examples                                |
| [Bigraph Example](https://vivarium-collective.github.io/bigraph-viz/notebooks/bigraph_example.html) | Transcription/translation and multicellular models         |
| [Cell Atlas](https://vivarium-collective.github.io/bigraph-viz/notebooks/cell_atlas.html)           | Kidney glomerulus model                                    |
| [Ecoli](https://vivarium-collective.github.io/bigraph-viz/notebooks/ecoli.html)                     | Whole-cell E. coli wiring diagram                          |
| [Ecoli hybrid](https://vivarium-collective.github.io/bigraph-viz/notebooks/ecoli2.html)            | E. coli hybrid framework                                   |
| [Format](https://vivarium-collective.github.io/bigraph-viz/notebooks/format.html)                   | Styling options for bigraph figures                        |
| [Gut Microbiome](https://vivarium-collective.github.io/bigraph-viz/notebooks/gut_microbiome.html)   | Multi-region gut model with cdFBA-CRM                      |
| [Ccb](https://github.com/vivarium-collective/bigraph-viz/blob/main/notebooks/ccb.ipynb)             | CCB model *(source only)*                                  |
<!-- END NOTEBOOKS -->

## License

Bigraph-viz is open-source software released under the [Apache 2 License](https://github.com/vivarium-collective/bigraph-viz/blob/main/LICENSE).
