/* Interactive bigraph viewer.
 *
 * Consumes graph JSON: {nodes:[{id,name,kind,parent,...}], edges:[...]}.
 * Nesting comes from `parent`, so the place graph is drawn as containment and
 * the link graph as wires between the contained nodes — Milner's two
 * structures, rather than one flattened plane.
 *
 * Layout is ELK's layered algorithm (the same family as Graphviz dot) loaded
 * from a CDN, with a built-in layered fallback so the page still works with no
 * network. Node positions come from the layout; wires are drawn here as curves
 * between node borders.
 */
(function () {
  'use strict';

  var ELK_SRC = 'https://cdn.jsdelivr.net/npm/elkjs@0.9.3/lib/elk.bundled.js';
  var PROCESS_KEYS = {
    _type: 1, config: 1, address: 1, interval: 1, inputs: 1, outputs: 1,
    instance: 1, bridge: 1, _inputs: 1, _outputs: 1
  };

  var $ = function (id) { return document.getElementById(id); };
  var svg = $('svg');
  var NS = 'http://www.w3.org/2000/svg';

  var state = {
    graph: null, doc: null, view: null, nodes: [], edges: [],
    tx: 0, ty: 0, scale: 1, fitScale: 1, elk: null, elkFailed: false, highlight: ''
  };

  /* ---------------------------------------------------------------- utils */

  function el(name, attrs, parent) {
    var node = document.createElementNS(NS, name);
    for (var k in attrs) if (attrs[k] !== undefined && attrs[k] !== null) {
      node.setAttribute(k, attrs[k]);
    }
    if (parent) parent.appendChild(node);
    return node;
  }

  function textWidth(s, size) { return String(s).length * size * 0.56; }

  function escapeHtml(s) {
    return String(s).replace(/[&<>"]/g, function (c) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c];
    });
  }

  function status(message) {
    var box = $('status');
    if (!message) { box.hidden = true; return; }
    box.hidden = false;
    box.textContent = message;
  }

  /* ------------------------------------------- document -> graph JSON (JS)
   * The Python side builds graph JSON from generate_graph_dict, which has the
   * type system to hand. A file dropped into the browser has no type system,
   * so read the structure directly. Both produce the same shape.
   */

  function isProcess(value) {
    if (!value || typeof value !== 'object' || Array.isArray(value)) return false;
    var t = value._type;
    if (t === 'process' || t === 'step' || t === 'edge') return true;
    return typeof value.address === 'string' &&
      (value.inputs !== undefined || value.outputs !== undefined);
  }

  function resolvePath(base, wire) {
    var parts = typeof wire === 'string' ? [wire] : (wire || []);
    var out = base.slice();
    for (var i = 0; i < parts.length; i++) {
      var token = parts[i];
      if (token === '..') out.pop();
      else if (typeof token === 'string' || typeof token === 'number') out.push(String(token));
    }
    return out;
  }

  function summarize(value) {
    if (value === null || value === undefined) return null;
    if (Array.isArray(value)) {
      var flat = value, dims = [value.length], probe = value[0];
      while (Array.isArray(probe)) { dims.push(probe.length); probe = probe[0]; }
      if (dims.reduce(function (a, b) { return a * b; }, 1) > 24) {
        return 'array ' + dims.join('×');
      }
      return flat;
    }
    if (typeof value === 'object') {
      var keys = Object.keys(value);
      return keys.length > 24 ? keys.length + ' keys' : value;
    }
    return value;
  }

  var COMPOSITE_KEYS = ['schema', 'composition', 'global_time_precision',
    'bridge', 'interface'];

  /* A document saved by Composite.save is {state: …, schema: …}, and
   * compose-api returns {state: …} alone; drawing either as given puts the
   * whole model in one box called "state". Recognised only when `state` is
   * the sole key or sits beside another composite key, so a model with a
   * store really named `state` among others is left alone. */
  function unwrapDocument(doc) {
    if (!doc || typeof doc !== 'object' || !doc.state ||
      typeof doc.state !== 'object' || Array.isArray(doc.state)) return doc;
    if (Object.keys(doc).length === 1 ||
      COMPOSITE_KEYS.some(function (k) { return k in doc; })) return doc.state;
    return doc;
  }

  function parseDocument(doc) {
    var root = unwrapDocument(doc);
    var nodes = {}, edges = [], order = [];

    function add(path, kind, extra) {
      var id = path.join('/');
      if (!nodes[id]) {
        nodes[id] = {
          id: id, name: path[path.length - 1], kind: kind, path: path,
          parent: path.length > 1 ? path.slice(0, -1).join('/') : null
        };
        order.push(id);
      } else if (kind !== 'store' && nodes[id].kind === 'store') {
        nodes[id].kind = kind;
      }
      if (extra) for (var k in extra) {
        if (extra[k] !== undefined && extra[k] !== null) nodes[id][k] = extra[k];
      }
      return nodes[id];
    }

    function walk(obj, path) {
      if (!obj || typeof obj !== 'object' || Array.isArray(obj)) return;
      Object.keys(obj).forEach(function (key) {
        if (key.charAt(0) === '_' && key !== '_type') return;
        var value = obj[key];
        var here = path.concat([key]);
        if (isProcess(value)) {
          add(here, value._type === 'step' ? 'step' : 'process', {
            address: value.address, interval: value.interval,
            typeName: value._type
          });
          ['inputs', 'outputs'].forEach(function (side) {
            var wires = value[side];
            if (!wires || typeof wires !== 'object') return;
            Object.keys(wires).forEach(function (port) {
              var wire = wires[port];
              if (!wire || (typeof wire !== 'string' && !Array.isArray(wire))) return;
              var target = resolvePath(path, wire);
              if (!target.length) return;
              // A wire pointing inside a store introduces that store.
              for (var i = 1; i <= target.length; i++) {
                add(target.slice(0, i), 'store');
              }
              edges.push({
                source: here.join('/'), target: target.join('/'),
                direction: side === 'inputs' ? 'read' : 'write', port: port
              });
            });
          });
        } else if (value && typeof value === 'object' && !Array.isArray(value)) {
          add(here, 'store', { summary: summarize(value) });
          walk(value, here);
        } else {
          add(here, 'store', { summary: summarize(value) });
        }
      });
    }

    walk(root, []);

    // Merge a port that both reads and writes the same store, matching what
    // generate_graph_dict does on the Python side.
    var byKey = {};
    edges.forEach(function (e) {
      var k = e.source + '\u0000' + e.target + '\u0000' + e.port;
      if (byKey[k] && byKey[k].direction !== e.direction) byKey[k].direction = 'both';
      else if (!byKey[k]) byKey[k] = e;
    });
    edges = Object.keys(byKey).map(function (k) { return byKey[k]; });

    // Drop parents never emitted, so nothing dangles.
    order.forEach(function (id) {
      var n = nodes[id];
      if (n.parent && !nodes[n.parent]) n.parent = null;
    });
    var list = order.map(function (id) { return nodes[id]; });
    var valid = {};
    list.forEach(function (n) { valid[n.id] = 1; });
    edges = edges.filter(function (e) { return valid[e.source] && valid[e.target]; });

    return {
      nodes: list, edges: edges,
      meta: {
        counts: {
          processes: list.filter(function (n) { return n.kind === 'process'; }).length,
          steps: list.filter(function (n) { return n.kind === 'step'; }).length,
          stores: list.filter(function (n) { return n.kind === 'store'; }).length,
          wires: edges.length
        }
      }
    };
  }

  /* ------------------------------------------------------- repeat grouping
   * A tissue of 16 identical cells is 16 copies of one sub-bigraph. Collapsing
   * them to one node with a count makes the structure legible; the full graph
   * is one toggle away.
   */

  var REPEAT = /^(.*?)(?:[_-]?)(\d{1,4})$/;

  function groupRepeats(graph) {
    var key = {}, members = {};
    graph.nodes.forEach(function (n) {
      var m = REPEAT.exec(n.name);
      if (!m || !m[1]) { return; }
      var stem = n.parent ? n.parent + '/' + m[1] : m[1];
      (members[stem] = members[stem] || []).push(n);
    });
    var collapse = {};
    Object.keys(members).forEach(function (stem) {
      var group = members[stem];
      if (group.length < 3) return;
      var keep = group.slice().sort(function (a, b) {
        return a.id.localeCompare(b.id);
      })[0];
      group.forEach(function (n) { if (n !== keep) collapse[n.id] = keep.id; });
      keep.repeat = group.length;
    });
    if (!Object.keys(collapse).length) return graph;

    var remap = function (id) {
      var seen = 0;
      while (collapse[id] && seen++ < 8) id = collapse[id];
      return id;
    };

    /* A collapsed copy takes its whole subtree with it — the kept copy's own
     * children already stand for them. Reparenting instead would stack
     * sixteen identical children under one node. */
    var byId = {};
    graph.nodes.forEach(function (n) { byId[n.id] = n; });
    var dropped = {};
    graph.nodes.forEach(function (n) {
      var up = n, hops = 0;
      while (up && hops++ < 64) {
        if (collapse[up.id]) { dropped[n.id] = 1; return; }
        up = up.parent ? byId[up.parent] : null;
      }
    });
    Object.keys(collapse).forEach(function (id) { dropped[id] = 1; });

    var nodes = graph.nodes.filter(function (n) { return !dropped[n.id]; })
      .map(function (n) {
        var copy = Object.assign({}, n);
        if (copy.parent) copy.parent = remap(copy.parent);
        if (copy.parent === copy.id) copy.parent = null;
        return copy;
      });
    var present = {};
    nodes.forEach(function (n) { present[n.id] = 1; });
    nodes.forEach(function (n) { if (n.parent && !present[n.parent]) n.parent = null; });

    var reach = function (id) {
      /* An edge touching a dropped descendant is re-pointed at the nearest
       * surviving ancestor, so a wire into a collapsed cell still shows. */
      var up = byId[id], hops = 0;
      while (up && hops++ < 64) {
        var mapped = remap(up.id);
        if (present[mapped]) return mapped;
        up = up.parent ? byId[up.parent] : null;
      }
      return null;
    };
    var seen = {}, edges = [];
    graph.edges.forEach(function (e) {
      var s = reach(e.source), t = reach(e.target);
      if (!s || !t || s === t) return;
      var k = s + '\u0000' + t + '\u0000' + e.direction + '\u0000' + (e.port || '');
      if (seen[k]) return;
      seen[k] = 1;
      edges.push(Object.assign({}, e, { source: s, target: t }));
    });
    return { nodes: nodes, edges: edges, meta: graph.meta };
  }

  /* ------------------------------------------------------------- measuring */

  function measure(node) {
    var label = node.name + (node.repeat ? ' ×' + node.repeat : '');
    var sub = node.kind === 'store'
      ? (typeof node.summary === 'string' ? node.summary : '')
      : shortAddress(node.address);
    var w = Math.max(textWidth(label, 11.5), textWidth(sub, 9.5)) + 22;
    return {
      width: Math.max(92, Math.min(240, w)),
      height: sub ? 44 : 32,
      label: label, sub: sub
    };
  }

  function shortAddress(address) {
    if (!address) return '';
    var a = String(address).replace(/^local:/, '');
    var parts = a.split('.');
    return parts[parts.length - 1];
  }

  /* ---------------------------------------------------------------- layout */

  function buildTree(nodes) {
    var byId = {}, roots = [];
    nodes.forEach(function (n) {
      byId[n.id] = { node: n, children: [], box: measure(n) };
    });
    nodes.forEach(function (n) {
      var entry = byId[n.id];
      if (n.parent && byId[n.parent]) byId[n.parent].children.push(entry);
      else roots.push(entry);
    });
    return { byId: byId, roots: roots };
  }

  function elkNode(entry) {
    var out = { id: entry.node.id };
    if (entry.children.length) {
      out.children = entry.children.map(elkNode);
      out.layoutOptions = {
        'elk.padding': '[top=26,left=14,bottom=14,right=14]',
        'elk.spacing.nodeNode': '16'
      };
    } else {
      out.width = entry.box.width;
      out.height = entry.box.height;
    }
    return out;
  }

  function layoutWithElk(graph, tree) {
    var rect = svg.getBoundingClientRect();
    var aspect = Math.max(1.1, Math.min(3.2, (rect.width || 900) / (rect.height || 560)));
    var request = {
      id: 'root',
      layoutOptions: {
        'elk.algorithm': 'layered',
        'elk.direction': 'RIGHT',
        'elk.hierarchyHandling': 'INCLUDE_CHILDREN',
        'elk.layered.spacing.nodeNodeBetweenLayers': '58',
        'elk.spacing.nodeNode': '20',
        'elk.layered.considerModelOrder.strategy': 'NODES_AND_EDGES',
        'elk.layered.nodePlacement.strategy': 'BRANDES_KOEPF',
        'elk.separateConnectedComponents': 'true',
        'elk.spacing.componentComponent': '34',
        'elk.aspectRatio': String(aspect)
      },
      children: tree.roots.map(elkNode),
      edges: graph.edges.map(function (e, i) {
        return { id: 'e' + i, sources: [e.source], targets: [e.target] };
      })
    };
    return state.elk.layout(request).then(function (result) {
      var placed = {};
      (function walk(parent, ox, oy) {
        (parent.children || []).forEach(function (child) {
          var x = ox + (child.x || 0), y = oy + (child.y || 0);
          placed[child.id] = {
            x: x, y: y,
            width: child.width || 0, height: child.height || 0
          };
          walk(child, x, y);
        });
      })(result, 0, 0);
      return placed;
    });
  }

  /* Fallback: a bipartite layered layout, processes in one column and stores
   * in the next, ordered by barycentre. Containers are drawn as boxes around
   * whatever their children ended up as. */
  function layoutFallback(graph, tree) {
    var placed = {};
    var leaves = graph.nodes.filter(function (n) {
      return !tree.byId[n.id].children.length;
    });
    var cols = { process: 0, step: 0, store: 1 };
    var columns = [[], []];
    leaves.forEach(function (n) { columns[cols[n.kind] || 1].push(n); });

    var index = {};
    columns.forEach(function (col, ci) {
      col.forEach(function (n, i) { index[n.id] = i; });
    });
    for (var pass = 0; pass < 6; pass++) {
      columns.forEach(function (col, ci) {
        var other = ci === 0 ? 1 : 0;
        col.forEach(function (n) {
          var acc = [], seen = index[n.id];
          graph.edges.forEach(function (e) {
            var mate = e.source === n.id ? e.target : (e.target === n.id ? e.source : null);
            if (mate !== null && index[mate] !== undefined &&
              columns[other].some(function (m) { return m.id === mate; })) {
              acc.push(index[mate]);
            }
          });
          n._bary = acc.length
            ? acc.reduce(function (a, b) { return a + b; }, 0) / acc.length
            : seen;
        });
        col.sort(function (a, b) { return a._bary - b._bary; });
        col.forEach(function (n, i) { index[n.id] = i; });
      });
    }

    var x = [40, 360], y = [20, 20];
    columns.forEach(function (col, ci) {
      col.forEach(function (n) {
        var box = tree.byId[n.id].box;
        placed[n.id] = { x: x[ci], y: y[ci], width: box.width, height: box.height };
        y[ci] += box.height + 14;
      });
    });

    // Containers wrap their placed descendants.
    function wrap(entry) {
      if (!entry.children.length) return placed[entry.node.id];
      var boxes = entry.children.map(wrap).filter(Boolean);
      if (!boxes.length) return null;
      var x0 = Math.min.apply(null, boxes.map(function (b) { return b.x; })) - 14;
      var y0 = Math.min.apply(null, boxes.map(function (b) { return b.y; })) - 26;
      var x1 = Math.max.apply(null, boxes.map(function (b) { return b.x + b.width; })) + 14;
      var y1 = Math.max.apply(null, boxes.map(function (b) { return b.y + b.height; })) + 14;
      return (placed[entry.node.id] = { x: x0, y: y0, width: x1 - x0, height: y1 - y0 });
    }
    tree.roots.forEach(wrap);
    return Promise.resolve(placed);
  }

  /* -------------------------------------------------------------- drawing */

  function anchor(box, toward) {
    var cx = box.x + box.width / 2, cy = box.y + box.height / 2;
    var dx = toward.x - cx, dy = toward.y - cy;
    if (!dx && !dy) return { x: cx, y: cy };
    var hw = box.width / 2, hh = box.height / 2;
    var sx = dx ? hw / Math.abs(dx) : Infinity;
    var sy = dy ? hh / Math.abs(dy) : Infinity;
    var s = Math.min(sx, sy);
    return { x: cx + dx * s, y: cy + dy * s };
  }

  function draw(graph, placed, tree) {
    while (svg.firstChild) svg.removeChild(svg.firstChild);
    var defs = el('defs', {}, svg);
    [['arrow-write', 'var(--wire-write)'],
     ['arrow-read', 'var(--wire-read)'],
     ['arrow-both', 'var(--wire-both)']].forEach(function (pair) {
      var m = el('marker', {
        id: pair[0], viewBox: '0 0 10 10', refX: 9, refY: 5,
        markerWidth: 6, markerHeight: 6, orient: 'auto-start-reverse'
      }, defs);
      el('path', { d: 'M 0 0 L 10 5 L 0 10 z', fill: pair[1] }, m);
    });

    var root = el('g', { id: 'view' }, svg);
    state.view = root;
    var gWires = el('g', { 'stroke-linecap': 'round', fill: 'none' }, root);
    var gNodes = el('g', {}, root);

    // Containers first, so leaves sit on top of their boxes.
    var entries = graph.nodes.map(function (n) { return tree.byId[n.id]; })
      .filter(function (e) { return placed[e.node.id]; });
    entries.sort(function (a, b) {
      return (b.children.length ? 0 : 1) - (a.children.length ? 0 : 1);
    });

    var showPorts = $('ports').checked;

    graph.edges.forEach(function (e) {
      var a = placed[e.source], b = placed[e.target];
      if (!a || !b) return;
      var ca = { x: a.x + a.width / 2, y: a.y + a.height / 2 };
      var cb = { x: b.x + b.width / 2, y: b.y + b.height / 2 };
      var p1 = anchor(a, cb), p2 = anchor(b, ca);
      var mx = (p1.x + p2.x) / 2;
      var d = 'M' + p1.x + ',' + p1.y + ' C' + mx + ',' + p1.y + ' ' +
        mx + ',' + p2.y + ' ' + p2.x + ',' + p2.y;
      var kind = e.direction === 'both' ? 'both'
        : (e.direction === 'write' ? 'write' : 'read');
      var path = el('path', {
        d: d,
        stroke: 'var(--wire-' + kind + ')',
        'stroke-width': kind === 'read' ? 1.2 : 1.5,
        'stroke-dasharray': kind === 'read' ? '4 3' : null,
        'marker-end': 'url(#arrow-' + kind + ')',
        'marker-start': kind === 'both' ? 'url(#arrow-both)' : null,
        'data-source': e.source, 'data-target': e.target
      }, gWires);
      path.classList.add('wire');
      if (e.bridge) path.setAttribute('stroke-dasharray', '1 3');
      if (showPorts && e.port) {
        var t = el('text', {
          class: 'plabel', x: mx, y: (p1.y + p2.y) / 2 - 3, 'text-anchor': 'middle'
        }, gWires);
        t.textContent = e.port;
      }
    });

    entries.forEach(function (entry) {
      var n = entry.node, box = placed[n.id], container = entry.children.length > 0;
      var g = el('g', { class: 'node', 'data-id': n.id }, gNodes);
      var colour = n.kind === 'store' ? 'store' : (n.kind === 'step' ? 'step' : 'process');

      if (container) {
        el('rect', {
          x: box.x, y: box.y, width: box.width, height: box.height, rx: 10,
          fill: 'var(--group)', stroke: 'var(--line)', 'stroke-width': 1
        }, g);
        var gl = el('text', { class: 'glabel', x: box.x + 11, y: box.y + 17 }, g);
        gl.textContent = n.name + (n.repeat ? ' ×' + n.repeat : '');
      } else {
        var shape = n.kind === 'store' ? 'ellipse' : 'rect';
        if (shape === 'ellipse') {
          el('ellipse', {
            cx: box.x + box.width / 2, cy: box.y + box.height / 2,
            rx: box.width / 2, ry: box.height / 2,
            fill: 'var(--store-fill)', stroke: 'var(--store)', 'stroke-width': 1.3
          }, g);
        } else {
          el('rect', {
            x: box.x, y: box.y, width: box.width, height: box.height,
            rx: n.kind === 'step' ? 3 : 7,
            fill: 'var(--' + colour + '-fill)', stroke: 'var(--' + colour + ')',
            'stroke-width': 1.4,
            'stroke-dasharray': n.kind === 'step' ? '5 3' : null
          }, g);
        }
        var cy = box.y + (entry.box.sub ? 17 : box.height / 2 + 4);
        var label = el('text', {
          class: 'nlabel', x: box.x + box.width / 2, y: cy, 'text-anchor': 'middle'
        }, g);
        label.textContent = entry.box.label;
        if (entry.box.sub) {
          var sub = el('text', {
            class: 'nsub', x: box.x + box.width / 2, y: box.y + 30,
            'text-anchor': 'middle'
          }, g);
          sub.textContent = entry.box.sub;
        }
      }
      g.addEventListener('mouseenter', function (ev) { showTip(n, ev); });
      g.addEventListener('mousemove', moveTip);
      g.addEventListener('mouseleave', hideTip);
    });

    fit();
    applyHighlight();
  }

  /* ---------------------------------------------------------- interaction */

  function transform() {
    if (state.view) {
      state.view.setAttribute('transform',
        'translate(' + state.tx + ',' + state.ty + ') scale(' + state.scale + ')');
    }
  }

  /* A bigraph is bipartite, so a layered pass gives two long columns and the
   * whole graph rarely fits a landscape window. Shrinking until it does makes
   * the labels unreadable, which defeats the point, so fit to the width and
   * keep the scale legible — a tall diagram is then scrolled, as it would be
   * on paper. `fit` pressed again on an already-fitted view zooms out to show
   * the whole thing. */
  var MIN_READABLE = 0.62;

  function fit(whole) {
    if (!state.view) return;
    var bbox;
    try { bbox = state.view.getBBox(); } catch (err) { return; }
    if (!bbox.width || !bbox.height) return;
    var rect = svg.getBoundingClientRect();
    var pad = 26;
    var byWidth = (rect.width - pad * 2) / bbox.width;
    var byBoth = Math.min(byWidth, (rect.height - pad * 2) / bbox.height);
    var scale = whole ? byBoth : Math.max(Math.min(byWidth, 2.4), Math.min(byBoth, MIN_READABLE));
    state.scale = Math.max(0.04, Math.min(2.4, scale));
    state.fitScale = state.scale;
    var tall = bbox.height * state.scale > rect.height - pad;
    state.tx = (rect.width - bbox.width * state.scale) / 2 - bbox.x * state.scale;
    state.ty = tall
      ? pad - bbox.y * state.scale
      : (rect.height - bbox.height * state.scale) / 2 - bbox.y * state.scale;
    transform();
  }

  (function enablePanZoom() {
    var dragging = false, lastX = 0, lastY = 0;
    svg.addEventListener('mousedown', function (e) {
      dragging = true; lastX = e.clientX; lastY = e.clientY;
      svg.classList.add('dragging');
    });
    window.addEventListener('mouseup', function () {
      dragging = false; svg.classList.remove('dragging');
    });
    window.addEventListener('mousemove', function (e) {
      if (!dragging) return;
      state.tx += e.clientX - lastX; state.ty += e.clientY - lastY;
      lastX = e.clientX; lastY = e.clientY;
      transform();
    });
    svg.addEventListener('wheel', function (e) {
      e.preventDefault();
      var rect = svg.getBoundingClientRect();
      var mx = e.clientX - rect.left, my = e.clientY - rect.top;
      var factor = Math.exp(-e.deltaY * 0.0014);
      var next = Math.max(0.05, Math.min(5, state.scale * factor));
      state.tx = mx - (mx - state.tx) * (next / state.scale);
      state.ty = my - (my - state.ty) * (next / state.scale);
      state.scale = next;
      transform();
    }, { passive: false });
  })();

  function showTip(node, ev) {
    var tip = $('tip');
    var rows = ['<b>' + escapeHtml(node.name) +
      (node.repeat ? ' ×' + node.repeat : '') + '</b>'];
    rows.push('<code>' + escapeHtml(node.path ? node.path.join('/') : node.id) + '</code>');
    if (node.address) rows.push('address <code>' + escapeHtml(node.address) + '</code>');
    if (node.interval !== undefined && node.interval !== null) {
      rows.push('interval <code>' + escapeHtml(node.interval) + '</code>');
    }
    if (node.typeName) rows.push('type <code>' + escapeHtml(node.typeName) + '</code>');
    if (typeof node.summary === 'string') {
      rows.push('<code>' + escapeHtml(node.summary) + '</code>');
    }
    var wires = state.edges.filter(function (e) {
      return e.source === node.id || e.target === node.id;
    });
    if (wires.length) {
      rows.push('<hr style="border:0;border-top:1px solid var(--line);margin:5px 0">');
      wires.slice(0, 10).forEach(function (e) {
        var other = e.source === node.id ? e.target : e.source;
        var arrow = e.direction === 'both' ? '↔'
          : (e.direction === 'write' ? '→' : '←');
        rows.push('<code>' + escapeHtml(e.port || '·') + '</code> ' + arrow + ' ' +
          escapeHtml(other));
      });
      if (wires.length > 10) rows.push('<i>+' + (wires.length - 10) + ' more</i>');
    }
    tip.innerHTML = rows.join('<br>');
    tip.hidden = false;
    moveTip(ev);
  }

  function moveTip(ev) {
    var tip = $('tip');
    if (tip.hidden) return;
    var rect = $('canvas').getBoundingClientRect();
    var x = ev.clientX - rect.left + 14, y = ev.clientY - rect.top + 14;
    if (x + tip.offsetWidth > rect.width) x = rect.width - tip.offsetWidth - 8;
    if (y + tip.offsetHeight > rect.height) y = y - tip.offsetHeight - 26;
    tip.style.left = x + 'px';
    tip.style.top = y + 'px';
  }

  function hideTip() { $('tip').hidden = true; }

  function applyHighlight() {
    var term = state.highlight.trim().toLowerCase();
    var nodes = svg.querySelectorAll('.node');
    for (var i = 0; i < nodes.length; i++) {
      var g = nodes[i], id = g.getAttribute('data-id') || '';
      var hit = term && id.toLowerCase().indexOf(term) !== -1;
      g.classList.toggle('hit', !!hit);
      g.classList.toggle('dim', !!term && !hit);
    }
    var wires = svg.querySelectorAll('.wire');
    for (var j = 0; j < wires.length; j++) {
      var w = wires[j];
      var touches = term && (
        (w.getAttribute('data-source') || '').toLowerCase().indexOf(term) !== -1 ||
        (w.getAttribute('data-target') || '').toLowerCase().indexOf(term) !== -1);
      w.classList.toggle('dim', !!term && !touches);
    }
  }

  /* ------------------------------------------------------------- the tree */

  function valueClass(v) {
    if (v === null) return 'null';
    if (typeof v === 'number') return 'n';
    if (typeof v === 'boolean') return 'b';
    return 's';
  }

  function arraySummary(value) {
    var dims = [], probe = value;
    while (Array.isArray(probe)) { dims.push(probe.length); probe = probe[0]; }
    var total = dims.reduce(function (a, b) { return a * b; }, 1);
    var min = Infinity, max = -Infinity, nonzero = 0, numeric = true;
    (function scan(v) {
      if (Array.isArray(v)) { v.forEach(scan); return; }
      if (typeof v !== 'number') { numeric = false; return; }
      if (v < min) min = v;
      if (v > max) max = v;
      if (v !== 0) nonzero++;
    })(value);
    var text = 'array ' + dims.join('×');
    if (numeric && total) {
      text += ', ' + (min === max ? String(round(min))
        : round(min) + ' … ' + round(max)) + ', ' + nonzero + ' non-zero';
    }
    return text;
  }

  function round(x) {
    if (!isFinite(x)) return String(x);
    if (x === 0) return '0';
    var a = Math.abs(x);
    if (a >= 1000 || a < 0.001) return x.toExponential(3);
    return String(Math.round(x * 1e4) / 1e4);
  }

  function buildTreeView(doc) {
    var host = $('tree');
    host.innerHTML = '';
    if (doc === null || doc === undefined) {
      host.innerHTML = '<div class="meta">no document — the diagram was ' +
        'built from graph JSON</div>';
      return;
    }
    var rows = [];

    function emit(key, value, depth, path, parentOpen) {
      var indent = '  '.repeat(depth);
      var row = document.createElement('div');
      row.className = 'row' + (parentOpen ? '' : ' hide');
      row.dataset.depth = depth;
      row.dataset.path = path;
      var big = Array.isArray(value) &&
        (value.length > 12 || Array.isArray(value[0]));
      var isObj = value && typeof value === 'object' && !big;

      if (isObj) {
        var entries = Array.isArray(value)
          ? value.map(function (v, i) { return [String(i), v]; })
          : Object.keys(value).map(function (k) { return [k, value[k]]; });
        var open = depth < 1;
        row.innerHTML = indent + '<span class="twist">' + (open ? '▾' : '▸') +
          '</span><span class="k">' + escapeHtml(key) + '</span>' +
          '<span class="meta"> ' + (Array.isArray(value) ? '[' + entries.length + ']'
            : '{' + entries.length + '}') + '</span>';
        rows.push(row);
        var twist = row.querySelector('.twist');
        twist.dataset.open = open ? '1' : '0';
        twist.dataset.path = path;
        entries.forEach(function (pair) {
          emit(pair[0], pair[1], depth + 1, path + '/' + pair[0], parentOpen && open);
        });
      } else {
        var shown = big ? arraySummary(value)
          : (typeof value === 'string'
            ? '"' + (value.length > 120 ? value.slice(0, 120) + '…' : value) + '"'
            : String(value));
        row.innerHTML = indent + '<span class="twist"> </span><span class="k">' +
          escapeHtml(key) + '</span>: <span class="' +
          (big ? 'meta' : valueClass(value)) + '">' + escapeHtml(shown) + '</span>';
        rows.push(row);
      }
    }

    Object.keys(doc).forEach(function (k) { emit(k, doc[k], 0, k, true); });
    rows.forEach(function (r) { host.appendChild(r); });

    host.addEventListener('click', function (ev) {
      var twist = ev.target.closest ? ev.target.closest('.twist') : null;
      if (!twist || !twist.dataset.path) return;
      var open = twist.dataset.open === '1';
      twist.dataset.open = open ? '0' : '1';
      twist.textContent = open ? '▸' : '▾';
      var prefix = twist.dataset.path + '/';
      var kids = host.querySelectorAll('.row');
      for (var i = 0; i < kids.length; i++) {
        var p = kids[i].dataset.path || '';
        if (p.indexOf(prefix) === 0) {
          if (open) kids[i].classList.add('hide');
          else if (p.slice(prefix.length).indexOf('/') === -1) {
            kids[i].classList.remove('hide');
          }
        }
      }
    });
  }

  function filterTree(term) {
    term = term.trim().toLowerCase();
    var rows = $('tree').querySelectorAll('.row');
    for (var i = 0; i < rows.length; i++) {
      var row = rows[i];
      if (!term) { row.classList.toggle('hide', Number(row.dataset.depth) > 0); continue; }
      var match = (row.dataset.path || '').toLowerCase().indexOf(term) !== -1 ||
        row.textContent.toLowerCase().indexOf(term) !== -1;
      row.classList.toggle('hide', !match);
    }
  }

  /* ------------------------------------------------------------ assembling */

  function render() {
    var graph = state.graph;
    if (!graph) return;
    var shown = $('group').checked ? groupRepeats(graph) : graph;
    state.nodes = shown.nodes;
    state.edges = shown.edges;
    var tree = buildTree(shown.nodes);
    var nested = $('layout').value === 'nested';

    var plan;
    if (nested && state.elk) plan = layoutWithElk(shown, tree);
    else plan = layoutFallback(shown, tree);

    plan.then(function (placed) {
      draw(shown, placed, tree);
      status(null);
    }).catch(function (err) {
      console.warn('layout failed, falling back', err);
      layoutFallback(shown, tree).then(function (placed) {
        draw(shown, placed, tree);
        status('laid out without ELK');
      });
    });

    var tally = { process: 0, step: 0, store: 0 };
    shown.nodes.forEach(function (n) { tally[n.kind] = (tally[n.kind] || 0) + 1; });
    var parts = [
      tally.process ? tally.process + ' processes' : '',
      tally.step ? tally.step + ' steps' : '',
      tally.store ? tally.store + ' stores' : '',
      shown.edges.length ? shown.edges.length + ' wires' : ''
    ].filter(Boolean);
    var full = (graph.meta && graph.meta.counts) || {};
    var collapsed = (graph.nodes.length - shown.nodes.length);
    var notes = [];
    if (collapsed > 0) notes.push(collapsed + ' grouped');
    if (graph.meta && graph.meta.hidden) notes.push(graph.meta.hidden + ' unwired hidden');
    $('counts').textContent = parts.join(' · ') +
      (notes.length ? '  (' + notes.join(', ') + ')' : '');

    $('legend').innerHTML =
      '<span><i style="border-color:var(--wire-write)"></i>writes</span>' +
      '<span><i style="border-color:var(--wire-read);border-top-style:dashed"></i>reads</span>' +
      '<span><i style="border-color:var(--wire-both)"></i>reads &amp; writes</span>' +
      '<span style="color:var(--process)">▭ process</span>' +
      '<span style="color:var(--step)">▭ step</span>' +
      '<span style="color:var(--store)">◯ store</span>';
  }

  function load(graph, doc, title) {
    state.graph = graph;
    state.doc = doc;
    $('title').textContent = title || 'bigraph';
    buildTreeView(doc);
    render();
  }

  function loadDocument(doc, title) {
    load(parseDocument(doc), doc, title);
  }

  /* ----------------------------------------------------------- the wiring */

  ['layout', 'ports', 'group'].forEach(function (id) {
    $(id).addEventListener('change', render);
  });
  $('fit').addEventListener('click', function () {
    // first press fits the width at a readable scale, a second shows it whole
    fit(Math.abs(state.scale - state.fitScale) < 0.001);
    state.fitScale = state.scale;
  });
  $('find').addEventListener('input', function (e) {
    state.highlight = e.target.value;
    applyHighlight();
  });
  $('filter').addEventListener('input', function (e) { filterTree(e.target.value); });
  $('collapse').addEventListener('click', function () { filterTree(''); });
  $('expand').addEventListener('click', function () {
    var rows = $('tree').querySelectorAll('.row');
    for (var i = 0; i < rows.length; i++) {
      if (Number(rows[i].dataset.depth) <= 1) rows[i].classList.remove('hide');
    }
  });
  $('panel').addEventListener('click', function () {
    var side = $('side');
    side.hidden = !side.hidden;
    setTimeout(function () { fit(); }, 30);
  });
  window.addEventListener('resize', function () { setTimeout(function () { fit(); }, 60); });

  function readFile(file) {
    var reader = new FileReader();
    reader.onload = function () {
      try {
        loadDocument(JSON.parse(reader.result), file.name);
      } catch (err) {
        status('could not read ' + file.name + ': ' + err.message);
      }
    };
    reader.readAsText(file);
  }

  $('file').addEventListener('change', function (e) {
    if (e.target.files && e.target.files[0]) readFile(e.target.files[0]);
  });
  ['dragenter', 'dragover'].forEach(function (type) {
    window.addEventListener(type, function (e) {
      e.preventDefault(); $('drop').hidden = false;
    });
  });
  ['dragleave', 'drop'].forEach(function (type) {
    window.addEventListener(type, function (e) {
      e.preventDefault();
      if (type === 'drop' || e.relatedTarget === null) $('drop').hidden = true;
      if (type === 'drop' && e.dataTransfer.files[0]) readFile(e.dataTransfer.files[0]);
    });
  });

  /* ELK gives a proper layered layout with real nesting. If it cannot be
   * fetched — offline, a locked-down network — the built-in layout still
   * draws the graph, so the page is never blank. */
  (function loadElk(done) {
    var script = document.createElement('script');
    var settled = false;
    var finish = function () { if (!settled) { settled = true; done(); } };
    script.src = ELK_SRC;
    script.onload = function () {
      try { state.elk = new window.ELK(); } catch (err) { state.elkFailed = true; }
      finish();
    };
    script.onerror = function () { state.elkFailed = true; finish(); };
    setTimeout(function () {
      if (!settled) { state.elkFailed = true; finish(); }
    }, 4000);
    document.head.appendChild(script);
  })(function () {
    var payload = {};
    try {
      payload = JSON.parse(document.getElementById('payload').textContent);
    } catch (err) { payload = {}; }
    if (payload && payload.examples && payload.examples.length) {
      var picker = $('examples');
      payload.examples.forEach(function (item, i) {
        var option = document.createElement('option');
        option.value = String(i);
        option.textContent = item.title || ('model ' + (i + 1));
        picker.appendChild(option);
      });
      $('examplesField').hidden = payload.examples.length < 2;
      picker.addEventListener('change', function () {
        var item = payload.examples[Number(picker.value)] || {};
        if (item.graph) load(item.graph, item.document, item.title);
        else loadDocument(item.document, item.title);
      });
      var first = payload.examples[0];
      if (first.graph) load(first.graph, first.document, first.title);
      else loadDocument(first.document, first.title);
    } else if (payload && payload.graph) {
      load(payload.graph, payload.document, payload.title);
    } else if (payload && payload.document) {
      loadDocument(payload.document, payload.title);
    } else {
      buildTreeView(null);
      status('drop a .pbg document to begin');
    }
    if (state.elkFailed) status('laid out without ELK (offline)');
  });

  window.bigraphViewer = { load: load, loadDocument: loadDocument, fit: fit };
})();
