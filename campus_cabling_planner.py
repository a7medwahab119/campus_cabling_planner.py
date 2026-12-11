#!/usr/bin/env python3
"""Campus Cabling Planner: minimum spanning tree over a small building graph.

One self-contained file. It holds the graph model and its input validation, a
disjoint set forest, Kruskal's algorithm, Prim's algorithm, the result objects,
JSON and CSV loading, text rendering and a command line interface. The lecture
data is built in, so this works with no other files and no third-party packages:

    python campus_cabling_planner.py

The file is organised in numbered sections, in dependency order:

    1. Errors and the graph model       GraphError, Edge, Graph, build_graph
    2. Disjoint set forest              UnionFind
    3. Result objects                   Step, MSTResult
    4. The built-in lecture data        BUILDING_LABELS, CABLES, lecture_graph
    5. Kruskal                          kruskal
    6. Prim                             prim
    7. Reading a graph from a file      load_graph, load_json_graph, load_csv_graph
    8. Rendering results as text        render_plan, render_trace, render_comparison
    9. Command line interface           build_parser, run, main

The algorithms never print. They return an ``MSTResult`` holding the chosen
cables, the total cost and the decision trace, and section 8 turns that into
text, so the same computation drives the terminal output, the JSON output and
the tests without a special "quiet mode".
"""

from __future__ import annotations

import argparse
import csv
import heapq
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Iterable, Mapping, Sequence

__version__ = "1.0.0"

__all__ = [
    "BUILDING_LABELS",
    "CABLES",
    "Edge",
    "Graph",
    "GraphError",
    "LoadedGraph",
    "MSTResult",
    "Step",
    "UnionFind",
    "build_graph",
    "build_parser",
    "kruskal",
    "lecture_graph",
    "lecture_labels",
    "load_csv_graph",
    "load_graph",
    "load_json_graph",
    "main",
    "prim",
    "render_comparison",
    "render_graph_header",
    "render_plan",
    "render_trace",
    "run",
]


# =============================================================================
# 1. Errors and the graph model
# =============================================================================
#
# A graph in this project is small and immutable: a tuple of building names and
# a tuple of cables. All validation happens once, in build_graph, so the
# algorithms can assume a well-formed graph and stay short.


class GraphError(ValueError):
    """Raised when the input graph is malformed or cannot be solved.

    The message is written for a person reading a terminal, so the command line
    interface can print it as-is instead of showing a traceback.
    """


@dataclass(frozen=True, order=True)
class Edge:
    """An undirected cable between two buildings.

    Attributes:
        u: One endpoint (building name).
        v: The other endpoint (building name).
        weight: Cost of laying this cable. A non-negative whole number.
    """

    u: str
    v: str
    weight: int

    def __str__(self) -> str:
        return f"{self.u}-{self.v} ({self.weight})"


@dataclass(frozen=True)
class Graph:
    """An immutable undirected weighted graph.

    Attributes:
        nodes: Building names, in the order given by the caller.
        edges: Cables. Parallel edges (two cables between the same pair of
            buildings) are allowed and are handled correctly by both
            algorithms: the cheaper one is chosen and the other is discarded as
            a cycle.
    """

    nodes: tuple[str, ...]
    edges: tuple[Edge, ...]

    @property
    def node_count(self) -> int:
        """Number of buildings."""
        return len(self.nodes)

    @property
    def edge_count(self) -> int:
        """Number of candidate cables."""
        return len(self.edges)

    def total_edge_cost(self) -> int:
        """Sum of every candidate cable cost (what a naive plan would pay)."""
        return sum(edge.weight for edge in self.edges)

    def adjacency(self) -> dict[str, list[Edge]]:
        """Return, for each building, the cables leaving it.

        Each edge appears twice, once per endpoint, oriented away from the
        building that owns the list. Neighbour lists keep the input order, so
        the result is deterministic.
        """
        adjacency: dict[str, list[Edge]] = {node: [] for node in self.nodes}
        for edge in self.edges:
            adjacency[edge.u].append(Edge(edge.u, edge.v, edge.weight))
            adjacency[edge.v].append(Edge(edge.v, edge.u, edge.weight))
        return adjacency

    def components(self) -> list[tuple[str, ...]]:
        """Return the connected components, each sorted, ordered by first name."""
        adjacency = self.adjacency()
        seen: set[str] = set()
        components: list[tuple[str, ...]] = []
        for node in self.nodes:
            if node in seen:
                continue
            stack = [node]
            seen.add(node)
            group: list[str] = []
            while stack:
                current = stack.pop()
                group.append(current)
                for edge in adjacency[current]:
                    if edge.v not in seen:
                        seen.add(edge.v)
                        stack.append(edge.v)
            components.append(tuple(sorted(group)))
        return sorted(components)

    def is_connected(self) -> bool:
        """Whether every building can be reached from every other one."""
        return len(self.components()) <= 1

    def require_connected(self) -> None:
        """Raise GraphError unless the graph is a single component."""
        if self.node_count == 0:
            raise GraphError("the graph has no buildings, so there is nothing to connect")
        components = self.components()
        if len(components) == 1:
            return
        groups = "; ".join("{" + ", ".join(group) + "}" for group in components)
        raise GraphError(
            f"the graph is disconnected: no set of cables can connect every building "
            f"({len(components)} separate groups: {groups})"
        )


def _coerce_edge(item: object) -> Edge:
    """Turn one raw edge definition into an Edge."""
    if isinstance(item, Edge):
        return item
    try:
        u, v, weight = item  # type: ignore[misc]
    except (TypeError, ValueError) as exc:
        raise GraphError(f"cable {item!r} is not a (building, building, cost) triple") from exc
    return Edge(str(u), str(v), weight)  # type: ignore[arg-type]


def _validate_edge(edge: Edge, nodes: frozenset[str]) -> None:
    """Check one cable against the node set and the cost rules."""
    if edge.u == edge.v:
        raise GraphError(f"cable {edge.u}-{edge.v} is a self-loop; a cable must join two different buildings")
    for endpoint in (edge.u, edge.v):
        if endpoint not in nodes:
            raise GraphError(f"cable {edge.u}-{edge.v} uses unknown building {endpoint!r}")
    if isinstance(edge.weight, bool) or not isinstance(edge.weight, int):
        raise GraphError(
            f"cable {edge.u}-{edge.v} has cost {edge.weight!r}; costs must be whole numbers"
        )
    if edge.weight < 0:
        raise GraphError(f"cable {edge.u}-{edge.v} has a negative cost ({edge.weight}); costs cannot be negative")


def build_graph(nodes: Sequence[str], raw_edges: Iterable[object]) -> Graph:
    """Validate raw input and return a Graph.

    Args:
        nodes: Building names. Must be non-empty and unique.
        raw_edges: Cables, each an ``(u, v, cost)`` triple or an Edge.

    Returns:
        The validated graph.

    Raises:
        GraphError: If there are no buildings, a name repeats, a cable is a
            self-loop, names an unknown building, or carries a cost that is not
            a non-negative whole number.
    """
    cleaned = [str(node).strip() for node in nodes]
    if not cleaned:
        raise GraphError("the graph has no buildings, so there is nothing to connect")
    duplicates = sorted({name for name in cleaned if cleaned.count(name) > 1})
    if duplicates:
        raise GraphError(f"building name(s) listed twice: {', '.join(duplicates)}")
    node_set = frozenset(cleaned)

    edges: list[Edge] = []
    for item in raw_edges:
        edge = _coerce_edge(item)
        _validate_edge(edge, node_set)
        edges.append(edge)

    return Graph(nodes=tuple(cleaned), edges=tuple(edges))


# =============================================================================
# 2. Disjoint set forest (union-find)
# =============================================================================
#
# Kruskal's algorithm needs to answer one question very fast: are these two
# buildings already connected by the cables chosen so far? A disjoint set forest
# answers it in almost constant time per operation.


class UnionFind:
    """A partition of items into disjoint groups.

    Args:
        items: The items to place, each in its own group.

    Example:
        >>> uf = UnionFind(["A", "B", "C"])
        >>> uf.union("A", "B")
        True
        >>> uf.union("B", "A")
        False
        >>> uf.component_count
        2
    """

    __slots__ = ("_parent", "_rank", "_component_count")

    def __init__(self, items: Iterable[str]) -> None:
        unique = list(dict.fromkeys(items))
        self._parent: dict[str, str] = {item: item for item in unique}
        self._rank: dict[str, int] = {item: 0 for item in unique}
        self._component_count = len(unique)

    @property
    def component_count(self) -> int:
        """Number of separate groups."""
        return self._component_count

    def find(self, item: str) -> str:
        """Return the representative of ``item``'s group.

        Path compression flattens the tree on the way up, so later lookups on
        the same path are nearly free.
        """
        root = item
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[item] != root:
            self._parent[item], item = root, self._parent[item]
        return root

    def union(self, first: str, second: str) -> bool:
        """Merge the groups of ``first`` and ``second``.

        Returns:
            ``True`` if the groups were separate and have been merged,
            ``False`` if the two items were already in the same group (which
            means the cable would close a cycle).
        """
        root_first = self.find(first)
        root_second = self.find(second)
        if root_first == root_second:
            return False
        if self._rank[root_first] < self._rank[root_second]:
            root_first, root_second = root_second, root_first
        self._parent[root_second] = root_first
        if self._rank[root_first] == self._rank[root_second]:
            self._rank[root_first] += 1
        self._component_count -= 1
        return True

    def connected(self, first: str, second: str) -> bool:
        """Whether both items are already in the same group."""
        return self.find(first) == self.find(second)


# =============================================================================
# 3. Result objects shared by both algorithms
# =============================================================================
#
# The algorithms never print. They return an MSTResult that carries the chosen
# cables, the total cost and an ordered list of Step records, so the same
# computation can feed a teaching trace, a report table or a test.


@dataclass(frozen=True)
class Step:
    """One decision taken by an algorithm.

    Attributes:
        action: ``"take"`` when the cable joins the tree, ``"skip"`` when it is
            rejected, ``"add"`` for Prim's form of taking a cable.
        edge: The cable being considered.
        total: Running cost of the chosen cables after this step.
        groups: How many separate groups of buildings are still unconnected.
        reason: Short explanation, filled in for skipped cables.
    """

    action: str
    edge: Edge
    total: int
    groups: int
    reason: str = ""


@dataclass(frozen=True)
class MSTResult:
    """The outcome of one minimum spanning tree run.

    Attributes:
        algorithm: Human readable algorithm name.
        edges: The chosen cables, in the order they were chosen.
        total: Sum of the chosen cable costs.
        steps: Every decision the algorithm made, in order.
        start: Starting building, set by Prim and ``None`` for Kruskal.
    """

    algorithm: str
    edges: tuple[Edge, ...]
    total: int
    steps: tuple[Step, ...]
    start: str | None = None

    @property
    def edge_count(self) -> int:
        """Number of cables in the plan."""
        return len(self.edges)

    def is_spanning(self, node_count: int) -> bool:
        """Whether the plan is a spanning tree over ``node_count`` buildings.

        A spanning tree on ``V`` buildings uses exactly ``V - 1`` cables and
        reaches all of them; both conditions are checked here.
        """
        if self.edge_count != node_count - 1:
            return False
        seen: set[str] = set()
        for edge in self.edges:
            seen.add(edge.u)
            seen.add(edge.v)
        return len(seen) == node_count

    def signature(self) -> tuple[tuple[str, str, int], ...]:
        """Return the chosen cables in a canonical order, for comparisons.

        Endpoints are sorted inside each cable, because Prim reports a cable in
        the direction it grew and Kruskal reports it as written in the input.
        Two runs that pick the same set of cables therefore compare equal.
        """
        return tuple(
            sorted(
                (edge.u, edge.v, edge.weight)
                if edge.u <= edge.v
                else (edge.v, edge.u, edge.weight)
                for edge in self.edges
            )
        )


# =============================================================================
# 4. The built-in lecture data
# =============================================================================
#
# This is the default input: six buildings and nine candidate cables. It lives
# in the file itself so the program runs with nothing beside it.

#: Building code to full name, used for display. Read-only on purpose.
BUILDING_LABELS: Mapping[str, str] = MappingProxyType({
    "A": "Server Room",
    "B": "Lab 1",
    "C": "Lab 2",
    "D": "Hall 1",
    "E": "Hall 2",
    "F": "Library",
})

#: Candidate cables as ``(building, building, cost)``.
CABLES: tuple[tuple[str, str, int], ...] = (
    ("A", "B", 4),
    ("A", "C", 3),
    ("B", "C", 2),
    ("B", "D", 7),
    ("C", "D", 5),
    ("C", "E", 8),
    ("D", "E", 2),
    ("D", "F", 6),
    ("E", "F", 3),
)


def lecture_graph() -> Graph:
    """Return the lecture data as a validated Graph."""
    return build_graph(tuple(BUILDING_LABELS), CABLES)


def lecture_labels() -> dict[str, str]:
    """Return a copy of the building labels, so callers cannot mutate them."""
    return dict(BUILDING_LABELS)


# =============================================================================
# 5. Kruskal's algorithm
# =============================================================================
#
# Sort every cable by cost, then walk the list from cheapest to dearest and keep
# a cable whenever it joins two buildings that are not connected yet. Skipping
# the others is what guarantees a tree: a cable that closes a cycle can always
# be dropped without breaking connectivity.


def kruskal(graph: Graph) -> MSTResult:
    """Return the minimum spanning tree of ``graph`` using Kruskal's algorithm.

    Args:
        graph: A validated, connected graph.

    Returns:
        The chosen cables, their total cost and the decision trace.

    Raises:
        GraphError: If the graph is empty or disconnected.

    Example:
        >>> graph = build_graph(["A", "B", "C"], [("A", "B", 2), ("B", "C", 1), ("A", "C", 5)])
        >>> kruskal(graph).total
        3
    """
    graph.require_connected()

    forest = UnionFind(graph.nodes)
    # Sorting by (cost, endpoint, endpoint) keeps the trace identical on every
    # run even when several cables cost the same.
    ordered = sorted(graph.edges, key=lambda edge: (edge.weight, edge.u, edge.v))

    chosen: list[Edge] = []
    steps: list[Step] = []
    total = 0
    needed = graph.node_count - 1

    for edge in ordered:
        if len(chosen) == needed:
            break  # a spanning tree is complete; the remaining cables are moot
        if forest.union(edge.u, edge.v):
            chosen.append(edge)
            total += edge.weight
            steps.append(Step("take", edge, total, forest.component_count))
        else:
            steps.append(Step("skip", edge, total, forest.component_count, "cycle"))

    return MSTResult(
        algorithm="Kruskal",
        edges=tuple(chosen),
        total=total,
        steps=tuple(steps),
    )


# =============================================================================
# 6. Prim's algorithm
# =============================================================================
#
# Grow one tree from a starting building. At each step, take the cheapest cable
# that leaves the tree and reaches a building outside it, then add that
# building. The candidate cables live in a binary heap so the cheapest one is
# always on top.


def prim(graph: Graph, start: str | None = None) -> MSTResult:
    """Return the minimum spanning tree of ``graph`` using Prim's algorithm.

    Args:
        graph: A validated, connected graph.
        start: Building to grow the tree from. Defaults to the first building in
            the graph, which keeps the output deterministic.

    Returns:
        The chosen cables, their total cost and the decision trace.

    Raises:
        GraphError: If the graph is empty, disconnected, or ``start`` is not a
            building in the graph.

    Example:
        >>> graph = build_graph(["A", "B", "C"], [("A", "B", 2), ("B", "C", 1), ("A", "C", 5)])
        >>> prim(graph, start="C").total
        3
    """
    graph.require_connected()

    if start is None:
        start = graph.nodes[0]
    elif start not in graph.nodes:
        raise GraphError(f"start building {start!r} is not in the graph")

    adjacency = graph.adjacency()
    visited: set[str] = {start}
    # Heap entries are (cost, from, to); the tuple order makes ties break on
    # building names, so the trace never depends on hash order.
    heap: list[tuple[int, str, str]] = [
        (edge.weight, edge.u, edge.v) for edge in adjacency[start]
    ]
    heapq.heapify(heap)

    chosen: list[Edge] = []
    steps: list[Step] = []
    total = 0

    while heap and len(visited) < graph.node_count:
        weight, source, target = heapq.heappop(heap)
        edge = Edge(source, target, weight)
        if target in visited:
            steps.append(
                Step("skip", edge, total, graph.node_count - len(visited), "already connected")
            )
            continue
        visited.add(target)
        chosen.append(edge)
        total += weight
        steps.append(Step("add", edge, total, graph.node_count - len(visited)))
        for candidate in adjacency[target]:
            if candidate.v not in visited:
                heapq.heappush(heap, (candidate.weight, candidate.u, candidate.v))

    return MSTResult(
        algorithm="Prim",
        edges=tuple(chosen),
        total=total,
        steps=tuple(steps),
        start=start,
    )


# =============================================================================
# 7. Reading a graph from a file
# =============================================================================
#
# Two small formats are supported so the planner can be used on a different
# campus without editing Python:
#
# JSON::
#
#     {
#       "buildings": {"A": "Server Room", "B": "Lab 1"},
#       "cables": [["A", "B", 4], ["A", "C", 3]]
#     }
#
# CSV::
#
#     from,to,cost
#     A,B,4
#     A,C,3
#
# Both formats are read defensively: a bad file produces one clear message,
# never a traceback.

_COST_KEYS = ("cost", "weight", "cost_unit", "price")
_FROM_KEYS = ("from", "u", "source", "a")
_TO_KEYS = ("to", "v", "target", "b")


@dataclass(frozen=True)
class LoadedGraph:
    """A graph plus the labels and file it came from.

    Attributes:
        graph: The validated graph.
        labels: Building code to display name. Codes without a label map to
            themselves.
        source: Where the data came from, for messages.
    """

    graph: Graph
    labels: dict[str, str]
    source: str

    def label(self, node: str) -> str:
        """Return the display name for a building."""
        return self.labels.get(node, node)


def _pick(mapping: Mapping[str, Any], keys: tuple[str, ...], field: str) -> Any:
    """Return the first present key, or raise a helpful error."""
    for key in keys:
        if key in mapping:
            return mapping[key]
    raise GraphError(f"cable entry {dict(mapping)!r} has no {field!r} field")


def _parse_cable(raw: Any, index: int) -> tuple[str, str, int]:
    """Turn one JSON cable entry into a triple."""
    if isinstance(raw, Mapping):
        return (
            str(_pick(raw, _FROM_KEYS, "from")),
            str(_pick(raw, _TO_KEYS, "to")),
            _pick(raw, _COST_KEYS, "cost"),
        )
    if isinstance(raw, (list, tuple)) and len(raw) == 3:
        return (str(raw[0]), str(raw[1]), raw[2])
    raise GraphError(f"cable #{index + 1} must be [from, to, cost] or an object, got {raw!r}")


def load_json_graph(path: Path) -> LoadedGraph:
    """Read a graph from a JSON file."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise GraphError(f"cannot read {path}: {exc.strerror or exc}") from exc
    except json.JSONDecodeError as exc:
        raise GraphError(f"{path} is not valid JSON (line {exc.lineno}, column {exc.colno})") from exc

    if not isinstance(payload, Mapping):
        raise GraphError(f"{path} must contain a JSON object with 'buildings' and 'cables'")

    buildings = payload.get("buildings", payload.get("nodes"))
    if buildings is None:
        raise GraphError(f"{path} has no 'buildings' list")
    if isinstance(buildings, Mapping):
        labels = {str(code): str(name) for code, name in buildings.items()}
        nodes = list(labels)
    elif isinstance(buildings, (list, tuple)):
        nodes = [str(node) for node in buildings]
        labels = {node: node for node in nodes}
    else:
        raise GraphError(f"{path}: 'buildings' must be a list or an object of code: name")

    cables = payload.get("cables", payload.get("edges"))
    if not isinstance(cables, (list, tuple)):
        raise GraphError(f"{path}: 'cables' must be a list")

    raw = [_parse_cable(cable, index) for index, cable in enumerate(cables)]
    graph = build_graph(nodes, raw)
    return LoadedGraph(graph=graph, labels=labels, source=str(path))


def load_csv_graph(path: Path) -> LoadedGraph:
    """Read a graph from a CSV file with ``from,to,cost`` columns."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise GraphError(f"cannot read {path}: {exc.strerror or exc}") from exc

    # Keep the physical line number of every row so error messages point at the
    # line the reader can find in their editor, header and blank lines included.
    numbered: list[tuple[int, list[str]]] = []
    try:
        reader = csv.reader(text.splitlines())
        for cells in reader:
            if cells and any(cell.strip() for cell in cells):
                numbered.append((reader.line_num, cells))
    except csv.Error as exc:
        raise GraphError(f"{path} is not valid CSV: {exc}") from exc

    if not numbered:
        raise GraphError(f"{path} is empty")

    header = [cell.strip().lower() for cell in numbered[0][1]]
    has_header = "cost" in header or "weight" in header
    if has_header:
        try:
            from_index = header.index("from")
            to_index = header.index("to")
            cost_index = header.index("cost") if "cost" in header else header.index("weight")
        except ValueError as exc:
            raise GraphError(
                f"{path}: header must name the columns 'from', 'to' and 'cost'"
            ) from exc
        numbered = numbered[1:]
    else:
        from_index, to_index, cost_index = 0, 1, 2

    nodes: list[str] = []
    raw: list[tuple[str, str, int]] = []
    for line_number, row in numbered:
        if len(row) <= max(from_index, to_index, cost_index):
            raise GraphError(f"{path} line {line_number}: expected 3 columns, got {len(row)}")
        source = row[from_index].strip()
        target = row[to_index].strip()
        cost_text = row[cost_index].strip()
        try:
            cost = int(cost_text)
        except ValueError as exc:
            raise GraphError(
                f"{path} line {line_number}: cost {cost_text!r} is not a whole number"
            ) from exc
        for node in (source, target):
            if node not in nodes:
                nodes.append(node)
        raw.append((source, target, cost))

    graph = build_graph(nodes, raw)
    labels = {node: node for node in nodes}
    return LoadedGraph(graph=graph, labels=labels, source=str(path))


def load_graph(path: str | Path) -> LoadedGraph:
    """Read a graph from ``path``, choosing the format from the extension.

    Raises:
        GraphError: If the file is missing, empty, malformed or names an
            unsupported extension.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise GraphError(f"input file {file_path} does not exist")
    if not file_path.is_file():
        raise GraphError(f"input path {file_path} is not a file")

    suffix = file_path.suffix.lower()
    if suffix == ".json":
        return load_json_graph(file_path)
    if suffix in {".csv", ".txt"}:
        return load_csv_graph(file_path)
    raise GraphError(f"unsupported file type {suffix or '(none)'}; use .json or .csv")


# =============================================================================
# 8. Rendering results as text
# =============================================================================
#
# Formatting lives here so the algorithms stay free of printing, and so the same
# numbers can be rendered as a table, a trace or JSON.


def _table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    right: Sequence[int] = (),
    footer: Sequence[str] | None = None,
) -> str:
    """Render a simple aligned table.

    Args:
        headers: Column titles.
        rows: Row cells, already converted to text.
        right: Indices of columns to right-align.
        footer: Optional closing row, drawn under a rule of its own.
    """
    widths = [len(header) for header in headers]
    for row in list(rows) + ([footer] if footer is not None else []):
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))

    def line(cells: Sequence[str]) -> str:
        """Format one row of cells using the computed column widths."""
        parts = []
        for index, cell in enumerate(cells):
            parts.append(cell.rjust(widths[index]) if index in right else cell.ljust(widths[index]))
        return "  ".join(parts).rstrip()

    rule = "  ".join("-" * width for width in widths)
    body = [line(row) for row in rows]
    if footer is not None:
        return "\n".join([line(headers), rule, *body, rule, line(footer)])
    return "\n".join([line(headers), rule, *body])


def render_trace(result: MSTResult, label: Callable[[str], str] | None = None) -> str:
    """Render the step-by-step decision trace of one run as a table."""
    label = label or (lambda node: node)
    rows = [
        [
            str(index),
            step.action,
            f"{step.edge.u}-{step.edge.v}",
            f"{label(step.edge.u)} <-> {label(step.edge.v)}",
            str(step.edge.weight),
            str(step.total),
            str(step.groups),
            step.reason,
        ]
        for index, step in enumerate(result.steps, start=1)
    ]
    if not rows:
        return "  (no steps)"
    return _table(
        ["#", "Action", "Cable", "Buildings", "Cost", "Total", "Groups", "Note"],
        rows,
        right=(0, 4, 5, 6),
    )


def render_plan(result: MSTResult, label: Callable[[str], str] | None = None) -> str:
    """Render the chosen cables of one run as a table."""
    label = label or (lambda node: node)
    rows = [
        [str(index), f"{edge.u}-{edge.v}", f"{label(edge.u)} <-> {label(edge.v)}", str(edge.weight)]
        for index, edge in enumerate(result.edges, start=1)
    ]
    if not rows:
        return "  (no cables chosen)"
    footer = ["Total", "", "", str(result.total)]
    return _table(["#", "Cable", "Buildings", "Cost"], rows, right=(0, 3), footer=footer)


def render_comparison(
    kruskal_result: MSTResult,
    prim_result: MSTResult,
    graph: Graph,
) -> str:
    """Render the side-by-side summary of both runs."""
    all_cost = graph.total_edge_cost()
    rows = []
    for result in (kruskal_result, prim_result):
        saved = 0.0 if all_cost == 0 else (1 - result.total / all_cost) * 100
        rows.append(
            [
                result.algorithm,
                str(result.edge_count),
                str(result.total),
                str(all_cost),
                f"{saved:.1f}%",
            ]
        )
    return _table(
        ["Algorithm", "Cables", "MST cost", "All cables", "Saved"],
        rows,
        right=(1, 2, 3, 4),
    )


def render_graph_header(graph: Graph, label: Callable[[str], str] | None, source: str) -> str:
    """Render the one-line description of the input."""
    label = label or (lambda node: node)
    names = ", ".join(f"{node} ({label(node)})" if label(node) != node else node for node in graph.nodes)
    return (
        f"Source      : {source}\n"
        f"Buildings   : {graph.node_count} -> {names}\n"
        f"Cables      : {graph.edge_count} candidate cables, total cost {graph.total_edge_cost()}"
    )


# =============================================================================
# 9. Command line interface
# =============================================================================
#
# Run ``python campus_cabling_planner.py`` with no arguments to solve the lecture
# data, or point it at a JSON/CSV file with ``--file``.

PROGRAM = "campus-cabling-planner"
EXIT_OK = 0
EXIT_INPUT_ERROR = 2
EXIT_VERIFICATION_FAILED = 3


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser."""
    parser = argparse.ArgumentParser(
        prog=PROGRAM,
        description="Cheapest set of cables that connects every building (minimum spanning tree).",
        epilog="With no --file the planner uses the lecture data: 6 buildings, 9 cables.",
    )
    parser.add_argument(
        "-f",
        "--file",
        metavar="PATH",
        help="read the graph from a .json or .csv file instead of the built-in lecture data",
    )
    parser.add_argument(
        "-s",
        "--start",
        metavar="BUILDING",
        help="building Prim grows its tree from (default: the first building)",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="print the step-by-step trace of both algorithms",
    )
    parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="print the result as JSON instead of tables",
    )
    parser.add_argument("--version", action="version", version=f"{PROGRAM} {__version__}")
    return parser


def _load(args: argparse.Namespace) -> LoadedGraph:
    """Return the graph to solve, from a file or from the lecture data."""
    if args.file:
        return load_graph(args.file)
    return LoadedGraph(graph=lecture_graph(), labels=lecture_labels(), source="lecture data (built in)")


def _as_json(loaded: LoadedGraph, kruskal_result: MSTResult, prim_result: MSTResult, verified: bool) -> str:
    """Render both results as a JSON document."""
    def dump(result: MSTResult) -> dict[str, object]:
        """Convert one run into a JSON-ready dictionary."""
        return {
            "algorithm": result.algorithm,
            "total": result.total,
            "cables": [
                {"from": edge.u, "to": edge.v, "cost": edge.weight} for edge in result.edges
            ],
            "steps": [
                {
                    "action": step.action,
                    "from": step.edge.u,
                    "to": step.edge.v,
                    "cost": step.edge.weight,
                    "total": step.total,
                    "groups_left": step.groups,
                    "reason": step.reason,
                }
                for step in result.steps
            ],
        }

    payload = {
        "source": loaded.source,
        "buildings": list(loaded.graph.nodes),
        "cable_count": loaded.graph.edge_count,
        "all_cables_cost": loaded.graph.total_edge_cost(),
        "kruskal": dump(kruskal_result),
        "prim": dump(prim_result),
        "same_cost": kruskal_result.total == prim_result.total,
        "verified": verified,
    }
    return json.dumps(payload, indent=2)


def run(args: argparse.Namespace) -> int:
    """Solve the graph described by ``args`` and print the result.

    Returns:
        A process exit code: 0 on success, 2 for bad input, 3 if the two
        algorithms disagree or the plan is not a spanning tree.
    """
    try:
        loaded = _load(args)
        graph = loaded.graph
        graph.require_connected()
        kruskal_result = kruskal(graph)
        prim_result = prim(graph, start=args.start)
    except GraphError as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_INPUT_ERROR

    verified = (
        kruskal_result.total == prim_result.total
        and kruskal_result.is_spanning(graph.node_count)
        and prim_result.is_spanning(graph.node_count)
    )

    if args.as_json:
        print(_as_json(loaded, kruskal_result, prim_result, verified))
        return EXIT_OK if verified else EXIT_VERIFICATION_FAILED

    label = loaded.label
    print("Campus Cabling Planner")
    print(render_graph_header(graph, label, loaded.source))

    def heading_for(result: MSTResult) -> str:
        """Name a run, naming Prim's starting building when it has one."""
        if result.start is None:
            return result.algorithm
        return f"{result.algorithm} (start = {label(result.start)})"

    if args.verbose:
        for result in (kruskal_result, prim_result):
            print(f"\n{heading_for(result)} steps:")
            print(render_trace(result, label))

    for result in (kruskal_result, prim_result):
        print(f"\n{heading_for(result)} plan:")
        print(render_plan(result, label))

    print("\nComparison:")
    print(render_comparison(kruskal_result, prim_result, graph))

    if not verified:
        print(
            "\nerror: verification failed - the two algorithms disagree, "
            "or a plan is not a spanning tree",
            file=sys.stderr,
        )
        return EXIT_VERIFICATION_FAILED

    print(
        f"\nVerified: both algorithms choose {kruskal_result.edge_count} cables "
        f"(V-1 = {graph.node_count - 1}) for a total cost of {kruskal_result.total}."
    )
    if not args.verbose:
        print("Run again with -v to see the step-by-step trace.")
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments and run the planner."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return run(args)


# =============================================================================
# 10. Program entry point
# =============================================================================

if __name__ == "__main__":
    raise SystemExit(main())
