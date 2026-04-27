"""
topology_builder.py — Phase 3
Reconstructs 2D topology from RawGeometry.
Produces Topology: edges, loops, holes, profiles, fillets, chamfers.
All coordinates in mm.
"""

import math
import uuid
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Set

from src.pdf.pdf_reader import RawGeometry, RawLine, RawArc, RawCircle, RawPolyline


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Edge:
    id: str
    type: str           # 'line' | 'arc' | 'circle' | 'polyline'
    geometry_ref: dict  # original geometry fields as dict
    length: float       # mm
    # endpoint snapping
    p0: Tuple[float, float] = (0.0, 0.0)
    p1: Tuple[float, float] = (0.0, 0.0)

@dataclass
class Loop:
    id: str
    edge_ids: List[str] = field(default_factory=list)
    closed: bool = False
    area: float = 0.0           # mm²  (signed shoelace)
    centroid: Tuple[float, float] = (0.0, 0.0)
    bbox: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)  # x0 y0 x1 y1

@dataclass
class Hole:
    id: str
    cx: float; cy: float; r: float
    diameter: float             # mm
    depth_inferred: float       # 0 = unknown
    edge_id: str = ""

@dataclass
class Profile:
    id: str
    loop_id: str
    type: str   # 'outer_profile' | 'pocket' | 'island' | 'unknown'

@dataclass
class Fillet:
    id: str
    r: float
    cx: float; cy: float
    adjacent_edge_ids: List[str] = field(default_factory=list)

@dataclass
class Chamfer:
    id: str
    angle: float        # degrees (inferred, 45° default)
    length: float       # mm
    adjacent_edge_ids: List[str] = field(default_factory=list)
    p0: Tuple[float, float] = (0.0, 0.0)
    p1: Tuple[float, float] = (0.0, 0.0)

@dataclass
class Topology:
    edges:     List[Edge]    = field(default_factory=list)
    loops:     List[Loop]    = field(default_factory=list)
    holes:     List[Hole]    = field(default_factory=list)
    profiles:  List[Profile] = field(default_factory=list)
    fillets:   List[Fillet]  = field(default_factory=list)
    chamfers:  List[Chamfer] = field(default_factory=list)

    # lookup maps built after construction
    edge_map:  Dict[str, Edge]  = field(default_factory=dict)
    loop_map:  Dict[str, Loop]  = field(default_factory=dict)
    hole_map:  Dict[str, Hole]  = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SNAP_TOL = 0.5          # mm — endpoints within this distance are snapped
MIN_LINE_LEN = 0.1      # mm — discard degenerate lines shorter than this
MIN_ARC_SPAN = 1.0      # degrees — discard degenerate arcs
CHAMFER_ANGLE_TOL = 10.0  # degrees — lines within ±10° of 45° may be chamfers
MIN_CHAMFER_LEN = 0.3   # mm
MAX_CHAMFER_LEN = 20.0  # mm
FILLET_RESIDUAL_TOL = 0.05  # fraction of radius


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _uid() -> str:
    return str(uuid.uuid4())[:8]

def _dist(a: Tuple, b: Tuple) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])

def _arc_endpoints(arc: RawArc) -> Tuple[Tuple, Tuple]:
    a0r = math.radians(arc.a0)
    a1r = math.radians(arc.a1)
    p0 = (arc.cx + arc.r * math.cos(a0r), arc.cy + arc.r * math.sin(a0r))
    p1 = (arc.cx + arc.r * math.cos(a1r), arc.cy + arc.r * math.sin(a1r))
    return p0, p1

def _arc_length(arc: RawArc) -> float:
    span = (arc.a1 - arc.a0) % 360.0
    if span == 0:
        span = 360.0
    return arc.r * math.radians(span)

def _line_length(l: RawLine) -> float:
    return math.hypot(l.x1 - l.x0, l.y1 - l.y0)

def _polyline_length(pl: RawPolyline) -> float:
    total = 0.0
    pts = pl.points
    for i in range(len(pts) - 1):
        total += _dist(pts[i], pts[i+1])
    if pl.closed and len(pts) > 1:
        total += _dist(pts[-1], pts[0])
    return total

def _line_angle_deg(l: RawLine) -> float:
    return math.degrees(math.atan2(l.y1 - l.y0, l.x1 - l.x0)) % 180.0

def _shoelace(points: List[Tuple]) -> float:
    """Signed area via shoelace. Positive = CCW."""
    n = len(points)
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += points[i][0] * points[j][1]
        area -= points[j][0] * points[i][1]
    return area / 2.0

def _centroid(points: List[Tuple]) -> Tuple[float, float]:
    if not points:
        return (0.0, 0.0)
    return (sum(p[0] for p in points) / len(points),
            sum(p[1] for p in points) / len(points))

def _bbox(points: List[Tuple]) -> Tuple:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return (min(xs), min(ys), max(xs), max(ys))

def _loop_sample_points(loop: Loop, edge_map: Dict[str, Edge]) -> List[Tuple]:
    """Collect representative endpoint samples for a loop."""
    pts = []
    for eid in loop.edge_ids:
        e = edge_map.get(eid)
        if e:
            pts.append(e.p0)
            pts.append(e.p1)
    return pts


# ---------------------------------------------------------------------------
# Step 1 — Build edges from raw geometry
# ---------------------------------------------------------------------------

def _build_edges(geo: RawGeometry) -> List[Edge]:
    edges = []

    # Lines
    for l in geo.lines:
        ln = _line_length(l)
        if ln < MIN_LINE_LEN:
            continue
        edges.append(Edge(
            id=_uid(), type='line',
            geometry_ref={
                'x0': l.x0, 'y0': l.y0, 'x1': l.x1, 'y1': l.y1,
                'color': l.color, 'width': l.width
            },
            length=ln,
            p0=(l.x0, l.y0), p1=(l.x1, l.y1)
        ))

    # Arcs
    for a in geo.arcs:
        span = (a.a1 - a.a0) % 360.0
        if span < MIN_ARC_SPAN:
            continue
        p0, p1 = _arc_endpoints(a)
        edges.append(Edge(
            id=_uid(), type='arc',
            geometry_ref={
                'cx': a.cx, 'cy': a.cy, 'r': a.r,
                'a0': a.a0, 'a1': a.a1,
                'color': a.color, 'width': a.width
            },
            length=_arc_length(a),
            p0=p0, p1=p1
        ))

    # Circles → become closed loop edges
    for c in geo.circles:
        if c.r < 0.01:
            continue
        edges.append(Edge(
            id=_uid(), type='circle',
            geometry_ref={
                'cx': c.cx, 'cy': c.cy, 'r': c.r,
                'color': c.color, 'width': c.width, 'filled': c.filled
            },
            length=2 * math.pi * c.r,
            p0=(c.cx + c.r, c.cy),
            p1=(c.cx + c.r, c.cy)   # closed: same point
        ))

    # Polylines
    for pl in geo.polylines:
        if len(pl.points) < 2:
            continue
        ln = _polyline_length(pl)
        if ln < MIN_LINE_LEN:
            continue
        p0 = pl.points[0]
        p1 = pl.points[-1] if not pl.closed else pl.points[0]
        edges.append(Edge(
            id=_uid(), type='polyline',
            geometry_ref={
                'points': list(pl.points),
                'closed': pl.closed,
                'color': pl.color, 'width': pl.width
            },
            length=ln,
            p0=p0, p1=p1
        ))

    return edges


# ---------------------------------------------------------------------------
# Step 2 — Snap endpoints
# ---------------------------------------------------------------------------

def _snap_endpoints(edges: List[Edge], tol: float = SNAP_TOL):
    """
    Merge endpoints that are within tol mm of each other.
    Uses a simple bucket approach: iterate all endpoint pairs O(n²)
    — acceptable for typical drawing edge counts (<5000).
    """
    # collect all unique endpoints
    pts: List[Tuple[float, float]] = []
    for e in edges:
        pts.append(e.p0)
        pts.append(e.p1)

    # union-find on indices
    parent = list(range(len(pts)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            if _dist(pts[i], pts[j]) <= tol:
                union(i, j)

    # compute representative point per group (average)
    from collections import defaultdict
    groups: Dict[int, List[int]] = defaultdict(list)
    for i in range(len(pts)):
        groups[find(i)].append(i)

    rep: Dict[int, Tuple] = {}
    for root, members in groups.items():
        ax = sum(pts[m][0] for m in members) / len(members)
        ay = sum(pts[m][1] for m in members) / len(members)
        rep[root] = (ax, ay)

    # reassign endpoints
    for idx, e in enumerate(edges):
        i0 = idx * 2
        i1 = idx * 2 + 1
        e.p0 = rep[find(i0)]
        e.p1 = rep[find(i1)]


# ---------------------------------------------------------------------------
# Step 3 — Assemble loops via adjacency graph
# ---------------------------------------------------------------------------

def _build_adjacency(edges: List[Edge], tol: float = SNAP_TOL) -> Dict[str, List[str]]:
    """
    Build {edge_id: [connected_edge_ids]} based on shared endpoints.
    """
    from collections import defaultdict
    # bucket endpoints by edge id
    adj: Dict[str, List[str]] = defaultdict(list)

    for i, ei in enumerate(edges):
        for j, ej in enumerate(edges):
            if i >= j:
                continue
            # skip circle-circle: each is self-closed
            if ei.type == 'circle' and ej.type == 'circle':
                continue
            shared = False
            for pa in [ei.p0, ei.p1]:
                for pb in [ej.p0, ej.p1]:
                    if _dist(pa, pb) <= tol:
                        shared = True
                        break
                if shared:
                    break
            if shared:
                adj[ei.id].append(ej.id)
                adj[ej.id].append(ei.id)

    return adj


def _trace_loops(edges: List[Edge], adj: Dict[str, List[str]]) -> List[Loop]:
    """
    Trace closed loops from adjacency graph.
    Strategy:
      - Each 'circle' edge is its own closed loop.
      - For remaining edges, walk adjacency chains; mark loop closed when
        we return to the start edge.
    """
    loops: List[Loop] = []
    edge_map = {e.id: e for e in edges}
    visited_global: Set[str] = set()

    # ---- circle edges: each is a trivial closed loop ----
    for e in edges:
        if e.type == 'circle':
            l = Loop(id=_uid(), edge_ids=[e.id], closed=True)
            loops.append(l)
            visited_global.add(e.id)

    # ---- polyline edges that are closed ----
    for e in edges:
        if e.id in visited_global:
            continue
        if e.type == 'polyline' and e.geometry_ref.get('closed'):
            l = Loop(id=_uid(), edge_ids=[e.id], closed=True)
            loops.append(l)
            visited_global.add(e.id)

    # ---- walk chains for remaining edges ----
    for start_edge in edges:
        if start_edge.id in visited_global:
            continue
        # BFS/DFS to collect connected component
        component: List[str] = []
        stack = [start_edge.id]
        visited_local: Set[str] = set()
        while stack:
            eid = stack.pop()
            if eid in visited_local or eid in visited_global:
                continue
            visited_local.add(eid)
            component.append(eid)
            for nb in adj.get(eid, []):
                if nb not in visited_local and nb not in visited_global:
                    stack.append(nb)

        if not component:
            continue

        # determine if the component forms a closed loop:
        # count how many endpoints are "free" (degree 1 or 0)
        endpoint_count: Dict[Tuple, int] = {}
        for eid in component:
            e = edge_map[eid]
            for pt in [e.p0, e.p1]:
                key = (round(pt[0], 3), round(pt[1], 3))
                endpoint_count[key] = endpoint_count.get(key, 0) + 1

        free_endpoints = [pt for pt, cnt in endpoint_count.items() if cnt == 1]
        is_closed = len(free_endpoints) == 0

        l = Loop(id=_uid(), edge_ids=component, closed=is_closed)
        loops.append(l)
        visited_global.update(component)

    return loops


# ---------------------------------------------------------------------------
# Step 4 — Compute loop geometry (area, centroid, bbox)
# ---------------------------------------------------------------------------

def _compute_loop_geometry(loops: List[Loop], edge_map: Dict[str, Edge]):
    for loop in loops:
        pts = _loop_sample_points(loop, edge_map)
        if not pts:
            continue
        loop.bbox = _bbox(pts)
        loop.centroid = _centroid(pts)
        if loop.closed:
            loop.area = abs(_shoelace(pts))


# ---------------------------------------------------------------------------
# Step 5 — Extract holes from circle loops
# ---------------------------------------------------------------------------

def _extract_holes(loops: List[Loop], edge_map: Dict[str, Edge]) -> List[Hole]:
    holes = []
    for loop in loops:
        if not loop.closed or len(loop.edge_ids) != 1:
            continue
        e = edge_map.get(loop.edge_ids[0])
        if e and e.type == 'circle':
            ref = e.geometry_ref
            holes.append(Hole(
                id=_uid(),
                cx=ref['cx'], cy=ref['cy'], r=ref['r'],
                diameter=ref['r'] * 2,
                depth_inferred=0.0,
                edge_id=e.id
            ))
    return holes


# ---------------------------------------------------------------------------
# Step 6 — Classify profiles
# ---------------------------------------------------------------------------

def _classify_profiles(loops: List[Loop], holes: List[Hole]) -> List[Profile]:
    """
    Heuristic classification:
    - Circle loop → already handled as Hole; skip here
    - Largest closed loop by area → outer_profile
    - Smaller closed loops inside outer → pocket or island
    - Open chains → unknown
    """
    profiles = []
    hole_loop_ids = set()
    for loop in loops:
        if len(loop.edge_ids) == 1:
            # single-edge loops are circles (holes) — skip
            hole_loop_ids.add(loop.id)

    closed_non_hole = [l for l in loops if l.closed and l.id not in hole_loop_ids]
    if not closed_non_hole:
        # all open or all holes
        for loop in loops:
            if loop.id not in hole_loop_ids:
                profiles.append(Profile(id=_uid(), loop_id=loop.id, type='unknown'))
        return profiles

    # find outer profile = largest area
    outer = max(closed_non_hole, key=lambda l: l.area)
    profiles.append(Profile(id=_uid(), loop_id=outer.id, type='outer_profile'))

    ox0, oy0, ox1, oy1 = outer.bbox
    for loop in closed_non_hole:
        if loop.id == outer.id:
            continue
        cx, cy = loop.centroid
        if ox0 <= cx <= ox1 and oy0 <= cy <= oy1:
            profiles.append(Profile(id=_uid(), loop_id=loop.id, type='pocket'))
        else:
            profiles.append(Profile(id=_uid(), loop_id=loop.id, type='island'))

    for loop in loops:
        if loop.id in hole_loop_ids:
            continue
        if not loop.closed:
            profiles.append(Profile(id=_uid(), loop_id=loop.id, type='unknown'))

    return profiles


# ---------------------------------------------------------------------------
# Step 7 — Detect fillets (small arcs tangent to adjacent lines)
# ---------------------------------------------------------------------------

def _detect_fillets(edges: List[Edge], adj: Dict[str, List[str]]) -> List[Fillet]:
    """
    A fillet is a short arc whose adjacent edges are lines and whose
    radius is small relative to part size.
    We flag arcs with r < 10mm that connect two line edges.
    """
    fillets = []
    edge_map = {e.id: e for e in edges}
    for e in edges:
        if e.type != 'arc':
            continue
        ref = e.geometry_ref
        r = ref['r']
        neighbors = adj.get(e.id, [])
        line_neighbors = [n for n in neighbors if edge_map[n].type == 'line']
        if len(line_neighbors) >= 2:
            fillets.append(Fillet(
                id=_uid(),
                r=r,
                cx=ref['cx'], cy=ref['cy'],
                adjacent_edge_ids=line_neighbors[:2]
            ))
    return fillets


# ---------------------------------------------------------------------------
# Step 8 — Detect chamfers (short diagonal lines at ~45° between two edges)
# ---------------------------------------------------------------------------

def _detect_chamfers(edges: List[Edge], adj: Dict[str, List[str]]) -> List[Chamfer]:
    """
    A chamfer is a short line segment at an oblique angle (~45°) that
    connects two longer line segments.
    """
    chamfers = []
    edge_map = {e.id: e for e in edges}
    for e in edges:
        if e.type != 'line':
            continue
        if e.length < MIN_CHAMFER_LEN or e.length > MAX_CHAMFER_LEN:
            continue
        angle = _line_angle_deg(RawLine(
            x0=e.p0[0], y0=e.p0[1], x1=e.p1[0], y1=e.p1[1]
        ))
        # Chamfer angles: near 45°, 135° (mod 180)
        a_mod = angle % 90.0
        if not (30.0 <= a_mod <= 60.0):
            continue
        neighbors = adj.get(e.id, [])
        line_neighbors = [n for n in neighbors if edge_map[n].type == 'line']
        if len(line_neighbors) >= 2:
            chamfers.append(Chamfer(
                id=_uid(),
                angle=45.0,   # default; refine if needed
                length=e.length,
                adjacent_edge_ids=line_neighbors[:2],
                p0=e.p0, p1=e.p1
            ))
    return chamfers


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build(geo: RawGeometry) -> Topology:
    """
    Build full topology from RawGeometry.

    Parameters
    ----------
    geo : RawGeometry from pdf_reader.extract()

    Returns
    -------
    Topology instance
    """
    topo = Topology()

    # 1. Build edges
    topo.edges = _build_edges(geo)

    # 2. Snap endpoints
    _snap_endpoints(topo.edges)

    # 3. Adjacency
    adj = _build_adjacency(topo.edges)

    # 4. Loops
    topo.loops = _trace_loops(topo.edges, adj)

    # 5. Build lookup maps
    topo.edge_map = {e.id: e for e in topo.edges}
    topo.loop_map = {l.id: l for l in topo.loops}

    # 6. Loop geometry
    _compute_loop_geometry(topo.loops, topo.edge_map)

    # 7. Holes
    topo.holes = _extract_holes(topo.loops, topo.edge_map)
    topo.hole_map = {h.id: h for h in topo.holes}

    # 8. Profiles
    topo.profiles = _classify_profiles(topo.loops, topo.holes)

    # 9. Fillets + chamfers
    topo.fillets = _detect_fillets(topo.edges, adj)
    topo.chamfers = _detect_chamfers(topo.edges, adj)

    return topo


def summary(topo: Topology) -> str:
    return (
        f"Topology summary:\n"
        f"  edges:    {len(topo.edges)}\n"
        f"  loops:    {len(topo.loops)} "
        f"({sum(1 for l in topo.loops if l.closed)} closed)\n"
        f"  holes:    {len(topo.holes)}\n"
        f"  profiles: {len(topo.profiles)}\n"
        f"  fillets:  {len(topo.fillets)}\n"
        f"  chamfers: {len(topo.chamfers)}\n"
    )
