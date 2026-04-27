"""
machining_rules.py — Phase 5
Deterministic machining DFM checks.
All inputs in mm. Returns List[Issue].
"""

import math
import uuid
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple

from src.geometry.topology_builder import Topology, Hole, Edge, Fillet
from src.geometry.dimension_parser import DimensionMap, HoleCallout


# ---------------------------------------------------------------------------
# Issue schema
# ---------------------------------------------------------------------------

@dataclass
class Issue:
    id: str
    rule: str
    severity: str           # 'error' | 'warning' | 'info'
    location: Optional[Tuple[float, float]]
    description: str
    recommendation: str


def _issue(rule, severity, loc, desc, rec) -> Issue:
    return Issue(
        id=str(uuid.uuid4())[:8],
        rule=rule,
        severity=severity,
        location=loc,
        description=desc,
        recommendation=rec,
    )


# ---------------------------------------------------------------------------
# Thresholds (all mm unless noted)
# ---------------------------------------------------------------------------

class MachiningThresholds:
    min_hole_to_edge_ratio: float   = 1.5   # × hole diameter
    min_hole_to_hole_ratio: float   = 2.0   # × hole diameter (centre-to-centre)
    min_fillet_radius:      float   = 0.5   # mm
    min_internal_corner_r:  float   = 0.5   # mm
    max_pocket_depth_ratio: float   = 4.0   # depth / width
    min_tool_radius:        float   = 0.5   # mm
    min_wall_thickness:     float   = 1.0   # mm
    small_hole_diameter:    float   = 1.0   # mm — flag holes smaller than this
    max_aspect_hole:        float   = 10.0  # depth / diameter
    draft_angle_min_deg:    float   = 1.0   # degrees — for injection/casting
    undercut_angle_tol:     float   = 2.0   # degrees — near-vertical re-entrant


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _uid() -> str:
    return str(uuid.uuid4())[:8]

def _dist2d(a: Tuple, b: Tuple) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])

def _edge_midpoint(e: Edge) -> Tuple[float, float]:
    return ((e.p0[0] + e.p1[0]) / 2.0, (e.p0[1] + e.p1[1]) / 2.0)

def _point_to_segment_dist(p: Tuple, a: Tuple, b: Tuple) -> float:
    """Shortest distance from point p to line segment a-b."""
    ax, ay = a; bx, by = b; px, py = p
    dx, dy = bx - ax, by - ay
    if dx == 0 and dy == 0:
        return _dist2d(p, a)
    t = ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)
    t = max(0.0, min(1.0, t))
    nx, ny = ax + t * dx, ay + t * dy
    return _dist2d(p, (nx, ny))

def _hole_to_edge_dist(hole: Hole, e: Edge) -> float:
    """Approximate min distance from hole centre to an edge."""
    if e.type == 'line':
        ref = e.geometry_ref
        d = _point_to_segment_dist(
            (hole.cx, hole.cy),
            (ref['x0'], ref['y0']),
            (ref['x1'], ref['y1'])
        )
        return d - hole.r
    elif e.type == 'arc':
        ref = e.geometry_ref
        d = _dist2d((hole.cx, hole.cy), (ref['cx'], ref['cy']))
        return abs(d - ref['r']) - hole.r
    elif e.type == 'circle':
        ref = e.geometry_ref
        d = _dist2d((hole.cx, hole.cy), (ref['cx'], ref['cy']))
        return d - hole.r - ref['r']
    else:
        # polyline: check each segment
        pts = e.geometry_ref.get('points', [])
        if not pts:
            return float('inf')
        min_d = float('inf')
        for i in range(len(pts) - 1):
            d = _point_to_segment_dist((hole.cx, hole.cy), pts[i], pts[i+1])
            min_d = min(min_d, d)
        return min_d - hole.r

def _loop_width(loop_id: str, topo: Topology) -> float:
    """Approximate width of a loop as min(bbox_w, bbox_h)."""
    lp = topo.loop_map.get(loop_id)
    if not lp:
        return 0.0
    x0, y0, x1, y1 = lp.bbox
    return min(abs(x1 - x0), abs(y1 - y0))

def _line_angle_deg(e: Edge) -> float:
    """Angle of line edge from +X axis, in [0, 180)."""
    dx = e.p1[0] - e.p0[0]
    dy = e.p1[1] - e.p0[1]
    return math.degrees(math.atan2(dy, dx)) % 180.0

def _wall_thickness_between_holes(h1: Hole, h2: Hole) -> float:
    """Centre-to-centre distance minus both radii = wall thickness."""
    return _dist2d((h1.cx, h1.cy), (h2.cx, h2.cy)) - h1.r - h2.r

def _wall_thickness_hole_to_edge(hole: Hole, e: Edge) -> float:
    return _hole_to_edge_dist(hole, e)


# ---------------------------------------------------------------------------
# Rule 1 — Hole to edge spacing
# ---------------------------------------------------------------------------

def check_hole_to_edge_spacing(
    topo: Topology,
    dm: DimensionMap,
    th: MachiningThresholds = MachiningThresholds()
) -> List[Issue]:
    issues = []
    # Build set of edge ids that belong to holes (skip self)
    hole_edge_ids = {h.edge_id for h in topo.holes}

    for hole in topo.holes:
        min_clearance = th.min_hole_to_edge_ratio * hole.diameter
        for e in topo.edges:
            if e.id == hole.edge_id:
                continue
            if e.id in hole_edge_ids:
                continue
            if e.type not in ('line', 'arc', 'polyline'):
                continue
            gap = _hole_to_edge_dist(hole, e)
            if gap < 0:
                gap = 0.0
            if gap < min_clearance:
                issues.append(_issue(
                    rule='MACH-001',
                    severity='error',
                    loc=(hole.cx, hole.cy),
                    desc=(
                        f"Hole Ø{hole.diameter:.2f}mm at ({hole.cx:.1f},{hole.cy:.1f}) "
                        f"is {gap:.2f}mm from a part edge "
                        f"(minimum {min_clearance:.2f}mm = {th.min_hole_to_edge_ratio}× diameter)."
                    ),
                    rec=(
                        f"Increase edge clearance to at least {min_clearance:.2f}mm, "
                        f"or reduce hole diameter."
                    ),
                ))
                break  # one issue per hole
    return issues


# ---------------------------------------------------------------------------
# Rule 2 — Hole to hole spacing
# ---------------------------------------------------------------------------

def check_hole_to_hole_spacing(
    topo: Topology,
    dm: DimensionMap,
    th: MachiningThresholds = MachiningThresholds()
) -> List[Issue]:
    issues = []
    holes = topo.holes
    reported = set()

    for i, h1 in enumerate(holes):
        for j, h2 in enumerate(holes):
            if j <= i:
                continue
            pair = (h1.id, h2.id)
            if pair in reported:
                continue
            wall = _wall_thickness_between_holes(h1, h2)
            # Use the smaller hole's diameter for the ratio check
            ref_d = min(h1.diameter, h2.diameter)
            min_wall = th.min_hole_to_hole_ratio * ref_d
            if wall < min_wall:
                reported.add(pair)
                issues.append(_issue(
                    rule='MACH-002',
                    severity='error',
                    loc=((h1.cx + h2.cx) / 2, (h1.cy + h2.cy) / 2),
                    desc=(
                        f"Wall between holes Ø{h1.diameter:.2f} and Ø{h2.diameter:.2f} "
                        f"is {wall:.2f}mm (minimum {min_wall:.2f}mm = "
                        f"{th.min_hole_to_hole_ratio}× smaller diameter)."
                    ),
                    rec=(
                        f"Increase centre-to-centre spacing so wall is "
                        f"≥{min_wall:.2f}mm, or reduce hole diameters."
                    ),
                ))
    return issues


# ---------------------------------------------------------------------------
# Rule 3 — Thin wall detection (hole-to-edge)
# ---------------------------------------------------------------------------

def check_thin_walls(
    topo: Topology,
    dm: DimensionMap,
    th: MachiningThresholds = MachiningThresholds()
) -> List[Issue]:
    issues = []
    hole_edge_ids = {h.edge_id for h in topo.holes}

    for hole in topo.holes:
        for e in topo.edges:
            if e.id == hole.edge_id or e.id in hole_edge_ids:
                continue
            if e.type not in ('line', 'arc', 'polyline'):
                continue
            wall = _hole_to_edge_dist(hole, e)
            if 0 < wall < th.min_wall_thickness:
                issues.append(_issue(
                    rule='MACH-003',
                    severity='warning',
                    loc=(hole.cx, hole.cy),
                    desc=(
                        f"Thin wall {wall:.2f}mm near hole Ø{hole.diameter:.2f}mm "
                        f"at ({hole.cx:.1f},{hole.cy:.1f}) "
                        f"(minimum wall {th.min_wall_thickness:.2f}mm)."
                    ),
                    rec=(
                        f"Increase wall thickness to ≥{th.min_wall_thickness:.2f}mm "
                        f"or relocate hole."
                    ),
                ))
                break
    return issues


# ---------------------------------------------------------------------------
# Rule 4 — Fillet radius too small
# ---------------------------------------------------------------------------

def check_fillet_radius(
    topo: Topology,
    dm: DimensionMap,
    th: MachiningThresholds = MachiningThresholds()
) -> List[Issue]:
    issues = []
    for f in topo.fillets:
        if f.r < th.min_fillet_radius:
            issues.append(_issue(
                rule='MACH-004',
                severity='warning',
                loc=(f.cx, f.cy),
                desc=(
                    f"Fillet radius R{f.r:.2f}mm at ({f.cx:.1f},{f.cy:.1f}) "
                    f"is below minimum {th.min_fillet_radius:.2f}mm."
                ),
                rec=(
                    f"Increase fillet radius to ≥{th.min_fillet_radius:.2f}mm "
                    f"to avoid tool breakage and stress concentration."
                ),
            ))
    return issues


# ---------------------------------------------------------------------------
# Rule 5 — Sharp internal corners (no radius)
# ---------------------------------------------------------------------------

def check_sharp_internal_corners(
    topo: Topology,
    dm: DimensionMap,
    th: MachiningThresholds = MachiningThresholds()
) -> List[Issue]:
    """
    Flag corners where two line edges meet at <90° with no fillet arc between.
    We detect these by looking at adjacent line pairs in closed loops that
    share an endpoint but have no arc neighbour in the adjacency graph.
    """
    issues = []
    fillet_centres = {(round(f.cx, 2), round(f.cy, 2)) for f in topo.fillets}

    # Build adjacency for lines only
    line_edges = [e for e in topo.edges if e.type == 'line']
    SNAP = 0.5  # mm

    def shared_endpoint(e1, e2):
        for pa in [e1.p0, e1.p1]:
            for pb in [e2.p0, e2.p1]:
                if _dist2d(pa, pb) <= SNAP:
                    return pa
        return None

    reported = set()
    for i, e1 in enumerate(line_edges):
        for j, e2 in enumerate(line_edges):
            if j <= i:
                continue
            pt = shared_endpoint(e1, e2)
            if pt is None:
                continue
            key = (round(pt[0], 1), round(pt[1], 1))
            if key in reported:
                continue

            # Compute interior angle
            def vec_from(edge, pivot):
                if _dist2d(edge.p0, pivot) < SNAP:
                    return (edge.p1[0] - pivot[0], edge.p1[1] - pivot[1])
                return (edge.p0[0] - pivot[0], edge.p0[1] - pivot[1])

            v1 = vec_from(e1, pt)
            v2 = vec_from(e2, pt)
            mag1 = math.hypot(*v1)
            mag2 = math.hypot(*v2)
            if mag1 < 1e-9 or mag2 < 1e-9:
                continue
            cos_a = (v1[0]*v2[0] + v1[1]*v2[1]) / (mag1 * mag2)
            cos_a = max(-1.0, min(1.0, cos_a))
            angle_deg = math.degrees(math.acos(cos_a))

            # Internal corner: angle < 90° and no fillet nearby
            if angle_deg < 89.0:
                # Check if a fillet arc exists near this corner
                near_fillet = any(
                    _dist2d(pt, fc) < 5.0 for fc in fillet_centres
                )
                if not near_fillet:
                    reported.add(key)
                    issues.append(_issue(
                        rule='MACH-005',
                        severity='error',
                        loc=pt,
                        desc=(
                            f"Sharp internal corner ({angle_deg:.1f}°) at "
                            f"({pt[0]:.1f},{pt[1]:.1f}) with no fillet radius."
                        ),
                        rec=(
                            f"Add internal fillet radius ≥{th.min_internal_corner_r:.2f}mm "
                            f"to allow tool clearance."
                        ),
                    ))
    return issues


# ---------------------------------------------------------------------------
# Rule 6 — Pocket depth vs tool reach
# ---------------------------------------------------------------------------

def check_pocket_depth(
    topo: Topology,
    dm: DimensionMap,
    th: MachiningThresholds = MachiningThresholds()
) -> List[Issue]:
    """
    For pocket loops: compare inferred depth (from hole callout depth or
    loop bbox height) against pocket width.
    """
    issues = []
    pocket_profiles = [p for p in topo.profiles if p.type == 'pocket']

    for prof in pocket_profiles:
        loop = topo.loop_map.get(prof.loop_id)
        if not loop:
            continue
        x0, y0, x1, y1 = loop.bbox
        width = min(abs(x1 - x0), abs(y1 - y0))
        if width < 0.01:
            continue

        # Try to get depth from a hole callout whose location is inside bbox
        depth = 0.0
        for hc in dm.hole_callouts:
            lx, ly = hc.location
            if x0 <= lx <= x1 and y0 <= ly <= y1 and hc.depth > 0:
                depth = hc.depth
                break

        if depth == 0.0:
            continue  # can't infer depth — skip

        ratio = depth / width
        if ratio > th.max_pocket_depth_ratio:
            issues.append(_issue(
                rule='MACH-006',
                severity='warning',
                loc=loop.centroid,
                desc=(
                    f"Pocket depth {depth:.2f}mm / width {width:.2f}mm = "
                    f"ratio {ratio:.1f} exceeds maximum {th.max_pocket_depth_ratio:.1f}."
                ),
                rec=(
                    f"Reduce pocket depth or increase pocket width. "
                    f"Depth-to-width ratio should be ≤{th.max_pocket_depth_ratio:.1f} "
                    f"for standard end-mill reach."
                ),
            ))
    return issues


# ---------------------------------------------------------------------------
# Rule 7 — Minimum tool radius vs internal corner radius
# ---------------------------------------------------------------------------

def check_tool_radius(
    topo: Topology,
    dm: DimensionMap,
    th: MachiningThresholds = MachiningThresholds()
) -> List[Issue]:
    issues = []
    for f in topo.fillets:
        if f.r < th.min_tool_radius:
            issues.append(_issue(
                rule='MACH-007',
                severity='error',
                loc=(f.cx, f.cy),
                desc=(
                    f"Internal corner radius R{f.r:.2f}mm at ({f.cx:.1f},{f.cy:.1f}) "
                    f"is below minimum tool radius {th.min_tool_radius:.2f}mm."
                ),
                rec=(
                    f"Increase corner radius to ≥{th.min_tool_radius:.2f}mm "
                    f"(= smallest available end-mill radius)."
                ),
            ))
    return issues


# ---------------------------------------------------------------------------
# Rule 8 — Small hole diameter (drill manufacturability)
# ---------------------------------------------------------------------------

def check_small_holes(
    topo: Topology,
    dm: DimensionMap,
    th: MachiningThresholds = MachiningThresholds()
) -> List[Issue]:
    issues = []
    for hole in topo.holes:
        if hole.diameter < th.small_hole_diameter:
            issues.append(_issue(
                rule='MACH-008',
                severity='warning',
                loc=(hole.cx, hole.cy),
                desc=(
                    f"Hole Ø{hole.diameter:.2f}mm at ({hole.cx:.1f},{hole.cy:.1f}) "
                    f"is smaller than minimum recommended diameter "
                    f"{th.small_hole_diameter:.2f}mm."
                ),
                rec=(
                    f"Increase hole diameter to ≥{th.small_hole_diameter:.2f}mm "
                    f"or confirm micro-drill availability."
                ),
            ))
    return issues


# ---------------------------------------------------------------------------
# Rule 9 — High aspect ratio holes (depth / diameter)
# ---------------------------------------------------------------------------

def check_hole_aspect_ratio(
    topo: Topology,
    dm: DimensionMap,
    th: MachiningThresholds = MachiningThresholds()
) -> List[Issue]:
    issues = []
    for hc in dm.hole_callouts:
        if hc.depth <= 0 or hc.diameter <= 0:
            continue
        ratio = hc.depth / hc.diameter
        if ratio > th.max_aspect_hole:
            issues.append(_issue(
                rule='MACH-009',
                severity='warning',
                loc=hc.location,
                desc=(
                    f"Hole Ø{hc.diameter:.2f}mm depth {hc.depth:.2f}mm "
                    f"has aspect ratio {ratio:.1f}:1 "
                    f"(max recommended {th.max_aspect_hole:.0f}:1)."
                ),
                rec=(
                    f"Reduce hole depth or increase diameter. "
                    f"High aspect ratios require special long-reach drills "
                    f"and increase tool breakage risk."
                ),
            ))
    return issues


# ---------------------------------------------------------------------------
# Rule 10 — Draft angle violations (inferred from near-vertical lines)
# ---------------------------------------------------------------------------

def check_draft_angles(
    topo: Topology,
    dm: DimensionMap,
    th: MachiningThresholds = MachiningThresholds()
) -> List[Issue]:
    """
    In a 2D drawing, vertical walls project as vertical lines.
    Lines within draft_angle_min_deg of vertical are flagged if the part
    appears to be cast/moulded (inferred from material text).
    Only applies when material suggests casting/moulding.
    """
    issues = []
    mat = dm.title_block.material.lower()
    casting_keywords = ('cast', 'mould', 'mold', 'die cast', 'investment', 'sand')
    if not any(kw in mat for kw in casting_keywords):
        return issues  # not applicable

    for e in topo.edges:
        if e.type != 'line':
            continue
        angle = _line_angle_deg(e)
        # Near-vertical: angle close to 90°
        dist_from_90 = abs(angle - 90.0)
        if dist_from_90 < th.draft_angle_min_deg:
            issues.append(_issue(
                rule='MACH-010',
                severity='warning',
                loc=_edge_midpoint(e),
                desc=(
                    f"Near-vertical wall (angle {angle:.1f}°) detected on casting/moulding. "
                    f"Draft angle is {dist_from_90:.2f}° "
                    f"(minimum {th.draft_angle_min_deg:.1f}°)."
                ),
                rec=(
                    f"Add minimum {th.draft_angle_min_deg:.1f}° draft to all "
                    f"vertical walls to allow part ejection."
                ),
            ))
    return issues


# ---------------------------------------------------------------------------
# Rule 11 — Undercut detection (2.5D inference)
# ---------------------------------------------------------------------------

def check_undercuts(
    topo: Topology,
    dm: DimensionMap,
    th: MachiningThresholds = MachiningThresholds()
) -> List[Issue]:
    """
    2.5D undercut inference: an undercut exists when a re-entrant feature
    is detected — i.e. a loop whose centroid lies outside the outer profile
    bbox but shares an edge endpoint with the outer profile.
    Also flag arcs that curve inward (concave toward the interior).
    """
    issues = []

    # Find outer profile loop
    outer_prof = next((p for p in topo.profiles if p.type == 'outer_profile'), None)
    if not outer_prof:
        return issues
    outer_loop = topo.loop_map.get(outer_prof.loop_id)
    if not outer_loop:
        return issues

    ox0, oy0, ox1, oy1 = outer_loop.bbox

    # Flag any arc edge whose centre is OUTSIDE the outer profile bbox
    # — suggests an outward-facing groove (undercut in 2.5D)
    for e in topo.edges:
        if e.type != 'arc':
            continue
        ref = e.geometry_ref
        cx, cy = ref['cx'], ref['cy']
        span = (ref['a1'] - ref['a0']) % 360.0
        if span > 180.0:
            continue  # major arc — likely outer contour, skip
        # Arc centre outside outer bbox → potential undercut
        if not (ox0 <= cx <= ox1 and oy0 <= cy <= oy1):
            issues.append(_issue(
                rule='MACH-011',
                severity='warning',
                loc=(cx, cy),
                desc=(
                    f"Potential undercut: arc R{ref['r']:.2f}mm centred at "
                    f"({cx:.1f},{cy:.1f}) appears to be re-entrant. "
                    f"Cannot be machined from a single setup direction."
                ),
                rec=(
                    "Redesign feature to eliminate undercut, or plan "
                    "additional fixturing/setup for this feature."
                ),
            ))
    return issues


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_all(
    topo: Topology,
    dm: DimensionMap,
    thresholds: MachiningThresholds = None
) -> List[Issue]:
    """
    Run all machining DFM rules.

    Parameters
    ----------
    topo       : Topology from topology_builder.build()
    dm         : DimensionMap from dimension_parser.parse()
    thresholds : MachiningThresholds (uses defaults if None)

    Returns
    -------
    List[Issue]
    """
    th = thresholds or MachiningThresholds()
    issues: List[Issue] = []
    issues += check_hole_to_edge_spacing(topo, dm, th)
    issues += check_hole_to_hole_spacing(topo, dm, th)
    issues += check_thin_walls(topo, dm, th)
    issues += check_fillet_radius(topo, dm, th)
    issues += check_sharp_internal_corners(topo, dm, th)
    issues += check_pocket_depth(topo, dm, th)
    issues += check_tool_radius(topo, dm, th)
    issues += check_small_holes(topo, dm, th)
    issues += check_hole_aspect_ratio(topo, dm, th)
    issues += check_draft_angles(topo, dm, th)
    issues += check_undercuts(topo, dm, th)
    return issues
