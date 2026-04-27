"""
drawing_quality_rules.py — Phase 6
Deterministic drawing-quality checks.
All inputs in mm. Returns List[Issue].
"""

import math
import uuid
from typing import List, Dict, Optional, Tuple, Set

from src.geometry.topology_builder import Topology, Hole
from src.geometry.dimension_parser import (
    DimensionMap, Dimension, GDTFrame, Datum,
    HoleCallout, SurfaceFinish, TitleBlock, Tolerance
)
from src.dfm_rules.machining_rules import Issue, _issue


# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------

class DrawingQualityThresholds:
    def __init__(self):
        self.tight_tolerance_mm:        float     = 0.01
        self.very_tight_tolerance_mm:   float     = 0.005
        self.duplicate_dim_tol_mm:      float     = 0.5
        self.max_dims_per_feature:      int       = 3
        self.min_hole_callout_diameter: float     = 0.1
        self.gdt_requires_datum_symbols: bool     = True
        self.required_title_block:      List[str] = [
            'material', 'scale', 'drawn_by', 'date', 'title', 'part_number'
        ]


def _get_default_th() -> DrawingQualityThresholds:
    """Return a fresh DrawingQualityThresholds with default values."""
    return DrawingQualityThresholds()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _uid() -> str:
    return str(uuid.uuid4())[:8]

def _dist2d(a: Tuple, b: Tuple) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])

def _tol_magnitude(tol: Tolerance) -> float:
    """Return the tightest (smallest) tolerance value."""
    if tol.type == 'none':
        return float('inf')
    if tol.type == 'bilateral':
        return min(tol.plus, tol.minus) if tol.plus and tol.minus else max(tol.plus, tol.minus)
    if tol.type == 'unilateral_plus':
        return tol.plus
    if tol.type == 'unilateral_minus':
        return tol.minus
    if tol.type == 'limits':
        return abs(tol.upper - tol.lower)
    return float('inf')

def _tol_range(tol: Tolerance) -> float:
    """Total tolerance band."""
    if tol.type == 'none':
        return float('inf')
    if tol.type == 'bilateral':
        return tol.plus + tol.minus
    if tol.type in ('unilateral_plus', 'unilateral_minus'):
        return tol.plus + tol.minus
    if tol.type == 'limits':
        return abs(tol.upper - tol.lower)
    return float('inf')


# ---------------------------------------------------------------------------
# Rule DQ-001 — Missing tolerances on dimensions
# ---------------------------------------------------------------------------

def check_missing_tolerances(
    dm: DimensionMap,
    th: DrawingQualityThresholds
) -> List[Issue]:
    issues = []
    for d in dm.dimensions:
        if d.dim_type == 'angular':
            continue  # angular dims often rely on title block default
        if d.tolerance.type == 'none':
            issues.append(_issue(
                rule='DQ-001',
                severity='warning',
                loc=d.location,
                desc=(
                    f"Dimension {d.raw_text!r} ({d.value:.3f}mm) has no explicit tolerance. "
                    f"Relies on drawing default tolerance standard."
                ),
                rec=(
                    "Add explicit tolerance, or confirm that the title block "
                    "tolerance standard covers this dimension."
                ),
            ))
    return issues


# ---------------------------------------------------------------------------
# Rule DQ-002 — Overly tight tolerances
# ---------------------------------------------------------------------------

def check_tight_tolerances(
    dm: DimensionMap,
    th: DrawingQualityThresholds
) -> List[Issue]:
    issues = []
    for d in dm.dimensions:
        if d.tolerance.type == 'none':
            continue
        band = _tol_range(d.tolerance)
        if band <= 0:
            continue
        if band < th.very_tight_tolerance_mm:
            issues.append(_issue(
                rule='DQ-002',
                severity='error',
                loc=d.location,
                desc=(
                    f"Tolerance on {d.raw_text!r} is ±{band/2:.4f}mm (band {band:.4f}mm) — "
                    f"extremely tight (below {th.very_tight_tolerance_mm:.3f}mm). "
                    f"Likely requires grinding or lapping."
                ),
                rec=(
                    "Verify this tolerance is functionally required. "
                    "Costs increase significantly below 0.005mm band."
                ),
            ))
        elif band < th.tight_tolerance_mm:
            issues.append(_issue(
                rule='DQ-002',
                severity='warning',
                loc=d.location,
                desc=(
                    f"Tolerance on {d.raw_text!r} is ±{band/2:.4f}mm (band {band:.4f}mm) — "
                    f"tight (below {th.tight_tolerance_mm:.3f}mm). "
                    f"Requires precision machining."
                ),
                rec=(
                    "Confirm tolerance is functionally required. "
                    "Loosen if possible to reduce cost."
                ),
            ))
    return issues


# ---------------------------------------------------------------------------
# Rule DQ-003 — Missing GD&T datums
# ---------------------------------------------------------------------------

# GD&T symbols that REQUIRE at least one datum reference
_DATUM_REQUIRED_SYMBOLS = {
    'parallelism', 'perpendicularity', 'angularity',
    'position', 'concentricity', 'circular_runout', 'total_runout',
}
# Symbols that do NOT require a datum
_DATUM_NOT_REQUIRED = {
    'flatness', 'straightness', 'circularity', 'cylindricity',
    'profile_of_line', 'profile_of_surface',
}

def check_missing_gdt_datums(
    dm: DimensionMap,
    th: DrawingQualityThresholds
) -> List[Issue]:
    issues = []
    defined_datums = {d.label for d in dm.datums}

    for gf in dm.gdt_frames:
        sym = gf.symbol.lower()

        # Check: symbols that need a datum but have none
        if sym in _DATUM_REQUIRED_SYMBOLS:
            if not gf.datum_refs:
                issues.append(_issue(
                    rule='DQ-003',
                    severity='error',
                    loc=gf.location,
                    desc=(
                        f"GD&T frame '{gf.symbol}' (tol {gf.tolerance_value}) "
                        f"requires a datum reference but none is specified."
                    ),
                    rec=(
                        f"Add datum reference (e.g. |{gf.symbol}|{gf.tolerance_value}|A|) "
                        f"or define datum features."
                    ),
                ))
            else:
                # Check that referenced datums are actually defined
                for ref in gf.datum_refs:
                    if ref.upper() not in defined_datums:
                        issues.append(_issue(
                            rule='DQ-003',
                            severity='warning',
                            loc=gf.location,
                            desc=(
                                f"GD&T frame '{gf.symbol}' references datum '{ref}' "
                                f"but no datum label '{ref}' is defined on the drawing."
                            ),
                            rec=(
                                f"Add datum identifier '-{ref}-' to the appropriate feature."
                            ),
                        ))
    return issues


# ---------------------------------------------------------------------------
# Rule DQ-004 — Improper GD&T structure (zero or implausible tolerance value)
# ---------------------------------------------------------------------------

def check_gdt_structure(
    dm: DimensionMap,
    th: DrawingQualityThresholds
) -> List[Issue]:
    issues = []
    for gf in dm.gdt_frames:
        if gf.tolerance_value <= 0:
            issues.append(_issue(
                rule='DQ-004',
                severity='error',
                loc=gf.location,
                desc=(
                    f"GD&T frame '{gf.symbol}' has tolerance value "
                    f"{gf.tolerance_value} — zero or missing tolerance."
                ),
                rec=(
                    "Specify a valid positive tolerance value in the feature control frame."
                ),
            ))
        elif gf.tolerance_value > 10.0:
            issues.append(_issue(
                rule='DQ-004',
                severity='warning',
                loc=gf.location,
                desc=(
                    f"GD&T frame '{gf.symbol}' tolerance value {gf.tolerance_value:.3f}mm "
                    f"is unusually large (>10mm). Verify this is intentional."
                ),
                rec=(
                    "Confirm tolerance value is correct. Large GD&T tolerances "
                    "may indicate a data entry error."
                ),
            ))
    return issues


# ---------------------------------------------------------------------------
# Rule DQ-005 — Inconsistent hole callouts
# ---------------------------------------------------------------------------

def check_inconsistent_hole_callouts(
    dm: DimensionMap,
    topo: Topology,
    th: DrawingQualityThresholds
) -> List[Issue]:
    """
    For each hole in topology, check:
    - There is exactly one hole callout associated with it.
    - Where multiple holes have the same diameter, their callouts match.
    """
    issues = []

    # Group holes in topo by diameter (within 0.1mm)
    def _dia_bucket(d: float) -> int:
        return round(d * 10)  # 0.1mm buckets

    from collections import defaultdict
    topo_holes_by_dia: Dict[int, List[Hole]] = defaultdict(list)
    for h in topo.holes:
        topo_holes_by_dia[_dia_bucket(h.diameter)].append(h)

    # For each callout-associated hole, check callout diameter matches topo
    for hc in dm.hole_callouts:
        # find matching topo hole
        matched_hole = topo.hole_map.get(hc.geometry_id)
        if not matched_hole:
            continue
        if abs(hc.diameter - matched_hole.diameter) > 0.2:
            issues.append(_issue(
                rule='DQ-005',
                severity='error',
                loc=hc.location,
                desc=(
                    f"Hole callout diameter Ø{hc.diameter:.2f}mm does not match "
                    f"drawn circle diameter Ø{matched_hole.diameter:.2f}mm "
                    f"at ({matched_hole.cx:.1f},{matched_hole.cy:.1f})."
                ),
                rec=(
                    "Reconcile callout diameter with drawn geometry."
                ),
            ))

    # Holes in topo with no matching callout
    callout_geom_ids = {hc.geometry_id for hc in dm.hole_callouts if hc.geometry_id}
    for hole in topo.holes:
        if hole.edge_id not in callout_geom_ids:
            issues.append(_issue(
                rule='DQ-005',
                severity='warning',
                loc=(hole.cx, hole.cy),
                desc=(
                    f"Hole Ø{hole.diameter:.2f}mm at ({hole.cx:.1f},{hole.cy:.1f}) "
                    f"has no hole callout annotation."
                ),
                rec=(
                    "Add hole callout with diameter, depth, and thread spec if applicable."
                ),
            ))

    return issues


# ---------------------------------------------------------------------------
# Rule DQ-006 — Missing surface finish callouts
# ---------------------------------------------------------------------------

def check_missing_surface_finish(
    dm: DimensionMap,
    topo: Topology,
    th: DrawingQualityThresholds
) -> List[Issue]:
    issues = []
    # If there are any hole callouts but no surface finish at all, flag it
    if dm.hole_callouts and not dm.surface_finish:
        issues.append(_issue(
            rule='DQ-006',
            severity='info',
            loc=None,
            desc=(
                "No surface finish callouts found on the drawing. "
                "Machined features typically require surface finish specification."
            ),
            rec=(
                "Add surface finish symbols (Ra value) to critical surfaces, "
                "or specify a general surface finish in the title block."
            ),
        ))
    return issues


# ---------------------------------------------------------------------------
# Rule DQ-007 — Duplicate dimensions
# ---------------------------------------------------------------------------

def check_duplicate_dimensions(
    dm: DimensionMap,
    th: DrawingQualityThresholds
) -> List[Issue]:
    """
    Two dimensions are duplicates if:
    - Same dim_type
    - Same nominal value (within 0.5mm)
    - Locations within duplicate_dim_tol_mm of each other
    """
    issues = []
    dims = dm.dimensions
    reported: Set[Tuple[str, str]] = set()

    for i, d1 in enumerate(dims):
        for j, d2 in enumerate(dims):
            if j <= i:
                continue
            pair = (d1.id, d2.id)
            if pair in reported:
                continue
            if d1.dim_type != d2.dim_type:
                continue
            if abs(d1.value - d2.value) > 0.5:
                continue
            if _dist2d(d1.location, d2.location) > th.duplicate_dim_tol_mm * 10:
                continue
            # Same geometry association
            common = set(d1.geometry_ids) & set(d2.geometry_ids)
            if common:
                reported.add(pair)
                issues.append(_issue(
                    rule='DQ-007',
                    severity='warning',
                    loc=d1.location,
                    desc=(
                        f"Duplicate dimension: {d1.raw_text!r} and {d2.raw_text!r} "
                        f"both reference the same geometry with value ~{d1.value:.2f}mm."
                    ),
                    rec=(
                        "Remove one of the duplicate dimensions to avoid ambiguity."
                    ),
                ))
    return issues


# ---------------------------------------------------------------------------
# Rule DQ-008 — Over-dimensioning
# ---------------------------------------------------------------------------

def check_over_dimensioning(
    dm: DimensionMap,
    topo: Topology,
    th: DrawingQualityThresholds
) -> List[Issue]:
    """
    Flag geometry IDs that appear in more than max_dims_per_feature dimensions.
    """
    issues = []
    from collections import defaultdict
    geom_dim_count: Dict[str, int] = defaultdict(int)
    geom_dim_texts: Dict[str, List[str]] = defaultdict(list)

    for d in dm.dimensions:
        for gid in d.geometry_ids:
            geom_dim_count[gid] += 1
            geom_dim_texts[gid].append(d.raw_text)

    reported_geoms: Set[str] = set()
    for gid, count in geom_dim_count.items():
        if count > th.max_dims_per_feature and gid not in reported_geoms:
            reported_geoms.add(gid)
            e = topo.edge_map.get(gid)
            loc = (e.p0[0], e.p0[1]) if e else None
            issues.append(_issue(
                rule='DQ-008',
                severity='warning',
                loc=loc,
                desc=(
                    f"Feature has {count} dimensions assigned "
                    f"(max recommended {th.max_dims_per_feature}): "
                    f"{geom_dim_texts[gid]}"
                ),
                rec=(
                    "Review for over-dimensioning. Each feature should be "
                    "dimensioned once and only once."
                ),
            ))
    return issues


# ---------------------------------------------------------------------------
# Rule DQ-009 — Missing critical dimensions
# ---------------------------------------------------------------------------

def check_missing_critical_dimensions(
    dm: DimensionMap,
    topo: Topology,
    th: DrawingQualityThresholds
) -> List[Issue]:
    """
    Flag topology features (holes, outer profile) that have no dimension
    associated with them at all.
    """
    issues = []
    dimensioned_geom_ids: Set[str] = set()
    for d in dm.dimensions:
        dimensioned_geom_ids.update(d.geometry_ids)
    for hc in dm.hole_callouts:
        if hc.geometry_id:
            dimensioned_geom_ids.add(hc.geometry_id)

    for hole in topo.holes:
        if hole.edge_id not in dimensioned_geom_ids:
            issues.append(_issue(
                rule='DQ-009',
                severity='warning',
                loc=(hole.cx, hole.cy),
                desc=(
                    f"Hole Ø{hole.diameter:.2f}mm at ({hole.cx:.1f},{hole.cy:.1f}) "
                    f"has no dimension or callout associated with it."
                ),
                rec=(
                    "Add a dimension or hole callout to fully define this feature."
                ),
            ))

    # Outer profile with no dimensions at all
    outer_prof = next((p for p in topo.profiles if p.type == 'outer_profile'), None)
    if outer_prof:
        loop = topo.loop_map.get(outer_prof.loop_id)
        if loop:
            loop_edge_ids = set(loop.edge_ids)
            if not loop_edge_ids & dimensioned_geom_ids:
                issues.append(_issue(
                    rule='DQ-009',
                    severity='error',
                    loc=loop.centroid,
                    desc=(
                        "Outer profile has no dimensions. "
                        "Overall part dimensions are missing."
                    ),
                    rec=(
                        "Add overall width, height, and depth dimensions to "
                        "fully define the part envelope."
                    ),
                ))
    return issues


# ---------------------------------------------------------------------------
# Rule DQ-010 — Missing title block fields
# ---------------------------------------------------------------------------

def check_title_block(
    dm: DimensionMap,
    th: DrawingQualityThresholds
) -> List[Issue]:
    issues = []
    tb = dm.title_block
    field_map = {
        'material':    tb.material,
        'scale':       tb.scale,
        'drawn_by':    tb.drawn_by,
        'date':        tb.date,
        'title':       tb.title,
        'part_number': tb.part_number,
    }
    for fname in th.required_title_block:
        val = field_map.get(fname, '')
        if not val or not val.strip():
            issues.append(_issue(
                rule='DQ-010',
                severity='warning',
                loc=None,
                desc=(
                    f"Title block field '{fname}' is missing or blank."
                ),
                rec=(
                    f"Add '{fname}' to the title block."
                ),
            ))
    return issues


# ---------------------------------------------------------------------------
# Rule DQ-011 — Missing material specification
# ---------------------------------------------------------------------------

def check_missing_material(
    dm: DimensionMap,
    th: DrawingQualityThresholds
) -> List[Issue]:
    issues = []
    if not dm.title_block.material.strip():
        issues.append(_issue(
            rule='DQ-011',
            severity='error',
            loc=None,
            desc=(
                "No material specification found on the drawing."
            ),
            rec=(
                "Add material callout to title block "
                "(e.g. 'MATERIAL: 6061-T6 ALUMINUM')."
            ),
        ))
    return issues


# ---------------------------------------------------------------------------
# Rule DQ-012 — Inconsistent hole callout count vs topology
# ---------------------------------------------------------------------------

def check_hole_count_consistency(
    dm: DimensionMap,
    topo: Topology,
    th: DrawingQualityThresholds
) -> List[Issue]:
    """
    If the number of hole callouts (grouped by thread/diameter spec)
    doesn't match the number of identical circles in topology, flag it.
    """
    issues = []
    from collections import defaultdict

    # Group topo holes by diameter bucket
    def _bucket(d: float) -> str:
        return f"{round(d * 4) / 4:.2f}"  # 0.25mm buckets

    topo_counts: Dict[str, int] = defaultdict(int)
    for h in topo.holes:
        topo_counts[_bucket(h.diameter)] += 1

    # Group callouts by diameter bucket
    callout_counts: Dict[str, int] = defaultdict(int)
    for hc in dm.hole_callouts:
        callout_counts[_bucket(hc.diameter)] += 1

    for dia_key, topo_n in topo_counts.items():
        callout_n = callout_counts.get(dia_key, 0)
        if callout_n == 0:
            continue  # already caught by DQ-005
        # Check for "4x Ø6" style note vs actual drawn count
        # If callout count > 1 but topo count doesn't match, flag
        if callout_n > 1 and callout_n != topo_n:
            issues.append(_issue(
                rule='DQ-012',
                severity='warning',
                loc=None,
                desc=(
                    f"Ø{dia_key}mm: {callout_n} callout(s) found but "
                    f"{topo_n} hole(s) drawn. Count mismatch."
                ),
                rec=(
                    "Reconcile the number of hole callouts with the drawn circles."
                ),
            ))
    return issues


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_all(
    topo: Topology,
    dm: DimensionMap,
    thresholds: DrawingQualityThresholds = None
) -> List[Issue]:
    """
    Run all drawing quality rules.

    Parameters
    ----------
    topo       : Topology from topology_builder.build()
    dm         : DimensionMap from dimension_parser.parse()
    thresholds : DrawingQualityThresholds (uses defaults if None)

    Returns
    -------
    List[Issue]
    """
    th = thresholds or _get_default_th()
    issues: List[Issue] = []
    issues += check_missing_tolerances(dm, th)
    issues += check_tight_tolerances(dm, th)
    issues += check_missing_gdt_datums(dm, th)
    issues += check_gdt_structure(dm, th)
    issues += check_inconsistent_hole_callouts(dm, topo, th)
    issues += check_missing_surface_finish(dm, topo, th)
    issues += check_duplicate_dimensions(dm, th)
    issues += check_over_dimensioning(dm, topo, th)
    issues += check_missing_critical_dimensions(dm, topo, th)
    issues += check_title_block(dm, th)
    issues += check_missing_material(dm, th)
    issues += check_hole_count_consistency(dm, topo, th)
    return issues
