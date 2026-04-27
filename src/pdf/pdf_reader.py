"""
pdf_reader.py — Phase 2
PDF vector extraction via PyMuPDF (fitz).
Returns RawGeometry dict for downstream modules.
"""

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import fitz  # PyMuPDF


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class RawLine:
    x0: float; y0: float; x1: float; y1: float
    layer: str = ""; color: Tuple = (0, 0, 0)
    width: float = 1.0

@dataclass
class RawArc:
    cx: float; cy: float; r: float
    a0: float; a1: float          # degrees, CCW from +X
    layer: str = ""; color: Tuple = (0, 0, 0)
    width: float = 1.0

@dataclass
class RawCircle:
    cx: float; cy: float; r: float
    layer: str = ""; color: Tuple = (0, 0, 0)
    width: float = 1.0
    filled: bool = False

@dataclass
class RawPolyline:
    points: List[Tuple[float, float]] = field(default_factory=list)
    closed: bool = False
    layer: str = ""; color: Tuple = (0, 0, 0)
    width: float = 1.0

@dataclass
class RawText:
    x: float; y: float
    text: str
    size: float = 10.0
    font: str = ""
    bbox: Tuple = (0.0, 0.0, 0.0, 0.0)

@dataclass
class RawGeometry:
    lines:     List[RawLine]     = field(default_factory=list)
    arcs:      List[RawArc]      = field(default_factory=list)
    circles:   List[RawCircle]   = field(default_factory=list)
    polylines: List[RawPolyline] = field(default_factory=list)
    texts:     List[RawText]     = field(default_factory=list)
    page_bounds: Tuple           = (0.0, 0.0, 0.0, 0.0)  # (x0,y0,x1,y1)
    page_width_mm: float         = 0.0
    page_height_mm: float        = 0.0


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PT_TO_MM = 25.4 / 72.0   # 1 pt = 0.3528 mm
ARC_TOLERANCE = 1e-4      # rad, used for full-circle detection


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _pt_to_mm(v: float) -> float:
    return v * PT_TO_MM

def _color_from_fitz(c) -> Tuple:
    """Normalize fitz color to (r,g,b) float tuple."""
    if c is None:
        return (0.0, 0.0, 0.0)
    if isinstance(c, (int, float)):
        g = float(c)
        return (g, g, g)
    if isinstance(c, (list, tuple)) and len(c) == 3:
        return tuple(float(x) for x in c)
    if isinstance(c, (list, tuple)) and len(c) == 1:
        g = float(c[0])
        return (g, g, g)
    return (0.0, 0.0, 0.0)

def _angle_deg(dx: float, dy: float) -> float:
    """Angle in degrees CCW from +X axis."""
    return math.degrees(math.atan2(dy, dx)) % 360.0

def _dist(x0, y0, x1, y1) -> float:
    return math.hypot(x1 - x0, y1 - y0)


# ---------------------------------------------------------------------------
# Bezier / curve decomposition
# ---------------------------------------------------------------------------

def _cubic_bezier_points(p0, p1, p2, p3, steps=16):
    """Sample a cubic Bezier at `steps` intervals. Returns list of (x,y)."""
    pts = []
    for i in range(steps + 1):
        t = i / steps
        mt = 1 - t
        x = mt**3*p0[0] + 3*mt**2*t*p1[0] + 3*mt*t**2*p2[0] + t**3*p3[0]
        y = mt**3*p0[1] + 3*mt**2*t*p1[1] + 3*mt*t**2*p2[1] + t**3*p3[1]
        pts.append((x, y))
    return pts

def _quad_bezier_points(p0, p1, p2, steps=12):
    """Sample a quadratic Bezier."""
    pts = []
    for i in range(steps + 1):
        t = i / steps
        mt = 1 - t
        x = mt**2*p0[0] + 2*mt*t*p1[0] + t**2*p2[0]
        y = mt**2*p0[1] + 2*mt*t*p1[1] + t**2*p2[1]
        pts.append((x, y))
    return pts


# ---------------------------------------------------------------------------
# Arc fitting from three points
# ---------------------------------------------------------------------------

def _fit_arc_from_3pts(p0, pmid, p1):
    """
    Fit a circle through three points.
    Returns (cx, cy, r) or None if collinear.
    """
    ax, ay = p0
    bx, by = pmid
    cx_, cy_ = p1
    D = 2 * (ax*(by - cy_) + bx*(cy_ - ay) + cx_*(ay - by))
    if abs(D) < 1e-10:
        return None
    ux = ((ax**2 + ay**2)*(by - cy_) + (bx**2 + by**2)*(cy_ - ay) + (cx_**2 + cy_**2)*(ay - by)) / D
    uy = ((ax**2 + ay**2)*(cx_ - bx) + (bx**2 + by**2)*(ax - cx_) + (cx_**2 + cy_**2)*(bx - ax)) / D
    r = math.hypot(ax - ux, ay - uy)
    return ux, uy, r

def _bezier_to_arc(pts, color, layer, width, geo: RawGeometry):
    """
    Attempt to interpret a sampled Bezier point list as an arc or circle.
    Falls back to polyline if not arc-like.
    """
    if len(pts) < 3:
        return
    p0, pmid, p1 = pts[0], pts[len(pts)//2], pts[-1]
    result = _fit_arc_from_3pts(p0, pmid, p1)
    if result is None:
        _add_polyline(pts, color, layer, width, closed=False, geo=geo)
        return
    cx, cy, r = result
    # Verify all sampled points lie on the circle within tolerance
    max_err = max(abs(math.hypot(px - cx, py - cy) - r) for px, py in pts)
    if max_err > r * 0.02 + 0.5:  # 2% of radius or 0.5pt
        _add_polyline(pts, color, layer, width, closed=False, geo=geo)
        return
    # Compute arc angles
    a0 = _angle_deg(pts[0][0] - cx, pts[0][1] - cy)
    a1 = _angle_deg(pts[-1][0] - cx, pts[-1][1] - cy)
    # Check if full circle
    if abs(math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1])) < r * 0.05:
        geo.circles.append(RawCircle(
            cx=_pt_to_mm(cx), cy=_pt_to_mm(cy), r=_pt_to_mm(r),
            layer=layer, color=color, width=width
        ))
    else:
        geo.arcs.append(RawArc(
            cx=_pt_to_mm(cx), cy=_pt_to_mm(cy), r=_pt_to_mm(r),
            a0=a0, a1=a1, layer=layer, color=color, width=width
        ))

def _add_polyline(pts, color, layer, width, closed, geo: RawGeometry):
    mm_pts = [(_pt_to_mm(x), _pt_to_mm(y)) for x, y in pts]
    geo.polylines.append(RawPolyline(
        points=mm_pts, closed=closed, layer=layer, color=color, width=width
    ))


# ---------------------------------------------------------------------------
# Path interpreter
# ---------------------------------------------------------------------------

def _interpret_path(path: dict, geo: RawGeometry):
    """
    Parse one fitz drawing path dict into RawGeometry entries.
    path keys: 'items', 'color', 'fill', 'width', 'closePath', 'rect', 'type'
    item types: 'l' line-to, 'm' move-to, 'c' cubic-bezier, 'qu' quad-bezier,
                're' rect, 'h' close
    """
    stroke_color = _color_from_fitz(path.get("color"))
    fill_color   = _color_from_fitz(path.get("fill"))
    width        = float(path.get("width") or 1.0)
    items        = path.get("items", [])
    layer        = ""

    # collect sub-paths (split on 'm' move-to)
    sub_paths = []
    current: list = []
    current_start = None

    for item in items:
        kind = item[0]
        if kind == "m":           # move-to
            if current:
                sub_paths.append((current, current_start))
            current = [item[1]]
            current_start = item[1]
        elif kind == "l":         # line-to
            if not current:
                current = [item[1]]
                current_start = item[1]
            current.append(item[2])
        elif kind == "c":         # cubic bezier: p1 p2 p3 (current[-1] is p0)
            if current:
                p0 = current[-1]
                pts = _cubic_bezier_points(p0, item[1], item[2], item[3])
                current.extend(pts[1:])
        elif kind == "qu":        # quadratic bezier
            if current:
                p0 = current[-1]
                pts = _quad_bezier_points(p0, item[1], item[2])
                current.extend(pts[1:])
        elif kind == "re":        # rectangle
            r = item[1]  # fitz.Rect
            rect_pts = [
                (r.x0, r.y0), (r.x1, r.y0),
                (r.x1, r.y1), (r.x0, r.y1), (r.x0, r.y0)
            ]
            sub_paths.append((rect_pts, (r.x0, r.y0)))
        elif kind == "h":         # close path
            if current and current_start is not None:
                current.append(current_start)
                sub_paths.append((current, current_start))
                current = []
                current_start = None

    if current:
        sub_paths.append((current, current_start))

    closed_path = path.get("closePath", False)

    for pts_raw, start in sub_paths:
        if len(pts_raw) < 2:
            continue
        # Determine if closed
        is_closed = closed_path or (
            abs(pts_raw[0][0] - pts_raw[-1][0]) < 1e-4 and
            abs(pts_raw[0][1] - pts_raw[-1][1]) < 1e-4
        )
        # Single line segment
        if len(pts_raw) == 2:
            p0, p1 = pts_raw
            geo.lines.append(RawLine(
                x0=_pt_to_mm(p0[0]), y0=_pt_to_mm(p0[1]),
                x1=_pt_to_mm(p1[0]), y1=_pt_to_mm(p1[1]),
                layer=layer, color=stroke_color, width=width
            ))
            continue
        # Try arc/circle fit; otherwise polyline
        _bezier_to_arc(pts_raw, stroke_color, layer, width, geo)


# ---------------------------------------------------------------------------
# Circle detection from repeated arc segments
# ---------------------------------------------------------------------------

def _merge_near_duplicate_circles(geo: RawGeometry, tol_mm=0.5):
    """Merge duplicate circles that differ by less than tol_mm in cx/cy/r."""
    merged = []
    used = [False] * len(geo.circles)
    for i, ci in enumerate(geo.circles):
        if used[i]:
            continue
        group = [ci]
        for j, cj in enumerate(geo.circles):
            if j <= i or used[j]:
                continue
            if (abs(ci.cx - cj.cx) < tol_mm and
                    abs(ci.cy - cj.cy) < tol_mm and
                    abs(ci.r - cj.r) < tol_mm):
                group.append(cj)
                used[j] = True
        used[i] = True
        # Keep the one with max occurrences (first)
        merged.append(group[0])
    geo.circles = merged


# ---------------------------------------------------------------------------
# Text extraction
# ---------------------------------------------------------------------------

def _extract_texts(page: fitz.Page, geo: RawGeometry):
    """Extract all text spans from page with position and font info."""
    blocks = page.get_text("rawdict", flags=fitz.TEXT_PRESERVE_WHITESPACE)["blocks"]
    for block in blocks:
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                txt = span.get("text", "").strip()
                if not txt:
                    continue
                bbox = span.get("bbox", (0, 0, 0, 0))
                origin = span.get("origin", (bbox[0], bbox[1]))
                geo.texts.append(RawText(
                    x=_pt_to_mm(origin[0]),
                    y=_pt_to_mm(origin[1]),
                    text=txt,
                    size=float(span.get("size", 10)),
                    font=span.get("font", ""),
                    bbox=tuple(_pt_to_mm(v) for v in bbox)
                ))


# ---------------------------------------------------------------------------
# Annotation extraction (leaders, callouts)
# ---------------------------------------------------------------------------

def _extract_annotations(page: fitz.Page, geo: RawGeometry):
    """Extract PDF annotations: text boxes, leaders, callouts."""
    for annot in page.annots():
        content = annot.info.get("content", "").strip()
        if not content:
            continue
        rect = annot.rect
        cx = _pt_to_mm((rect.x0 + rect.x1) / 2)
        cy = _pt_to_mm((rect.y0 + rect.y1) / 2)
        geo.texts.append(RawText(
            x=cx, y=cy,
            text=content,
            size=10.0, font="annotation",
            bbox=(_pt_to_mm(rect.x0), _pt_to_mm(rect.y0),
                  _pt_to_mm(rect.x1), _pt_to_mm(rect.y1))
        ))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract(pdf_path: str, page_index: int = 0) -> RawGeometry:
    """
    Extract all vector geometry and text from a PDF page.

    Parameters
    ----------
    pdf_path   : path to the PDF file
    page_index : 0-based page index (default 0)

    Returns
    -------
    RawGeometry instance (all coordinates in mm)
    """
    doc = fitz.open(pdf_path)
    if page_index >= len(doc):
        raise ValueError(f"Page index {page_index} out of range (doc has {len(doc)} pages).")

    page = doc[page_index]
    rect = page.rect  # points

    geo = RawGeometry(
        page_bounds=(
            _pt_to_mm(rect.x0), _pt_to_mm(rect.y0),
            _pt_to_mm(rect.x1), _pt_to_mm(rect.y1)
        ),
        page_width_mm=_pt_to_mm(rect.width),
        page_height_mm=_pt_to_mm(rect.height),
    )

    # --- Vector paths ---
    paths = page.get_drawings()
    for path in paths:
        _interpret_path(path, geo)

    # --- Deduplicate circles ---
    _merge_near_duplicate_circles(geo)

    # --- Text ---
    _extract_texts(page, geo)
    _extract_annotations(page, geo)

    doc.close()
    return geo


def extract_all_pages(pdf_path: str) -> List[RawGeometry]:
    """Extract geometry from every page. Returns list indexed by page."""
    doc = fitz.open(pdf_path)
    n = len(doc)
    doc.close()
    return [extract(pdf_path, i) for i in range(n)]


# ---------------------------------------------------------------------------
# Debug / inspection helper
# ---------------------------------------------------------------------------

def summary(geo: RawGeometry) -> str:
    return (
        f"RawGeometry summary:\n"
        f"  page: {geo.page_width_mm:.1f} x {geo.page_height_mm:.1f} mm\n"
        f"  lines:     {len(geo.lines)}\n"
        f"  arcs:      {len(geo.arcs)}\n"
        f"  circles:   {len(geo.circles)}\n"
        f"  polylines: {len(geo.polylines)}\n"
        f"  texts:     {len(geo.texts)}\n"
    )
