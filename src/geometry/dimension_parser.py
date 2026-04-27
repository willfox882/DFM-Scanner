"""
dimension_parser.py — Phase 4
Associates dimension text with geometry. Parses tolerances, GD&T frames,
hole callouts, surface finish, and title block fields.
All coordinates in mm. Pure Python + stdlib regex only.
"""

import re
import math
import uuid
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple

from src.pdf.pdf_reader import RawGeometry, RawText
from src.geometry.topology_builder import Topology, Edge, Hole


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Tolerance:
    type: str           # 'bilateral' | 'unilateral_plus' | 'unilateral_minus' | 'limits' | 'none'
    plus: float = 0.0
    minus: float = 0.0
    upper: float = 0.0  # for limits type
    lower: float = 0.0

@dataclass
class Dimension:
    id: str
    value: float            # nominal, mm
    raw_text: str
    tolerance: Tolerance
    unit: str               # 'mm' | 'inch' | 'unknown'
    geometry_ids: List[str] = field(default_factory=list)
    text_ref_id: str = ""
    location: Tuple[float, float] = (0.0, 0.0)
    dim_type: str = "linear"  # 'linear' | 'diameter' | 'radius' | 'angular'

@dataclass
class GDTFrame:
    id: str
    symbol: str             # flatness, perpendicularity, etc.
    tolerance_value: float
    tolerance_raw: str
    datum_refs: List[str] = field(default_factory=list)
    geometry_ids: List[str] = field(default_factory=list)
    location: Tuple[float, float] = (0.0, 0.0)
    raw_text: str = ""

@dataclass
class Datum:
    id: str
    label: str              # A, B, C ...
    geometry_id: str = ""
    location: Tuple[float, float] = (0.0, 0.0)

@dataclass
class HoleCallout:
    id: str
    diameter: float
    depth: float            # 0 = through-hole or unspecified
    thread_pitch: float     # 0 = not threaded
    thread_spec: str        # e.g. 'M6x1.0', '#8-32', ''
    is_threaded: bool
    is_counterbore: bool
    is_countersink: bool
    cbore_dia: float = 0.0
    cbore_depth: float = 0.0
    csink_dia: float = 0.0
    csink_angle: float = 0.0
    geometry_id: str = ""
    raw_text: str = ""
    location: Tuple[float, float] = (0.0, 0.0)

@dataclass
class SurfaceFinish:
    id: str
    value: float            # Ra in µm; 0 = unparsed
    raw_text: str
    geometry_id: str = ""
    location: Tuple[float, float] = (0.0, 0.0)

@dataclass
class TitleBlock:
    material: str = ""
    finish: str = ""
    tolerance_standard: str = ""
    drawn_by: str = ""
    date: str = ""
    title: str = ""
    part_number: str = ""
    scale: str = ""
    revision: str = ""
    raw_fields: Dict[str, str] = field(default_factory=dict)

@dataclass
class DimensionMap:
    dimensions:     List[Dimension]   = field(default_factory=list)
    gdt_frames:     List[GDTFrame]    = field(default_factory=list)
    datums:         List[Datum]       = field(default_factory=list)
    hole_callouts:  List[HoleCallout] = field(default_factory=list)
    surface_finish: List[SurfaceFinish] = field(default_factory=list)
    title_block:    TitleBlock        = field(default_factory=TitleBlock)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _uid() -> str:
    return str(uuid.uuid4())[:8]

def _dist(a: Tuple, b: Tuple) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])

def _nearest_geometry_ids(
    loc: Tuple[float, float],
    topo: Topology,
    max_dist: float = 20.0,
    top_n: int = 3
) -> List[str]:
    """Return up to top_n edge IDs nearest to loc within max_dist mm."""
    candidates = []
    for e in topo.edges:
        mid = ((e.p0[0] + e.p1[0]) / 2, (e.p0[1] + e.p1[1]) / 2)
        d = _dist(loc, mid)
        if d <= max_dist:
            candidates.append((d, e.id))
    candidates.sort(key=lambda x: x[0])
    return [eid for _, eid in candidates[:top_n]]

def _nearest_hole_id(
    loc: Tuple[float, float],
    topo: Topology,
    max_dist: float = 30.0
) -> str:
    best_d = max_dist
    best_id = ""
    for h in topo.holes:
        d = _dist(loc, (h.cx, h.cy))
        if d < best_d:
            best_d = d
            best_id = h.id
    return best_id


# ---------------------------------------------------------------------------
# Tolerance parsing
# ---------------------------------------------------------------------------

# Patterns:
#  ±0.05                bilateral symmetric
#  +0.05/-0.02          bilateral asymmetric
#  +0.05/0              unilateral plus
#  0/-0.05              unilateral minus
#  25.00+0.05-0.02      embedded in dim
#  25.00 MAX / 24.90 MIN  limits

_TOL_BILATERAL_SYM   = re.compile(r'[±\+\-]?\s*(\d+\.?\d*)\s*/\s*(\d+\.?\d*)')
_TOL_PLUS_MINUS      = re.compile(r'\+\s*(\d+\.?\d*)\s*/?\s*-\s*(\d+\.?\d*)')
_TOL_PM_SYMBOL       = re.compile(r'[±]\s*(\d+\.?\d*)')
_TOL_UNILATERAL_PLUS = re.compile(r'\+\s*(\d+\.?\d*)\s*/\s*0')
_TOL_UNILATERAL_MINUS= re.compile(r'0\s*/\s*-\s*(\d+\.?\d*)')
_TOL_LIMITS          = re.compile(r'(\d+\.?\d+)\s+MAX\s*[/,\s]\s*(\d+\.?\d+)\s+MIN', re.I)

def _parse_tolerance(text: str) -> Tolerance:
    t = text.strip()

    m = _TOL_LIMITS.search(t)
    if m:
        return Tolerance(type='limits', upper=float(m.group(1)), lower=float(m.group(2)))

    m = _TOL_PM_SYMBOL.search(t)
    if m:
        v = float(m.group(1))
        return Tolerance(type='bilateral', plus=v, minus=v)

    m = _TOL_PLUS_MINUS.search(t)
    if m:
        plus = float(m.group(1))
        minus = float(m.group(2))
        if plus == 0.0:
            return Tolerance(type='unilateral_minus', minus=minus)
        if minus == 0.0:
            return Tolerance(type='unilateral_plus', plus=plus)
        return Tolerance(type='bilateral', plus=plus, minus=minus)

    m = _TOL_UNILATERAL_PLUS.search(t)
    if m:
        return Tolerance(type='unilateral_plus', plus=float(m.group(1)))

    m = _TOL_UNILATERAL_MINUS.search(t)
    if m:
        return Tolerance(type='unilateral_minus', minus=float(m.group(1)))

    return Tolerance(type='none')


# ---------------------------------------------------------------------------
# Dimension text parsing
# ---------------------------------------------------------------------------

# Diameter: Ø12.5, ⌀12.5, D12.5, dia 12.5
_DIM_DIAMETER = re.compile(
    r'(?:[Øø⌀]|DIA\.?\s*|D(?=\d))\s*(\d+\.?\d*)', re.I
)
# Radius: R5, R 5.0
_DIM_RADIUS = re.compile(r'\bR\s*(\d+\.?\d*)', re.I)
# Plain numeric (possibly with unit)
_DIM_LINEAR = re.compile(r'(\d+\.?\d*)\s*(mm|in|")?')
# Angle
_DIM_ANGLE = re.compile(r'(\d+\.?\d*)\s*°')


def _parse_dimension_text(text: str) -> Optional[Dimension]:
    t = text.strip()
    if not t:
        return None

    dim_type = 'linear'
    value = 0.0
    unit = 'mm'

    m = _DIM_DIAMETER.search(t)
    if m:
        value = float(m.group(1))
        dim_type = 'diameter'
    else:
        m = _DIM_RADIUS.search(t)
        if m:
            value = float(m.group(1))
            dim_type = 'radius'
        else:
            m = _DIM_ANGLE.search(t)
            if m:
                value = float(m.group(1))
                dim_type = 'angular'
                unit = 'deg'
            else:
                m = _DIM_LINEAR.search(t)
                if m:
                    value = float(m.group(1))
                    u = m.group(2)
                    if u in ('"', 'in'):
                        unit = 'inch'
                        value *= 25.4
                else:
                    return None

    tol = _parse_tolerance(t)

    return Dimension(
        id=_uid(),
        value=value,
        raw_text=t,
        tolerance=tol,
        unit=unit,
        dim_type=dim_type,
    )


# ---------------------------------------------------------------------------
# GD&T symbol mapping
# ---------------------------------------------------------------------------

GDT_SYMBOLS = {
    '⏤': 'straightness',
    '⏥': 'flatness',
    '○': 'circularity',
    '⌭': 'cylindricity',
    '∥': 'parallelism',
    '⊥': 'perpendicularity',
    '∠': 'angularity',
    '⌖': 'position',
    '◎': 'concentricity',
    '⌒': 'circular_runout',
    '↗': 'total_runout',
    '⌓': 'profile_of_line',
    '⌔': 'profile_of_surface',
    '⟂': 'perpendicularity',
}

GDT_KEYWORDS = {
    'flatness': 'flatness',
    'straightness': 'straightness',
    'circularity': 'circularity',
    'cylindricity': 'cylindricity',
    'parallelism': 'parallelism',
    'perpendicularity': 'perpendicularity',
    'angularity': 'angularity',
    'position': 'position',
    'true position': 'position',
    'concentricity': 'concentricity',
    'runout': 'circular_runout',
    'total runout': 'total_runout',
    'profile': 'profile_of_surface',
}

# Feature Control Frame: |symbol|tolerance|datum...|
# Text representation may be:  ⊥ 0.05 A   or   |⊥|0.05|A|B
_FCF_PATTERN = re.compile(
    r'([⏤⏥○⌭∥⊥∠⌖◎⌒↗⌓⌔⟂])\s*'
    r'([Øø⌀]?\s*\d+\.?\d*(?:\s*[Pp]\s*)?)'
    r'(?:\s*([A-Z]))?(?:\s*([A-Z]))?(?:\s*([A-Z]))?'
)
_FCF_PIPE = re.compile(
    r'\|([^|]+)\|([^|]+)\|([^|]*)\|?([^|]*)\|?([^|]*)'
)

def _parse_gdt_frame(text: str) -> Optional[GDTFrame]:
    t = text.strip()

    symbol = ""
    for ch, name in GDT_SYMBOLS.items():
        if ch in t:
            symbol = name
            break
    if not symbol:
        tl = t.lower()
        for kw, name in GDT_KEYWORDS.items():
            if kw in tl:
                symbol = name
                break
    if not symbol:
        return None

    tol_val = 0.0
    datums: List[str] = []

    # Try piped FCF first
    m = _FCF_PIPE.search(t)
    if m:
        tol_str = m.group(2).strip().lstrip('Øø⌀').strip()
        try:
            tol_val = float(re.search(r'\d+\.?\d*', tol_str).group())
        except (AttributeError, ValueError):
            pass
        for g in [m.group(3), m.group(4), m.group(5)]:
            if g and g.strip():
                datums.append(g.strip())
    else:
        m2 = _FCF_PATTERN.search(t)
        if m2:
            tol_str = m2.group(2).strip().lstrip('Øø⌀').strip()
            try:
                tol_val = float(re.search(r'\d+\.?\d*', tol_str).group())
            except (AttributeError, ValueError):
                pass
            for g in [m2.group(3), m2.group(4), m2.group(5)]:
                if g and g.strip():
                    datums.append(g.strip())
        else:
            # fallback: grab first number as tolerance
            nums = re.findall(r'\d+\.?\d*', t)
            if nums:
                tol_val = float(nums[0])
            # grab single uppercase letters as datums
            datums = re.findall(r'\b([A-Z])\b', t)

    return GDTFrame(
        id=_uid(),
        symbol=symbol,
        tolerance_value=tol_val,
        tolerance_raw=t,
        datum_refs=datums,
        raw_text=t,
    )


# ---------------------------------------------------------------------------
# Datum label detection
# ---------------------------------------------------------------------------

# Datum triangle label:  -A-   [A]   DATUM A
_DATUM_PATTERN = re.compile(r'(?:-([A-Z])-|\[([A-Z])\]|DATUM\s+([A-Z]))\b', re.I)

def _parse_datum(text: str) -> Optional[str]:
    m = _DATUM_PATTERN.search(text.strip())
    if m:
        return (m.group(1) or m.group(2) or m.group(3)).upper()
    return None


# ---------------------------------------------------------------------------
# Hole callout parsing
# ---------------------------------------------------------------------------

# Patterns to detect:
#   Ø6.0 THRU
#   Ø6.0 ↧ 12.0
#   M6x1.0 - 6H THRU
#   ⌴ Ø10 ↧ 5 (counterbore)
#   ⌵ Ø10 x 90° (countersink)
#   #8-32 UNC THRU

_CBORE_SYM  = re.compile(r'[⌴⊓]|C\.?BORE|CBORE', re.I)
_CSINK_SYM  = re.compile(r'[⌵∨]|C\.?SINK|CSINK', re.I)
_THRU       = re.compile(r'\bTHRU\b|\bTHROUGH\b', re.I)
_DEPTH_SYM  = re.compile(r'[↧⬇]|DEPTH|DP', re.I)
_DEPTH_VAL  = re.compile(r'(?:[↧⬇]|DEPTH|DP)\s*(\d+\.?\d*)', re.I)
_DIA_VAL    = re.compile(r'[Øø⌀]\s*(\d+\.?\d*)')
_METRIC_THD = re.compile(r'M(\d+\.?\d*)x(\d+\.?\d*)', re.I)
_UNC_THD    = re.compile(r'(#\d+|UNC|UNF|\d+/\d+)\s*-\s*(\d+)', re.I)
_CSINK_ANG  = re.compile(r'(\d+)\s*°')

def _parse_hole_callout(text: str) -> Optional[HoleCallout]:
    t = text.strip()
    if not _DIA_VAL.search(t) and not _METRIC_THD.search(t) and not _UNC_THD.search(t):
        return None

    is_threaded = False
    thread_spec = ""
    thread_pitch = 0.0
    is_counterbore = bool(_CBORE_SYM.search(t))
    is_countersink = bool(_CSINK_SYM.search(t))
    depth = 0.0
    cbore_dia = cbore_depth = csink_dia = csink_angle = 0.0
    diameter = 0.0

    # Thread
    m = _METRIC_THD.search(t)
    if m:
        diameter = float(m.group(1))
        thread_pitch = float(m.group(2))
        thread_spec = m.group(0).upper()
        is_threaded = True
    else:
        m2 = _UNC_THD.search(t)
        if m2:
            thread_spec = m2.group(0).upper()
            is_threaded = True

    # Primary diameter (may override thread nominal)
    dias = _DIA_VAL.findall(t)
    if dias:
        diameter = float(dias[0])

    # Depth
    m3 = _DEPTH_VAL.search(t)
    if m3:
        depth = float(m3.group(1))
    elif _THRU.search(t):
        depth = 0.0   # through-hole, leave 0

    # Counterbore extras
    if is_counterbore and len(dias) >= 2:
        cbore_dia = float(dias[1])
        dm = _DEPTH_VAL.search(t)
        if dm:
            cbore_depth = float(dm.group(1))

    # Countersink extras
    if is_countersink and len(dias) >= 2:
        csink_dia = float(dias[1])
        am = _CSINK_ANG.search(t)
        if am:
            csink_angle = float(am.group(1))

    if diameter == 0.0:
        return None

    return HoleCallout(
        id=_uid(),
        diameter=diameter,
        depth=depth,
        thread_pitch=thread_pitch,
        thread_spec=thread_spec,
        is_threaded=is_threaded,
        is_counterbore=is_counterbore,
        is_countersink=is_countersink,
        cbore_dia=cbore_dia,
        cbore_depth=cbore_depth,
        csink_dia=csink_dia,
        csink_angle=csink_angle,
        raw_text=t,
    )


# ---------------------------------------------------------------------------
# Surface finish parsing
# ---------------------------------------------------------------------------

# Ra 1.6, Ra1.6, 1.6µm, √1.6, N7
_SF_RA   = re.compile(r'Ra\s*(\d+\.?\d*)', re.I)
_SF_SQRT = re.compile(r'[√]\s*(\d+\.?\d*)')
_SF_UM   = re.compile(r'(\d+\.?\d*)\s*[µu]m', re.I)
_SF_N    = re.compile(r'\bN(\d{1,2})\b')  # ISO roughness grade

# N grade → Ra µm mapping (ISO 1302)
_N_GRADE_RA = {
    1: 0.025, 2: 0.05, 3: 0.1, 4: 0.2, 5: 0.4,
    6: 0.8, 7: 1.6, 8: 3.2, 9: 6.3, 10: 12.5, 11: 25.0, 12: 50.0
}

def _parse_surface_finish(text: str) -> Optional[SurfaceFinish]:
    t = text.strip()
    value = 0.0

    m = _SF_RA.search(t)
    if m:
        value = float(m.group(1))
    else:
        m = _SF_SQRT.search(t)
        if m:
            value = float(m.group(1))
        else:
            m = _SF_UM.search(t)
            if m:
                value = float(m.group(1))
            else:
                m = _SF_N.search(t)
                if m:
                    n = int(m.group(1))
                    value = _N_GRADE_RA.get(n, 0.0)

    if value == 0.0:
        return None

    return SurfaceFinish(id=_uid(), value=value, raw_text=t)


# ---------------------------------------------------------------------------
# Title block heuristic extraction
# ---------------------------------------------------------------------------

# Keywords that precede values in title blocks
_TB_MATERIAL   = re.compile(r'(?:MATERIAL|MAT\.?|MATL\.?)\s*[:\-]?\s*(.+)', re.I)
_TB_SCALE      = re.compile(r'(?:SCALE)\s*[:\-]?\s*(\S+)', re.I)
_TB_DRAWN      = re.compile(r'(?:DRAWN\s*BY|DRAWN)\s*[:\-]?\s*(.+)', re.I)
_TB_DATE       = re.compile(r'(?:DATE)\s*[:\-]?\s*(\S+)', re.I)
_TB_TITLE      = re.compile(r'(?:TITLE|PART\s+NAME)\s*[:\-]?\s*(.+)', re.I)
_TB_PARTNO     = re.compile(r'(?:PART\s*(?:NO|NUMBER|NUM)\.?|DWG\.?\s*NO\.?)\s*[:\-]?\s*(\S+)', re.I)
_TB_TOLERANCE  = re.compile(r'(?:TOL(?:ERANCE)?\.?\s*STD|UNLESS\s+OTHERWISE)', re.I)
_TB_FINISH     = re.compile(r'(?:FINISH|SURFACE\s+FINISH)\s*[:\-]?\s*(.+)', re.I)
_TB_REVISION   = re.compile(r'(?:REV(?:ISION)?\.?)\s*[:\-]?\s*(\S+)', re.I)

def _extract_title_block(texts: List[RawText]) -> TitleBlock:
    """
    Heuristic: title block texts are usually small-font, clustered in a
    corner of the drawing. We scan ALL texts for known keyword patterns.
    """
    tb = TitleBlock()
    all_text = [(t.text, t) for t in texts]

    for raw, obj in all_text:
        m = _TB_MATERIAL.match(raw)
        if m and not tb.material:
            tb.material = m.group(1).strip()
            continue
        m = _TB_SCALE.match(raw)
        if m and not tb.scale:
            tb.scale = m.group(1).strip()
            continue
        m = _TB_DRAWN.match(raw)
        if m and not tb.drawn_by:
            tb.drawn_by = m.group(1).strip()
            continue
        m = _TB_DATE.match(raw)
        if m and not tb.date:
            tb.date = m.group(1).strip()
            continue
        m = _TB_TITLE.match(raw)
        if m and not tb.title:
            tb.title = m.group(1).strip()
            continue
        m = _TB_PARTNO.match(raw)
        if m and not tb.part_number:
            tb.part_number = m.group(1).strip()
            continue
        m = _TB_FINISH.match(raw)
        if m and not tb.finish:
            tb.finish = m.group(1).strip()
            continue
        m = _TB_REVISION.match(raw)
        if m and not tb.revision:
            tb.revision = m.group(1).strip()
            continue
        if _TB_TOLERANCE.search(raw):
            tb.tolerance_standard = raw.strip()

    return tb


# ---------------------------------------------------------------------------
# Classifier: route each text to the right parser
# ---------------------------------------------------------------------------

# Texts that look like dimensions: start with digit, Ø, R, etc.
_IS_DIM     = re.compile(r'^[Øø⌀RrDd]?\s*\d', re.I)
_IS_GDT     = re.compile(r'[⏤⏥○⌭∥⊥∠⌖◎⌒↗⌓⌔⟂]|\bFLATNESS\b|\bPERPENDICULARITY\b|\bPOSITION\b|\bRUNOUT\b', re.I)
_IS_HOLE    = re.compile(r'[Øø⌀]\s*\d|THRU|CBORE|CSINK|M\d+x\d|#\d+-\d+', re.I)
_IS_SF      = re.compile(r'Ra\s*\d|[√]\s*\d|\d\s*[µu]m|\bN\d{1,2}\b', re.I)
_IS_DATUM   = re.compile(r'-[A-Z]-|\[[A-Z]\]|DATUM\s+[A-Z]', re.I)


def _classify_text(text: str) -> str:
    """Return one of: 'hole', 'gdt', 'datum', 'surface_finish', 'dimension', 'other'"""
    t = text.strip()
    if _IS_HOLE.search(t):
        return 'hole'
    if _IS_GDT.search(t):
        return 'gdt'
    if _IS_DATUM.search(t):
        return 'datum'
    if _IS_SF.search(t):
        return 'surface_finish'
    if _IS_DIM.match(t):
        return 'dimension'
    return 'other'


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def parse(geo: RawGeometry, topo: Topology) -> DimensionMap:
    """
    Parse all text annotations from RawGeometry and associate with Topology.

    Parameters
    ----------
    geo  : RawGeometry from pdf_reader.extract()
    topo : Topology from topology_builder.build()

    Returns
    -------
    DimensionMap
    """
    dm = DimensionMap()

    for txt in geo.texts:
        t = txt.text.strip()
        if not t:
            continue
        loc = (txt.x, txt.y)
        kind = _classify_text(t)

        if kind == 'hole':
            hc = _parse_hole_callout(t)
            if hc:
                hc.location = loc
                hc.geometry_id = _nearest_hole_id(loc, topo)
                dm.hole_callouts.append(hc)
            # also try as dimension fallthrough
            d = _parse_dimension_text(t)
            if d and d.dim_type == 'diameter':
                d.location = loc
                d.geometry_ids = _nearest_geometry_ids(loc, topo)
                d.text_ref_id = txt.text
                dm.dimensions.append(d)

        elif kind == 'gdt':
            gf = _parse_gdt_frame(t)
            if gf:
                gf.location = loc
                gf.geometry_ids = _nearest_geometry_ids(loc, topo)
                dm.gdt_frames.append(gf)

        elif kind == 'datum':
            label = _parse_datum(t)
            if label:
                gids = _nearest_geometry_ids(loc, topo, top_n=1)
                dm.datums.append(Datum(
                    id=_uid(), label=label,
                    geometry_id=gids[0] if gids else "",
                    location=loc
                ))

        elif kind == 'surface_finish':
            sf = _parse_surface_finish(t)
            if sf:
                sf.location = loc
                gids = _nearest_geometry_ids(loc, topo, top_n=1)
                sf.geometry_id = gids[0] if gids else ""
                dm.surface_finish.append(sf)

        elif kind == 'dimension':
            d = _parse_dimension_text(t)
            if d:
                d.location = loc
                d.geometry_ids = _nearest_geometry_ids(loc, topo)
                d.text_ref_id = txt.text
                dm.dimensions.append(d)

    # Title block: scan all texts regardless of classification
    dm.title_block = _extract_title_block(geo.texts)

    return dm


def summary(dm: DimensionMap) -> str:
    tb = dm.title_block
    return (
        f"DimensionMap summary:\n"
        f"  dimensions:    {len(dm.dimensions)}\n"
        f"  gdt_frames:    {len(dm.gdt_frames)}\n"
        f"  datums:        {len(dm.datums)}\n"
        f"  hole_callouts: {len(dm.hole_callouts)}\n"
        f"  surface_finish:{len(dm.surface_finish)}\n"
        f"  title_block:   material={tb.material!r} "
        f"part_no={tb.part_number!r} scale={tb.scale!r}\n"
    )
