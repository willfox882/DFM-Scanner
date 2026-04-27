"""
main.py — Phase 9
CLI entry point for the DFM Scanner engine.

Usage
-----
  python main.py <pdf_path> [options]

Options
  -p, --page INT          Page index to analyse (default: 0)
  -o, --output PATH       Write JSON report to file (default: stdout)
  -f, --format {json,text} Output format (default: json)
  --min-severity {info,warning,error}
                          Minimum severity to include (default: info)
  --skip-rules RULE,...   Comma-separated rule IDs to suppress
  --no-machining          Disable machining DFM rules
  --no-drawing-quality    Disable drawing quality rules
  --list-rules            Print all rule IDs and exit

  Threshold overrides (all in mm unless noted):
  --min-hole-edge-ratio FLOAT      (default 1.5)
  --min-hole-hole-ratio FLOAT      (default 2.0)
  --min-fillet-radius FLOAT        (default 0.5)
  --min-wall-thickness FLOAT       (default 1.0)
  --min-tool-radius FLOAT          (default 0.5)
  --max-pocket-depth-ratio FLOAT   (default 4.0)
  --min-hole-diameter FLOAT        (default 1.0)
  --tight-tolerance FLOAT          (default 0.01)
  --very-tight-tolerance FLOAT     (default 0.005)
"""

import sys
import os
import argparse

# Ensure project root is on path when run directly
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.pdf.pdf_reader import extract, summary as pdf_summary
from src.geometry.topology_builder import build as build_topology, summary as topo_summary
from src.geometry.dimension_parser import parse as parse_dimensions, summary as dim_summary
from src.engine.rule_engine import run as run_engine, EngineConfig, summary as engine_summary
from src.engine.rule_engine import EngineResult
from src.dfm_rules.machining_rules import MachiningThresholds
from src.dfm_rules.drawing_quality_rules import DrawingQualityThresholds, _get_default_th
from src.output.report_builder import build as build_report, print_json, print_text, write_json


# ---------------------------------------------------------------------------
# Rule catalogue (for --list-rules)
# ---------------------------------------------------------------------------

_RULE_CATALOGUE = [
    ("MACH-001", "warning/error", "Hole-to-edge spacing < 1.5× diameter"),
    ("MACH-002", "error",         "Hole-to-hole wall < 2.0× smaller diameter"),
    ("MACH-003", "warning",       "Thin wall < 1.0mm near hole"),
    ("MACH-004", "warning",       "Fillet radius < 0.5mm"),
    ("MACH-005", "error",         "Sharp internal corner with no fillet radius"),
    ("MACH-006", "warning",       "Pocket depth/width ratio > 4.0"),
    ("MACH-007", "error",         "Internal corner radius < min tool radius (0.5mm)"),
    ("MACH-008", "warning",       "Hole diameter < 1.0mm"),
    ("MACH-009", "warning",       "Hole depth/diameter aspect ratio > 10:1"),
    ("MACH-010", "warning",       "Draft angle violation on casting/moulding material"),
    ("MACH-011", "warning",       "Potential undercut — re-entrant arc feature"),
    ("DQ-001",   "warning",       "Missing explicit tolerance on dimension"),
    ("DQ-002",   "warning/error", "Overly tight tolerance (<0.01mm band)"),
    ("DQ-003",   "warning/error", "Missing or undefined GD&T datum reference"),
    ("DQ-004",   "warning/error", "Improper GD&T frame structure"),
    ("DQ-005",   "warning/error", "Inconsistent hole callout vs drawn geometry"),
    ("DQ-006",   "info",          "No surface finish callouts on drawing"),
    ("DQ-007",   "warning",       "Duplicate dimensions on same feature"),
    ("DQ-008",   "warning",       "Over-dimensioned feature (>3 dims)"),
    ("DQ-009",   "warning/error", "Missing critical dimension on feature"),
    ("DQ-010",   "warning",       "Missing title block field"),
    ("DQ-011",   "error",         "Missing material specification"),
    ("DQ-012",   "warning",       "Hole callout count vs drawn circle count mismatch"),
]


def _print_rule_catalogue():
    print(f"{'Rule':<12} {'Severity':<16} Description")
    print("-" * 72)
    for rule_id, sev, desc in _RULE_CATALOGUE:
        print(f"{rule_id:<12} {sev:<16} {desc}")


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="dfm-scanner",
        description="Deterministic DFM rule engine for mechanical PDF drawings.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    p.add_argument("pdf", nargs="?", help="Path to input PDF file")
    p.add_argument("-p", "--page",   type=int, default=0,
                   help="Page index to analyse (default: 0)")
    p.add_argument("-o", "--output", type=str, default=None,
                   help="Write report to this file path (default: stdout)")
    p.add_argument("-f", "--format", choices=["json", "text"], default="json",
                   help="Output format: json (default) or text")
    p.add_argument("--min-severity", choices=["info", "warning", "error"],
                   default="info", dest="min_severity",
                   help="Minimum severity level to report (default: info)")
    p.add_argument("--skip-rules", type=str, default="", dest="skip_rules",
                   help="Comma-separated rule IDs to suppress (e.g. DQ-006,MACH-010)")
    p.add_argument("--no-machining", action="store_true", dest="no_machining",
                   help="Disable all machining DFM rules")
    p.add_argument("--no-drawing-quality", action="store_true", dest="no_dq",
                   help="Disable all drawing quality rules")
    p.add_argument("--list-rules", action="store_true", dest="list_rules",
                   help="Print all rule IDs and descriptions, then exit")
    p.add_argument("--verbose", action="store_true",
                   help="Print pipeline summaries to stderr")

    # Machining thresholds
    g = p.add_argument_group("machining thresholds (mm)")
    g.add_argument("--min-hole-edge-ratio",    type=float, default=None)
    g.add_argument("--min-hole-hole-ratio",    type=float, default=None)
    g.add_argument("--min-fillet-radius",      type=float, default=None)
    g.add_argument("--min-wall-thickness",     type=float, default=None)
    g.add_argument("--min-tool-radius",        type=float, default=None)
    g.add_argument("--max-pocket-depth-ratio", type=float, default=None)
    g.add_argument("--min-hole-diameter",      type=float, default=None)

    # Drawing quality thresholds
    g2 = p.add_argument_group("drawing quality thresholds (mm)")
    g2.add_argument("--tight-tolerance",       type=float, default=None)
    g2.add_argument("--very-tight-tolerance",  type=float, default=None)

    return p


# ---------------------------------------------------------------------------
# Threshold builders
# ---------------------------------------------------------------------------

def _build_machining_thresholds(args) -> MachiningThresholds:
    th = MachiningThresholds()
    if args.min_hole_edge_ratio    is not None: th.min_hole_to_edge_ratio   = args.min_hole_edge_ratio
    if args.min_hole_hole_ratio    is not None: th.min_hole_to_hole_ratio   = args.min_hole_hole_ratio
    if args.min_fillet_radius      is not None: th.min_fillet_radius        = args.min_fillet_radius
    if args.min_wall_thickness     is not None: th.min_wall_thickness       = args.min_wall_thickness
    if args.min_tool_radius        is not None: th.min_tool_radius          = args.min_tool_radius
    if args.max_pocket_depth_ratio is not None: th.max_pocket_depth_ratio   = args.max_pocket_depth_ratio
    if args.min_hole_diameter      is not None: th.small_hole_diameter      = args.min_hole_diameter
    return th

def _build_dq_thresholds(args) -> DrawingQualityThresholds:
    th = _get_default_th()
    if args.tight_tolerance      is not None: th.tight_tolerance_mm       = args.tight_tolerance
    if args.very_tight_tolerance is not None: th.very_tight_tolerance_mm  = args.very_tight_tolerance
    return th


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def _log(msg: str, verbose: bool):
    if verbose:
        print(f"[dfm] {msg}", file=sys.stderr)


def run_pipeline(args) -> int:
    """
    Execute the full pipeline. Returns exit code (0=ok, 1=errors found, 2=fatal).
    """
    pdf_path = args.pdf
    if not os.path.isfile(pdf_path):
        print(f"ERROR: File not found: {pdf_path}", file=sys.stderr)
        return 2

    verbose = args.verbose

    # 1 — Extract
    _log(f"Extracting PDF page {args.page}: {pdf_path}", verbose)
    try:
        geo = extract(pdf_path, page_index=args.page)
    except Exception as exc:
        print(f"ERROR: PDF extraction failed: {exc}", file=sys.stderr)
        return 2
    _log(pdf_summary(geo), verbose)

    # 2 — Topology
    _log("Building topology...", verbose)
    topo = build_topology(geo)
    _log(topo_summary(topo), verbose)

    # 3 — Dimensions
    _log("Parsing dimensions and annotations...", verbose)
    dm = parse_dimensions(geo, topo)
    _log(dim_summary(dm), verbose)

    # 4 — Engine config
    skip = {r.strip() for r in args.skip_rules.split(",") if r.strip()}
    config = EngineConfig(
        machining=_build_machining_thresholds(args),
        drawing_quality=_build_dq_thresholds(args),
        skip_rules=skip,
        min_severity=args.min_severity,
        run_machining_rules=not args.no_machining,
        run_drawing_quality_rules=not args.no_dq,
    )

    # 5 — Rules
    _log("Running rule engine...", verbose)
    result = run_engine(topo, dm, config)
    _log(engine_summary(result), verbose)

    # 6 — Report
    report = build_report(result, source_file=pdf_path, page_index=args.page)

    if args.output:
        write_json(report, args.output)
        _log(f"Report written to: {args.output}", verbose)
    else:
        if args.format == "text":
            print_text(report)
        else:
            print_json(report)

    # Exit code: 1 if any errors found
    return 1 if result.stats.errors > 0 else 0


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = _build_parser()
    args = parser.parse_args()

    if args.list_rules:
        _print_rule_catalogue()
        sys.exit(0)

    if not args.pdf:
        parser.print_help()
        sys.exit(2)

    sys.exit(run_pipeline(args))


if __name__ == "__main__":
    main()
