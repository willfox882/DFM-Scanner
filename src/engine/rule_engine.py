"""
rule_engine.py — Phase 7
Orchestrates all rule modules. Returns unified, deduplicated, sorted issue list.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any

from src.geometry.topology_builder import Topology
from src.geometry.dimension_parser import DimensionMap
from src.dfm_rules.machining_rules import (
    Issue, MachiningThresholds, run_all as _run_machining
)
from src.dfm_rules.drawing_quality_rules import (
    DrawingQualityThresholds, run_all as _run_drawing_quality,
    _get_default_th
)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class EngineConfig:
    """
    Unified configuration for all rule modules.
    Pass custom instances to override defaults.
    """
    machining:       MachiningThresholds      = field(default_factory=MachiningThresholds)
    drawing_quality: DrawingQualityThresholds = field(default_factory=_get_default_th)

    # Rule filtering: set of rule IDs to skip (e.g. {'MACH-010', 'DQ-006'})
    skip_rules: set = field(default_factory=set)

    # Severity gate: only return issues at or above this level
    # Order: 'info' < 'warning' < 'error'
    min_severity: str = 'info'

    # Enable/disable entire rule groups
    run_machining_rules:       bool = True
    run_drawing_quality_rules: bool = True


# ---------------------------------------------------------------------------
# Severity ordering
# ---------------------------------------------------------------------------

_SEVERITY_ORDER = {'info': 0, 'warning': 1, 'error': 2}

def _severity_rank(s: str) -> int:
    return _SEVERITY_ORDER.get(s.lower(), 0)


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------

def _dedup(issues: List[Issue]) -> List[Issue]:
    """
    Remove issues that are identical in (rule, description).
    Keeps first occurrence.
    """
    seen: set = set()
    out: List[Issue] = []
    for iss in issues:
        key = (iss.rule, iss.description)
        if key not in seen:
            seen.add(key)
            out.append(iss)
    return out


# ---------------------------------------------------------------------------
# Sorting
# ---------------------------------------------------------------------------

def _sort_issues(issues: List[Issue]) -> List[Issue]:
    """
    Sort by: severity desc, then rule id asc, then location asc.
    """
    def _loc_key(iss):
        if iss.location:
            return (iss.location[0], iss.location[1])
        return (float('inf'), float('inf'))

    return sorted(
        issues,
        key=lambda i: (
            -_severity_rank(i.severity),
            i.rule,
            _loc_key(i),
        )
    )


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

@dataclass
class RunStats:
    total:    int = 0
    errors:   int = 0
    warnings: int = 0
    infos:    int = 0
    by_rule:  Dict[str, int] = field(default_factory=dict)

def _compute_stats(issues: List[Issue]) -> RunStats:
    stats = RunStats(total=len(issues))
    for iss in issues:
        sv = iss.severity.lower()
        if sv == 'error':
            stats.errors += 1
        elif sv == 'warning':
            stats.warnings += 1
        else:
            stats.infos += 1
        stats.by_rule[iss.rule] = stats.by_rule.get(iss.rule, 0) + 1
    return stats


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

@dataclass
class EngineResult:
    issues: List[Issue]
    stats:  RunStats


def run(
    topo: Topology,
    dm: DimensionMap,
    config: EngineConfig = None,
) -> EngineResult:
    """
    Run all enabled rule modules and return a unified EngineResult.

    Parameters
    ----------
    topo   : Topology from topology_builder.build()
    dm     : DimensionMap from dimension_parser.parse()
    config : EngineConfig (uses defaults if None)

    Returns
    -------
    EngineResult with sorted, deduplicated issues and run statistics
    """
    if config is None:
        config = EngineConfig()

    all_issues: List[Issue] = []

    # --- Machining rules ---
    if config.run_machining_rules:
        all_issues += _run_machining(topo, dm, config.machining)

    # --- Drawing quality rules ---
    if config.run_drawing_quality_rules:
        all_issues += _run_drawing_quality(topo, dm, config.drawing_quality)

    # --- Filter by skip list ---
    if config.skip_rules:
        all_issues = [i for i in all_issues if i.rule not in config.skip_rules]

    # --- Filter by minimum severity ---
    min_rank = _severity_rank(config.min_severity)
    all_issues = [i for i in all_issues if _severity_rank(i.severity) >= min_rank]

    # --- Deduplicate ---
    all_issues = _dedup(all_issues)

    # --- Sort ---
    all_issues = _sort_issues(all_issues)

    # --- Stats ---
    stats = _compute_stats(all_issues)

    return EngineResult(issues=all_issues, stats=stats)


def summary(result: EngineResult) -> str:
    s = result.stats
    lines = [
        f"Engine result: {s.total} issue(s) — "
        f"{s.errors} error(s), {s.warnings} warning(s), {s.infos} info(s)",
    ]
    if s.by_rule:
        lines.append("  By rule:")
        for rule_id in sorted(s.by_rule):
            lines.append(f"    {rule_id}: {s.by_rule[rule_id]}")
    return "\n".join(lines)
