"""
report_builder.py — Phase 8
Formats EngineResult as structured JSON report.
Output to stdout or file. Pure stdlib only.
"""

import json
import datetime
from typing import List, Dict, Any

from src.engine.rule_engine import EngineResult, RunStats
from src.dfm_rules.machining_rules import Issue


# ---------------------------------------------------------------------------
# Report schema
# ---------------------------------------------------------------------------

# Top-level report structure:
# {
#   "meta": {
#     "generated_at": ISO-8601,
#     "source_file": str,
#     "page_index": int,
#     "engine_version": str,
#   },
#   "summary": {
#     "total": int,
#     "errors": int,
#     "warnings": int,
#     "infos": int,
#     "by_rule": { rule_id: count }
#   },
#   "issues": [
#     {
#       "id": str,
#       "rule": str,
#       "severity": "error"|"warning"|"info",
#       "location": {"x": float, "y": float} | null,
#       "description": str,
#       "recommendation": str
#     },
#     ...
#   ]
# }

ENGINE_VERSION = "1.0.0"


# ---------------------------------------------------------------------------
# Serialisers
# ---------------------------------------------------------------------------

def _issue_to_dict(iss: Issue) -> Dict[str, Any]:
    return {
        "id":             iss.id,
        "rule":           iss.rule,
        "severity":       iss.severity,
        "location":       {"x": round(iss.location[0], 3),
                           "y": round(iss.location[1], 3)}
                          if iss.location else None,
        "description":    iss.description,
        "recommendation": iss.recommendation,
    }

def _stats_to_dict(stats: RunStats) -> Dict[str, Any]:
    return {
        "total":    stats.total,
        "errors":   stats.errors,
        "warnings": stats.warnings,
        "infos":    stats.infos,
        "by_rule":  dict(sorted(stats.by_rule.items())),
    }


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------

def build(
    result: EngineResult,
    source_file: str = "",
    page_index: int = 0,
) -> Dict[str, Any]:
    """
    Build the report dict from an EngineResult.

    Parameters
    ----------
    result      : EngineResult from rule_engine.run()
    source_file : path to the input PDF (for metadata)
    page_index  : which page was analysed

    Returns
    -------
    dict — full report, JSON-serialisable
    """
    return {
        "meta": {
            "generated_at":  datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
            "source_file":   source_file,
            "page_index":    page_index,
            "engine_version": ENGINE_VERSION,
        },
        "summary": _stats_to_dict(result.stats),
        "issues":  [_issue_to_dict(i) for i in result.issues],
    }


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def to_json_string(report: Dict[str, Any], indent: int = 2) -> str:
    """Serialise report dict to a JSON string."""
    return json.dumps(report, indent=indent, ensure_ascii=False)


def write_json(
    report: Dict[str, Any],
    path: str,
    indent: int = 2,
) -> None:
    """Write report dict to a JSON file at `path`."""
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=indent, ensure_ascii=False)


def print_json(report: Dict[str, Any], indent: int = 2) -> None:
    """Print report dict as JSON to stdout."""
    print(to_json_string(report, indent=indent))


# ---------------------------------------------------------------------------
# Human-readable text summary (optional, for --text mode)
# ---------------------------------------------------------------------------

_SEV_PREFIX = {"error": "[ERR]", "warning": "[WRN]", "info": "[INF]"}

def print_text(report: Dict[str, Any]) -> None:
    """Print a compact human-readable summary to stdout."""
    meta = report.get("meta", {})
    summ = report.get("summary", {})
    issues = report.get("issues", [])

    print("=" * 70)
    print(f"DFM SCAN REPORT  v{meta.get('engine_version','?')}")
    print(f"File   : {meta.get('source_file','(unknown)')}")
    print(f"Page   : {meta.get('page_index', 0)}")
    print(f"Time   : {meta.get('generated_at','')}")
    print("-" * 70)
    print(
        f"TOTAL  : {summ.get('total',0)}  "
        f"Errors: {summ.get('errors',0)}  "
        f"Warnings: {summ.get('warnings',0)}  "
        f"Info: {summ.get('infos',0)}"
    )
    print("=" * 70)

    if not issues:
        print("No issues found.")
        return

    for iss in issues:
        prefix = _SEV_PREFIX.get(iss["severity"], "[???]")
        loc = iss["location"]
        loc_str = f"  @ ({loc['x']:.1f}, {loc['y']:.1f})mm" if loc else ""
        print(f"{prefix} {iss['rule']}{loc_str}")
        print(f"       {iss['description']}")
        print(f"       → {iss['recommendation']}")
        print()
