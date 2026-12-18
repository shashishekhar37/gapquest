"""Nightly drift check: are tonight's records and model inputs much like last month's?

Each night `refresh` saves a small profile of its records and of the `p_find`
model's inputs (counts by year and class, the species seen, a 10-bin histogram of
each feature) to `drift-history.json`, and compares tonight's data with the profile
from about a month ago (`pick_baseline`). The check only warns: it never fails the
run. Warnings go to the log, to the GitHub job summary (a Markdown table) and, with
`--track`, to MLflow (metrics `drift.*`, tag `drift`, file `drift.json`).

Plain Polars and NumPy, not Evidently: Evidently brings in dozens of packages
(plotly, nltk, ...) for what is here about 200 lines. What is checked and what to do
when it warns: docs/mlops.md.
"""

from __future__ import annotations

import json
import logging
import math
import os
from collections.abc import Mapping
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

log = logging.getLogger("gapquest_jobs")

HISTORY_FILE = "drift-history.json"
REPORT_FILE = "drift.json"

# Every threshold in one place, with the reason for its value.
THRESHOLDS: dict[str, float] = {
    # Population stability index of a model input (or of p_find) against last
    # month. The usual rule of thumb: under 0.1 no change, 0.1-0.25 some change,
    # over 0.25 a large change worth a look.
    "feature_psi": 0.25,
    # Share of a feature's values that are missing, change in percentage points.
    # The inputs are filled in by the job, so new gaps point to a broken join.
    "feature_null_change": 0.05,
    # PSI of the records' class mix (birds, insects, plants, ...). The mix of a
    # region's records moves slowly; a jump of 0.1 means a big dataset was added or
    # dropped.
    "class_psi": 0.10,
    # Records in years both months cover: GBIF only adds records, so a fall of more
    # than 5% means records or whole datasets went missing.
    "records_drop": 0.05,
    # Records in years both months cover: growth of more than 50% in a month is
    # expected only when the source changes (search API -> monthly download).
    "records_growth": 0.50,
    # A settled year (two or more years back) gaining or losing more than 10% of its
    # records. The two newest years grow every night and are not checked.
    "year_change": 0.10,
    # Share of tonight's species that were not in last month's records. New
    # species for a region are rare; more than 5% suggests a taxonomy change (GBIF
    # Backbone vs the new checklist) or a new source.
    "new_species_share": 0.05,
}

# The baseline: the profile closest to 30 days old, and at least 21 days old when
# there is one. History older than 45 days is dropped.
TARGET_DAYS = 30
MIN_DAYS = 21
KEEP_DAYS = 45
BINS = 10
FEATURE_SAMPLE = 200_000  # (cell, species) pairs; plenty for 10-bin histograms
EPS = 1e-4  # stands in for an empty bin, so the PSI stays finite


def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    """Population stability index between two sets of bin shares."""
    e = np.clip(np.asarray(expected, dtype=float), EPS, None)
    a = np.clip(np.asarray(actual, dtype=float), EPS, None)
    e, a = e / e.sum(), a / a.sum()
    return float(np.sum((a - e) * np.log(a / e)))


def _shares(values: np.ndarray, cuts: list[float]) -> list[float]:
    idx = np.searchsorted(np.asarray(cuts, dtype=float), values, side="right")
    counts = np.bincount(idx, minlength=len(cuts) + 1).astype(float)
    return (counts / max(len(values), 1)).tolist()


def _numeric_profile(col: pl.Series) -> dict[str, Any]:
    total = col.len()
    values = col.drop_nulls().drop_nans().to_numpy().astype(float)
    if len(values) == 0:
        return {"null_share": 1.0, "cuts": [], "shares": [], "mean": None}
    cuts = np.unique(np.quantile(values, np.linspace(0, 1, BINS + 1)[1:-1])).tolist()
    return {
        "null_share": 1 - len(values) / max(total, 1),
        "cuts": cuts,
        "shares": _shares(values, cuts),
        "mean": float(values.mean()),
    }


def _category_shares(col: pl.Series) -> dict[str, float]:
    counts = col.cast(pl.Utf8).fill_null("other").value_counts()
    total = counts["count"].sum()
    return {str(k): n / total for k, n in counts.iter_rows()} if total else {}


def _category_psi(base: Mapping[str, float], now: Mapping[str, float]) -> float:
    keys = sorted(set(base) | set(now))
    expected = np.array([base.get(k, 0.0) for k in keys])
    return psi(expected, np.array([now.get(k, 0.0) for k in keys]))


def feature_columns(features: pl.DataFrame) -> list[str]:
    """Numeric model inputs present in `features`, plus the served `p_find`."""
    from .learned import NUMERIC_FEATURES

    return [c for c in (*NUMERIC_FEATURES, "p_find") if c in features.columns]


def make_profile(
    records: pl.DataFrame,
    features: pl.DataFrame | None,
    day: date,
    source: str | None = None,
) -> dict[str, Any]:
    """A small summary of tonight's records and model inputs."""
    by_year = (
        records.group_by("year").len().sort("year")
        if "year" in records.columns
        else pl.DataFrame({"year": [], "len": []})
    )
    classes = records["class_name"] if "class_name" in records.columns else None
    profile: dict[str, Any] = {
        "date": day.isoformat(),
        "source": source,
        "records": records.height,
        "records_by_year": {str(y): n for y, n in by_year.iter_rows() if y is not None},
        "class_shares": _category_shares(classes) if classes is not None else {},
        "species": sorted(int(s) for s in records["species_key"].unique().drop_nulls()),
        "features": {},
        "groups": {},
    }
    if features is not None and features.height:
        profile["features"] = {c: _numeric_profile(features[c]) for c in feature_columns(features)}
        if "group" in features.columns:
            profile["groups"] = _category_shares(features["group"])
    return profile


def pick_baseline(history: list[dict[str, Any]], day: date) -> dict[str, Any] | None:
    """The profile closest to TARGET_DAYS old, among those at least MIN_DAYS old; if
    none is that old yet, the oldest one from before today."""
    aged = [((day - date.fromisoformat(p["date"])).days, p) for p in history]
    aged = [(age, p) for age, p in aged if age >= 1]
    if not aged:
        return None
    old = [(age, p) for age, p in aged if age >= MIN_DAYS]
    if old:
        return min(old, key=lambda ap: abs(ap[0] - TARGET_DAYS))[1]
    return max(aged, key=lambda ap: ap[0])[1]


def _check(name: str, value: float | None, limit: float, warn: bool, detail: str = "") -> dict:
    return {"check": name, "value": value, "threshold": limit, "warn": warn, "detail": detail}


def compare(
    baseline: Mapping[str, Any],
    current: Mapping[str, Any],
    features: pl.DataFrame | None = None,
) -> list[dict[str, Any]]:
    """All checks of `current` (with tonight's raw `features`) against `baseline`."""
    th = THRESHOLDS
    checks: list[dict[str, Any]] = []
    this_year = date.fromisoformat(current["date"]).year

    base_years, now_years = baseline["records_by_year"], current["records_by_year"]
    shared = sorted(set(base_years) & set(now_years))
    b_total = sum(base_years[y] for y in shared)
    n_total = sum(now_years[y] for y in shared)
    change = (n_total - b_total) / b_total if b_total else 0.0
    checks.append(
        _check(
            "records_change",
            change,
            th["records_drop"],
            change < -th["records_drop"] or change > th["records_growth"],
            f"{b_total:,} -> {n_total:,} records in {len(shared)} shared years "
            f"(warns below -{th['records_drop']:.0%} or above +{th['records_growth']:.0%})",
        )
    )
    moved = []
    for y in shared:
        if int(y) <= this_year - 2 and base_years[y]:
            c = (now_years[y] - base_years[y]) / base_years[y]
            if abs(c) > th["year_change"]:
                moved.append(f"{y}: {base_years[y]:,} -> {now_years[y]:,}")
    checks.append(
        _check(
            "settled_years_changed", len(moved), th["year_change"], bool(moved), "; ".join(moved)
        )
    )
    if baseline["class_shares"] and current["class_shares"]:
        v = _category_psi(baseline["class_shares"], current["class_shares"])
        checks.append(_check("class_mix_psi", v, th["class_psi"], v > th["class_psi"]))
    base_species = set(baseline["species"])
    now_species = current["species"]
    new = [s for s in now_species if s not in base_species]
    share = len(new) / len(now_species) if now_species else 0.0
    checks.append(
        _check(
            "new_species_share",
            share,
            th["new_species_share"],
            share > th["new_species_share"],
            f"{len(new)} of {len(now_species)} species",
        )
    )

    for name, base in baseline.get("features", {}).items():
        now = current.get("features", {}).get(name)
        if now is None:
            # p_find is missing when tonight's model failed its gate (logged already).
            warn = name != "p_find"
            checks.append(_check(f"missing.{name}", None, 0, warn, "not computed tonight"))
            continue
        if base["cuts"] or base["shares"]:
            values = (
                features[name].drop_nulls().drop_nans().to_numpy().astype(float)
                if features is not None and name in features.columns
                else None
            )
            if values is not None and len(values):
                v = psi(np.array(base["shares"]), np.array(_shares(values, base["cuts"])))
                checks.append(_check(f"psi.{name}", v, th["feature_psi"], v > th["feature_psi"]))
        dn = now["null_share"] - base["null_share"]
        checks.append(
            _check(
                f"null_change.{name}",
                dn,
                th["feature_null_change"],
                abs(dn) > th["feature_null_change"],
            )
        )
    if baseline.get("groups") and current.get("groups"):
        v = _category_psi(baseline["groups"], current["groups"])
        checks.append(_check("psi.group", v, th["feature_psi"], v > th["feature_psi"]))
    return checks


def run_check(
    history_path: Path,
    records: pl.DataFrame,
    features: pl.DataFrame | None,
    day: date | None = None,
    source: str | None = None,
) -> dict[str, Any]:
    """Compare tonight with last month's profile, add tonight's profile to the
    history file (one per day, KEEP_DAYS kept) and return the report."""
    day = day or datetime.now(UTC).date()
    history: list[dict[str, Any]] = []
    if history_path.exists():
        history = json.loads(history_path.read_text())
    current = make_profile(records, features, day, source)
    baseline = pick_baseline(history, day)
    report: dict[str, Any] = {
        "date": day.isoformat(),
        "thresholds": THRESHOLDS,
        "records": current["records"],
        "source": source,
    }
    if baseline is None:
        report |= {"status": "no_baseline", "baseline_date": None, "checks": []}
    else:
        checks = compare(baseline, current, features)
        warned = [c for c in checks if c["warn"]]
        report |= {
            "status": "warn" if warned else "ok",
            "baseline_date": baseline["date"],
            "baseline_age_days": (day - date.fromisoformat(baseline["date"])).days,
            "baseline_records": baseline["records"],
            "baseline_source": baseline.get("source"),
            "warnings": len(warned),
            "checks": checks,
        }
        if baseline.get("source") != source:
            report["note"] = (
                f"the record source changed ({baseline.get('source')} -> {source}): "
                "large changes are expected"
            )
    history = [p for p in history if p["date"] != current["date"]] + [current]
    history = [p for p in history if (day - date.fromisoformat(p["date"])).days <= KEEP_DAYS]
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text(json.dumps(sorted(history, key=lambda p: p["date"])))
    return report


def _fmt(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.3f}" if math.isfinite(v) else str(v)
    return str(v)


def markdown(report: Mapping[str, Any], region: str) -> str:
    """The report as a Markdown table for the GitHub job summary."""
    head = f"### Drift check: {region}\n\n"
    if report["status"] == "no_baseline":
        return head + "No earlier profile yet: tonight's is saved as a baseline.\n"
    lines = [
        head
        + f"Tonight ({report['date']}, {report['records']:,} records) against "
        + f"{report['baseline_date']} ({report['baseline_age_days']} days ago, "
        + f"{report['baseline_records']:,} records): **{report['status'].upper()}**, "
        + f"{report['warnings']} warning(s).\n",
    ]
    if report.get("note"):
        lines.append(f"Note: {report['note']}.\n")
    lines += ["| Check | Value | Threshold | Status | Detail |", "|---|---|---|---|---|"]
    for c in report["checks"]:
        status = "WARN" if c["warn"] else "ok"
        lines.append(
            f"| {c['check']} | {_fmt(c['value'])} | {_fmt(c['threshold'])} | {status} "
            f"| {c['detail']} |"
        )
    return "\n".join(lines) + "\n"


def metrics(report: Mapping[str, Any]) -> dict[str, float]:
    """Numeric check values, for MLflow."""
    out = {
        c["check"]: float(c["value"])
        for c in report.get("checks", [])
        if isinstance(c["value"], int | float) and not isinstance(c["value"], bool)
    }
    out["warnings"] = float(report.get("warnings", 0))
    return out


def publish(report: Mapping[str, Any], region: str, env: Mapping[str, str] | None = None) -> None:
    """Log warnings; on GitHub Actions also add `::warning::` lines and append the
    Markdown table to the job summary."""
    env = os.environ if env is None else env
    on_github = env.get("GITHUB_ACTIONS") == "true"
    for c in report.get("checks", []):
        if c["warn"]:
            text = f"{c['check']} = {_fmt(c['value'])} (threshold {_fmt(c['threshold'])})"
            if c["detail"]:
                text += f": {c['detail']}"
            log.warning("drift %s: %s", region, text)
            if on_github:
                print(f"::warning title=Drift {region}::{text}", flush=True)
    summary = env.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as f:
            f.write(markdown(report, region) + "\n")


def drift_check(
    out_dir: Path,
    region: str,
    records: pl.DataFrame,
    gaps: pl.DataFrame,
    lat0: float,
    cell_km: float,
    tracker: Any = None,
    source: str | None = None,
    day: date | None = None,
) -> dict[str, Any] | None:
    """The nightly step: build the model inputs for a sample of tonight's (cell,
    species) pairs, run the check, write `drift.json`, publish it and log it to
    MLflow. Any error is logged and swallowed: drift never fails the run."""
    try:
        from .evaluate import add_features

        sample = gaps.sample(min(gaps.height, FEATURE_SAMPLE), seed=7) if gaps.height else gaps
        features = add_features(sample, records, lat0, cell_km) if sample.height else None
        report = run_check(out_dir / HISTORY_FILE, records, features, day, source)
        (out_dir / REPORT_FILE).write_text(json.dumps(report, indent=2))
        publish(report, region)
        if tracker is not None:
            tracker.metrics(metrics(report), "drift")
            tracker.tags({"drift": report["status"]})
            tracker.report(report, REPORT_FILE)
        log.info("drift check: %s", report["status"])
        return report
    except Exception as e:  # noqa: BLE001 - a warning, never a failed run
        log.warning("drift check could not run: %s", e)
        return None
