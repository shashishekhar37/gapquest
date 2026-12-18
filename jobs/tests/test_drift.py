import json
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
from gapquest_jobs import drift
from gapquest_jobs.drift import (
    THRESHOLDS,
    compare,
    make_profile,
    markdown,
    pick_baseline,
    psi,
    publish,
    run_check,
)

DAY = date(2026, 12, 17)


def _records(n_species: int = 50, per_year: int = 200, seed: int = 0, classes=("Aves",)):
    rng = np.random.default_rng(seed)
    rows = []
    for year in range(2017, 2027):
        for i in range(per_year):
            rows.append(
                {
                    "species_key": int(rng.integers(1, n_species + 1)),
                    "year": year,
                    "class_name": classes[i % len(classes)],
                    "lat": 40.0,
                    "lon": -74.0,
                }
            )
    return pl.DataFrame(rows)


def _features(seed: int = 0, n: int = 5000, shift: float = 0.0):
    rng = np.random.default_rng(seed)
    return pl.DataFrame(
        {
            "psi": rng.uniform(0, 1, n) + shift,
            "log_effort": rng.normal(2, 1, n),
            "group": rng.choice(["Aves", "Insecta"], n).tolist(),
        }
    )


def test_psi_is_zero_for_same_and_large_for_different_shares():
    a = np.array([0.25, 0.25, 0.25, 0.25])
    assert psi(a, a) == pytest.approx(0.0)
    assert psi(a, np.array([0.7, 0.1, 0.1, 0.1])) > THRESHOLDS["feature_psi"]
    assert np.isfinite(psi(a, np.array([1.0, 0.0, 0.0, 0.0])))  # empty bins stay finite


def test_pick_baseline_prefers_a_month_old_profile():
    history = [{"date": (DAY - timedelta(days=d)).isoformat()} for d in (40, 31, 25, 3, 0)]
    assert pick_baseline(history, DAY)["date"] == (DAY - timedelta(days=31)).isoformat()
    young = [{"date": (DAY - timedelta(days=d)).isoformat()} for d in (5, 2, 0)]
    assert pick_baseline(young, DAY)["date"] == (DAY - timedelta(days=5)).isoformat()
    assert pick_baseline([{"date": DAY.isoformat()}], DAY) is None


def test_same_data_raises_no_warning():
    records, features = _records(), _features()
    base = make_profile(records, features, DAY - timedelta(days=30))
    now = make_profile(records, _features(seed=1), DAY)
    checks = compare(base, now, _features(seed=1))
    assert checks and not any(c["warn"] for c in checks)
    names = {c["check"] for c in checks}
    assert {"psi.psi", "psi.log_effort", "psi.group", "class_mix_psi"} <= names


def test_shifted_feature_warns():
    base = make_profile(_records(), _features(), DAY - timedelta(days=30))
    shifted = _features(seed=1, shift=0.5)
    checks = {c["check"]: c for c in compare(base, make_profile(_records(), shifted, DAY), shifted)}
    assert checks["psi.psi"]["warn"]
    assert not checks["psi.log_effort"]["warn"]


def test_record_checks_catch_lost_records_new_species_and_class_mix():
    base = make_profile(_records(), None, DAY - timedelta(days=30))
    # Half of 2018 gone, 30% more species, a new class.
    lost = _records(n_species=80, classes=("Aves", "Insecta")).filter(
        (pl.col("year") != 2018) | (pl.int_range(pl.len()) % 2 == 0)
    )
    checks = {c["check"]: c for c in compare(base, make_profile(lost, None, DAY))}
    assert checks["settled_years_changed"]["warn"]
    assert "2018" in checks["settled_years_changed"]["detail"]
    assert checks["new_species_share"]["warn"]
    assert checks["class_mix_psi"]["warn"]
    # 5% fewer records overall in shared years: right at the edge, not past it.
    assert checks["records_change"]["value"] == pytest.approx(-0.05)


def test_newest_years_may_grow():
    base = make_profile(_records(), None, DAY - timedelta(days=30))
    grown = pl.concat([_records(), _records(per_year=10).filter(pl.col("year") >= 2025)])
    checks = {c["check"]: c for c in compare(base, make_profile(grown, None, DAY))}
    assert not checks["settled_years_changed"]["warn"]
    assert not checks["records_change"]["warn"]


def test_missing_p_find_is_not_a_warning_but_a_missing_input_is():
    with_p = _features().with_columns(pl.col("psi").alias("p_find"))
    base = make_profile(_records(), with_p, DAY - timedelta(days=30))
    without = _features().drop("psi")
    checks = {c["check"]: c for c in compare(base, make_profile(_records(), without, DAY), without)}
    assert not checks["missing.p_find"]["warn"]
    assert checks["missing.psi"]["warn"]


def test_run_check_keeps_history_and_writes_markdown(tmp_path):
    path = tmp_path / "drift-history.json"
    records, features = _records(), _features()
    first = run_check(path, records, features, DAY - timedelta(days=50), "search")
    assert first["status"] == "no_baseline"
    run_check(path, records, features, DAY - timedelta(days=30), "search")
    report = run_check(path, records, _features(seed=1, shift=0.5), DAY, "download")
    assert report["status"] == "warn" and report["baseline_age_days"] == 30
    assert "source changed" in report["note"]
    # The 50-day-old profile is dropped; one profile per day.
    run_check(path, records, features, DAY, "download")
    dates = [p["date"] for p in json.loads(path.read_text())]
    assert dates == [(DAY - timedelta(days=30)).isoformat(), DAY.isoformat()]
    md = markdown(report, "us-nj")
    assert "| psi.psi |" in md and "WARN" in md
    assert "baseline" in markdown(first, "us-nj")


def test_publish_writes_github_summary_and_warnings(tmp_path, capsys):
    summary = tmp_path / "summary.md"
    base = make_profile(_records(), _features(), DAY - timedelta(days=30))
    shifted = _features(seed=1, shift=0.5)
    checks = compare(base, make_profile(_records(), shifted, DAY), shifted)
    report = {
        "date": DAY.isoformat(),
        "records": 2000,
        "status": "warn",
        "baseline_date": base["date"],
        "baseline_age_days": 30,
        "baseline_records": 2000,
        "warnings": sum(c["warn"] for c in checks),
        "checks": checks,
    }
    publish(report, "us-nj", {"GITHUB_ACTIONS": "true", "GITHUB_STEP_SUMMARY": str(summary)})
    assert "::warning title=Drift us-nj::psi.psi" in capsys.readouterr().out
    assert "### Drift check: us-nj" in summary.read_text()
    assert drift.metrics(report)["psi.psi"] > THRESHOLDS["feature_psi"]


def test_drift_check_never_raises(tmp_path):
    class Boom:
        height = 1

        def sample(self, *a, **k):
            raise RuntimeError("boom")

    assert drift.drift_check(tmp_path, "us-nj", _records(), Boom(), 40.0, 1.0) is None
