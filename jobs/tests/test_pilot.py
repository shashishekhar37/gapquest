import math
from datetime import UTC, datetime, timedelta

import pytest
from gapquest_jobs.pilot import (
    bootstrap_ci,
    entropy,
    pilot_report,
    realized_bits,
    sign_test,
)

T0 = datetime(2027, 1, 10, 12, tzinfo=UTC)
INTERLEAVED = {"ranker-2027": "interleaved"}


def ev(client, event, quest, minutes=0, **kw):
    return {
        "client_id": client,
        "event": event,
        "quest_id": quest,
        "created_at": (T0 + timedelta(minutes=minutes)).isoformat(),
        **kw,
    }


def imp(client, quest, team, list_id, minutes=0, p=0.5, d=0.5, arms=INTERLEAVED):
    return ev(
        client,
        "impression",
        quest,
        minutes,
        ranker=team,
        list_id=list_id,
        arms=arms,
        p_present=p,
        p_detect=d,
    )


def test_realized_bits():
    assert realized_bits("found", 0.5, 0.5) == pytest.approx(1.0)
    # A miss at p=0.5, d=0.5 moves the belief to 1/3.
    assert realized_bits("not_found", 0.5, 0.5) == pytest.approx(1 - entropy(1 / 3))
    assert realized_bits("not_found", 0.8, 0.2) < 0  # a miss on a likely quest adds doubt


def test_sign_test_and_bootstrap():
    assert sign_test(0, 0) == 1.0
    assert sign_test(10, 0) == pytest.approx(2 / 2**10)
    assert sign_test(5, 5) == 1.0
    assert bootstrap_ci([1.0]) is None
    lo, hi = bootstrap_ci([0.5, 1.0, 1.5, 2.0])
    assert 0.5 <= lo < 1.25 < hi <= 2.0


def test_outcomes_are_credited_to_the_team_that_showed_the_quest():
    events = [
        imp("gq-a0000001", "us-nj:1:1:1", "voi", "L1"),
        imp("gq-a0000001", "us-nj:1:2:2", "weighted", "L1"),
        ev("gq-a0000001", "start", "us-nj:1:1:1", 1, list_id="L1", arms=INTERLEAVED),
        ev("gq-a0000001", "found", "us-nj:1:1:1", 30, arms=INTERLEAVED),
        ev("gq-a0000001", "not_found", "us-nj:1:2:2", 60, arms=INTERLEAVED),
        # Too late to credit: more than 7 days after the impression.
        imp("gq-b0000002", "us-nj:1:3:3", "voi", "L2"),
        ev("gq-b0000002", "found", "us-nj:1:3:3", 60 * 24 * 8, arms=INTERLEAVED),
        # Not interleaved (experiment off): never credited.
        imp("gq-c0000003", "us-nj:1:4:4", "voi", "L3", arms=None),
        ev("gq-c0000003", "found", "us-nj:1:4:4", 5),
        # Test and maintainer ids are left out.
        imp("smoketest-0001", "us-nj:1:1:1", "voi", "L4"),
        imp("gq-me0000001", "us-nj:1:1:1", "voi", "L5"),
        ev("gq-me0000001", "found", "us-nj:1:1:1", 5, arms=INTERLEAVED),
    ]
    r = pilot_report(events, exclude=["gq-me0000001"])
    rk = r["ranker-2027"]
    assert r["installs"] == 3
    assert rk["primary"]["installs_with_outcomes"] == 1
    expected = 1.0 - (1 - entropy(1 / 3))
    assert rk["primary"]["mean_difference"] == pytest.approx(expected, abs=1e-4)
    assert rk["primary"]["voi_ahead"] == 1 and rk["primary"]["weighted_ahead"] == 0
    assert rk["preference"] == {
        "lists_with_starts": 1,
        "voi_wins": 1,
        "weighted_wins": 0,
        "ties": 0,
        "sign_test_p": 1.0,
    }
    assert rk["teams"]["voi"]["finds"] == 1 and rk["teams"]["weighted"]["outcomes"] == 1
    assert rk["teams"]["voi"]["impressions"] == 2  # L1 and L2


def test_coordination_counts_spread_and_overlap_by_arm():
    on = {"coordination-2027": "on"}
    off = {"coordination-2027": "off"}
    events = [
        ev("gq-on000001", "start", "us-nj:1:1:10", 0, arms=on),
        ev("gq-on000002", "start", "us-nj:1:2:11", 1, arms=on),
        ev("gq-off00001", "start", "us-nj:1:1:10", 2, arms=off),
        ev("gq-off00002", "start", "us-nj:1:1:10", 3, arms=off),
    ]
    arms = pilot_report(events)["coordination-2027"]["arms"]
    assert arms["on"]["distinct_cells_per_100_starts"] == 100.0
    assert arms["on"]["share_on_quests_others_held"] == 0.0
    assert arms["off"]["distinct_cells_per_100_starts"] == 50.0
    assert arms["off"]["share_on_quests_others_held"] == 1.0


def test_empty_pilot_reports_nothing_without_failing():
    r = pilot_report([])
    assert r["ranker-2027"]["primary"]["mean_difference"] is None
    assert r["coordination-2027"]["arms"]["on"]["starts"] == 0
    assert not math.isnan(r["ranker-2027"]["preference"]["sign_test_p"])


def test_cli_reads_the_local_events_file(tmp_path, capsys):
    import json
    import sqlite3

    from gapquest_jobs.cli import main

    path = tmp_path / "reports.sqlite"
    with sqlite3.connect(path) as db:
        db.execute(
            "create table quest_events (id integer primary key, created_at text, client_id text, "
            "list_id text, event text, quest_id text, ranker text, arms text, p_present real, "
            "p_detect real)"
        )
        rows = [
            imp("gq-a0000001", "us-nj:1:1:1", "voi", "L1"),
            ev("gq-a0000001", "found", "us-nj:1:1:1", 30, arms=INTERLEAVED),
        ]
        for r in rows:
            db.execute(
                "insert into quest_events (created_at, client_id, list_id, event, quest_id, "
                "ranker, arms, p_present, p_detect) values (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    r["created_at"],
                    r["client_id"],
                    r.get("list_id"),
                    r["event"],
                    r["quest_id"],
                    r.get("ranker"),
                    json.dumps(r["arms"]),
                    r.get("p_present"),
                    r.get("p_detect"),
                ),
            )
    out = tmp_path / "pilot.json"
    main(["pilot-report", "--events", str(path), "--out", str(out)])
    report = json.loads(out.read_text())
    assert report["ranker-2027"]["primary"]["mean_difference"] == 1.0
    assert '"ranker-2027"' in capsys.readouterr().out


def test_db_size_needs_a_database(monkeypatch):
    from gapquest_jobs.cli import main

    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(SystemExit, match="needs DATABASE_URL"):
        main(["db-size"])


BOTH = {"ranker-2027": "interleaved", "coordination-2027": "on"}


def write_events(path, rows):
    """A quest_events table like the API's SQLite file, with these rows."""
    import json
    import sqlite3

    cols = ("created_at", "client_id", "list_id", "event", "quest_id", "ranker")
    with sqlite3.connect(path) as db:
        db.execute(
            "create table quest_events (id integer primary key, created_at text, client_id text, "
            "list_id text, event text, quest_id text, ranker text, arms text, p_present real, "
            "p_detect real)"
        )
        for r in rows:
            db.execute(
                f"insert into quest_events ({', '.join(cols)}, arms, p_present, p_detect) "
                "values (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    *(r.get(c) for c in cols),
                    json.dumps(r["arms"]) if r.get("arms") else None,
                    r.get("p_present"),
                    r.get("p_detect"),
                ),
            )


def test_only_events_inside_the_pilot_window_count():
    from gapquest_jobs.pilot import pilot_window

    window = pilot_window(T0.date())
    assert window[1] - window[0] == timedelta(weeks=6)
    day = 24 * 60
    events = [
        # A tester's list the day before launch: left out.
        imp("gq-a0000001", "us-nj:1:1:1", "voi", "L0", minutes=-day),
        ev("gq-a0000001", "found", "us-nj:1:1:1", -day + 30, arms=INTERLEAVED),
        # During the pilot.
        imp("gq-b0000002", "us-nj:1:2:2", "weighted", "L1"),
        ev("gq-b0000002", "found", "us-nj:1:2:2", 30, arms=INTERLEAVED),
        # After the six weeks: left out.
        imp("gq-c0000003", "us-nj:1:3:3", "voi", "L2", minutes=43 * day),
        ev("gq-c0000003", "found", "us-nj:1:3:3", 43 * day + 30, arms=INTERLEAVED),
    ]
    everything = pilot_report(events)
    assert everything["window"] is None
    assert everything["ranker-2027"]["primary"]["installs_with_outcomes"] == 3
    r = pilot_report(events, window=window)
    assert r["window"] == [window[0].isoformat(), window[1].isoformat()]
    assert r["installs"] == 1
    assert r["ranker-2027"]["primary"]["mean_difference"] == pytest.approx(-1.0)


def test_naive_times_are_read_as_utc():
    from gapquest_jobs.pilot import pilot_window

    naive = (T0 + timedelta(minutes=5)).replace(tzinfo=None).isoformat()
    events = [{**imp("gq-a0000001", "us-nj:1:1:1", "voi", "L1"), "created_at": naive}]
    assert pilot_report(events, window=pilot_window(T0.date()))["events"] == 1


def test_exclude_file_skips_comments_and_blank_lines(tmp_path):
    from gapquest_jobs.pilot import read_exclude

    path = tmp_path / "exclude.txt"
    path.write_text("# header\n\ngq-me0000001  # my phone\ngq-tester0001\n")
    assert read_exclude(path) == ["gq-me0000001", "gq-tester0001"]


def test_launch_check_passes_when_impressions_carry_everything():
    from gapquest_jobs.pilot import launch_check

    events = [
        imp("gq-a0000001", "us-nj:1:1:1", "voi", "L1", arms=BOTH),
        imp("gq-a0000001", "us-nj:1:2:2", "weighted", "L1", arms=BOTH),
        # Before `since`: not looked at.
        imp("gq-a0000001", "us-nj:1:3:3", "weighted", "L0", minutes=-120, arms={}),
    ]
    r = launch_check(events, since=T0 - timedelta(minutes=1))
    assert r["ok"] and r["problems"] == []
    assert r["impressions"] == 2 and r["lists"] == 1
    assert set(r["checks"].values()) == {1.0}


def test_launch_check_names_each_problem():
    from gapquest_jobs.pilot import launch_check

    since = T0 - timedelta(minutes=1)
    assert launch_check([], since)["problems"] == ["no_impressions"]
    # Only the ranker experiment switched on, and one impression without a belief.
    events = [
        imp("gq-a0000001", "us-nj:1:1:1", "voi", "L1"),
        imp("gq-a0000001", "us-nj:1:2:2", "weighted", "L1"),
        imp("gq-b0000002", "us-nj:1:2:2", "weighted", "L2", p=None),
    ]
    r = launch_check(events, since)
    assert not r["ok"]
    assert r["problems"] == ["coordination_arm", "belief"]
    assert r["checks"]["belief"] == pytest.approx(2 / 3, abs=1e-4)
    one_team = [imp("gq-a0000001", "us-nj:1:1:1", "voi", "L1", arms=BOTH)]
    assert launch_check(one_team, since)["problems"] == ["both_teams"]


def test_cli_window_and_exclude_file(tmp_path):
    import json

    from gapquest_jobs.cli import main

    day = 24 * 60
    db = tmp_path / "events.sqlite"
    write_events(
        db,
        [
            imp("gq-me0000001", "us-nj:1:1:1", "voi", "L1"),
            ev("gq-me0000001", "found", "us-nj:1:1:1", 30, arms=INTERLEAVED),
            imp("gq-b0000002", "us-nj:1:2:2", "voi", "L2"),
            ev("gq-b0000002", "found", "us-nj:1:2:2", 30, arms=INTERLEAVED),
            imp("gq-c0000003", "us-nj:1:3:3", "voi", "L3", minutes=-2 * day),
            ev("gq-c0000003", "found", "us-nj:1:3:3", -2 * day + 30, arms=INTERLEAVED),
        ],
    )
    exclude = tmp_path / "exclude.txt"
    exclude.write_text("gq-me0000001 # maintainer\n")
    out = tmp_path / "pilot.json"
    main(
        [
            "pilot-report",
            "--events",
            str(db),
            "--exclude-file",
            str(exclude),
            "--start",
            T0.date().isoformat(),
            "--out",
            str(out),
        ]
    )
    report = json.loads(out.read_text())
    assert report["installs"] == 1 and report["excluded_installs"] == 1
    assert report["window"][0].startswith(T0.date().isoformat())


def test_cli_pilot_check_fails_without_the_experiments(tmp_path, capsys):
    from gapquest_jobs.cli import main

    now = datetime.now(UTC).isoformat()
    db = tmp_path / "events.sqlite"
    write_events(
        db,
        [
            {**imp("gq-a0000001", "us-nj:1:1:1", "voi", "L1", arms=BOTH), "created_at": now},
            {**imp("gq-a0000001", "us-nj:1:2:2", "weighted", "L1", arms=BOTH), "created_at": now},
        ],
    )
    main(["pilot-check", "--events", str(db), "--hours", "1"])
    assert '"ok": true' in capsys.readouterr().out

    off = tmp_path / "off.sqlite"
    row = imp("gq-a0000001", "us-nj:1:1:1", "weighted", "L1", arms={})
    write_events(off, [{**row, "created_at": now}])
    with pytest.raises(SystemExit, match="ranker_arm"):
        main(["pilot-check", "--events", str(off), "--hours", "1"])
