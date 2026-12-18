"""Sentry stays off without a DSN, and nothing personal or secret is sent with it on."""

import sentry_sdk
from fastapi.testclient import TestClient
from gapquest_api import monitoring
from gapquest_api.main import app
from gapquest_api.monitoring import FILTERED, init_sentry, scrub, sentry_options

DSN = "https://public@o1.ingest.sentry.io/1"


def test_no_dsn_means_no_sentry(monkeypatch):
    called = []
    monkeypatch.setattr(sentry_sdk, "init", lambda **kw: called.append(kw))
    assert sentry_options({}) is None
    assert sentry_options({"SENTRY_DSN": "  "}) is None
    assert init_sentry({}) is False
    assert called == []


def test_app_runs_without_dsn(monkeypatch):
    monkeypatch.delenv("SENTRY_DSN", raising=False)
    assert init_sentry() is False
    assert not sentry_sdk.get_client().is_active()
    assert TestClient(app).get("/health").status_code == 200


def test_options_with_dsn(monkeypatch):
    called = []
    monkeypatch.setattr(sentry_sdk, "init", lambda **kw: called.append(kw))
    env = {"SENTRY_DSN": DSN, "SENTRY_RELEASE": "abc123", "FLY_APP_NAME": "gapquest"}
    assert init_sentry(env) is True
    (opts,) = called
    assert opts["dsn"] == DSN
    assert opts["environment"] == "production"
    assert opts["release"] == "abc123"
    assert opts["send_default_pii"] is False
    assert opts["include_local_variables"] is False
    assert opts["max_request_body_size"] == "never"
    assert 0 < opts["traces_sample_rate"] <= 0.1
    assert opts["before_send"] is scrub
    assert sentry_options({"SENTRY_DSN": DSN})["environment"] == "development"
    assert (
        sentry_options({"SENTRY_DSN": DSN, "SENTRY_ENVIRONMENT": "staging"})["environment"]
        == "staging"
    )


def test_scrub_removes_personal_data_and_secrets(monkeypatch):
    db_url = "postgresql://postgres.abc:s3cret@db.example.com:5432/postgres"
    monkeypatch.setenv("DATABASE_URL", db_url)
    event = {
        "user": {"email": "someone@example.com", "ip_address": "1.2.3.4"},
        "request": {
            "url": "https://getgapquest.com/v1/quests",
            "query_string": "lat=40.1&lon=-74.2",
            "headers": {"Authorization": "Bearer xyz", "User-Agent": "x"},
            "cookies": {"sb": "1"},
            "data": {"lat": 40.1},
        },
        "message": f"cannot connect to {db_url}",
        "extra": {
            "note": "mail someone@example.com about GET /v1/quests?lat=40.1&lon=-74.2",
            "dsn": "postgres://user:pw@other-host/db",
            "Authorization": "Bearer abc",
        },
        "exception": {
            "values": [{"stacktrace": {"frames": [{"function": "f", "vars": {"x": "1"}}]}}]
        },
        "spans": [{"data": {"http.query": "lat=40.1&lon=-74.2"}}],
    }
    out = scrub(event)
    text = repr(out)
    assert "user" not in out
    assert set(out["request"]) == {"url"}
    for leaked in ("someone@example.com", "s3cret", "pw@", "Bearer", "40.1", "-74.2"):
        assert leaked not in text, leaked
    assert "vars" not in out["exception"]["values"][0]["stacktrace"]["frames"][0]
    assert out["extra"]["Authorization"] == FILTERED
    assert out["spans"][0]["data"]["http.query"] == FILTERED
    assert "GET /v1/quests?" + FILTERED in out["extra"]["note"]


def test_scrub_keeps_ordinary_text():
    crumb = {"message": "Is the region loaded? yes", "category": "http"}
    assert scrub(dict(crumb)) == crumb


def test_secret_values_read_from_env(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert monitoring._secret_values() == []


def test_real_error_event_is_scrubbed(monkeypatch):
    """A real SDK client and FastAPI error: the event that would be sent is clean."""
    from fastapi import FastAPI
    from sentry_sdk.transport import Transport

    sent = []

    class Capture(Transport):
        def capture_envelope(self, envelope):
            sent.extend(item.payload.json for item in envelope.items if item.payload.json)

    monkeypatch.setenv("DATABASE_URL", "postgresql://u:hunter2@db.example.com/postgres")
    monkeypatch.setenv("SENTRY_AGENT_HINTS", "0")  # no setup tips printed at exit
    opts = sentry_options({"SENTRY_DSN": DSN})
    opts["traces_sample_rate"] = 1.0
    sentry_sdk.init(transport=Capture, **opts)
    try:
        demo = FastAPI()

        @demo.get("/boom")
        def boom(lat: float, lon: float):
            secret = "postgresql://u:hunter2@db.example.com/postgres"  # noqa: F841
            raise RuntimeError("failed for someone@example.com")

        client = TestClient(demo, raise_server_exceptions=False)
        response = client.get(
            "/boom?lat=40.1234&lon=-74.5678",
            headers={"Authorization": "Bearer abc.def", "Cookie": "sb=1"},
        )
        assert response.status_code == 500
        sentry_sdk.flush()
    finally:
        sentry_sdk.get_client().close()
        sentry_sdk.init()  # back to a client that sends nothing
    errors = [e for e in sent if e.get("exception")]
    assert errors, "the error was captured"
    # Source lines around each frame are this test's own code, so leave them out.
    for event in errors:
        for exc in event["exception"]["values"]:
            for frame in exc["stacktrace"]["frames"]:
                assert "vars" not in frame
                for key in ("pre_context", "context_line", "post_context"):
                    frame.pop(key, None)
    text = repr(sent)
    for leaked in ("40.1234", "-74.5678", "Bearer", "hunter2", "someone@example.com", "sb=1"):
        assert leaked not in text, leaked
    assert errors[0]["environment"] == "development"
