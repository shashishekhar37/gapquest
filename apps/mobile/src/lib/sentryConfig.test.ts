import assert from "node:assert/strict";
import { test } from "node:test";
import { FILTERED, scrub, sentryOptions } from "./sentryConfig.ts";

const DSN = "https://public@o1.ingest.sentry.io/1";

test("no DSN means Sentry stays off", () => {
  assert.equal(sentryOptions({}), null);
  assert.equal(sentryOptions({ dsn: "" }), null);
  assert.equal(sentryOptions({ dsn: "   " }), null);
});

test("with a DSN: no personal data, low trace rate, tags", () => {
  const o = sentryOptions({ dsn: DSN, release: "abc123" });
  assert.ok(o);
  assert.equal(o.dsn, DSN);
  assert.equal(o.sendDefaultPii, false);
  assert.equal(o.attachScreenshot, false);
  assert.equal(o.attachViewHierarchy, false);
  assert.ok(o.tracesSampleRate > 0 && o.tracesSampleRate <= 0.1);
  assert.equal(o.environment, "production");
  assert.equal(o.release, "abc123");
  assert.equal(sentryOptions({ dsn: DSN, dev: true })?.environment, "development");
  assert.equal(sentryOptions({ dsn: DSN, environment: "staging" })?.environment, "staging");
  assert.equal(sentryOptions({ dsn: DSN })?.release, undefined);
});

test("scrub removes position, emails, tokens and the user", () => {
  const event = {
    user: { id: "install-id", email: "someone@example.com" },
    request: {
      url: "https://getgapquest.com/v1/quests?lat=40.1&lon=-74.2",
      method: "GET",
      headers: { Authorization: "Bearer xyz" },
      cookies: "sb=1",
      data: '{"lat":40.1}',
    },
    message: "sign-in failed for someone@example.com",
    breadcrumbs: [
      { category: "fetch", data: { url: "/v1/quests?lat=40.1&lon=-74.2", status_code: 500 } },
    ],
    extra: { access_token: "abc", note: "ok" },
  };
  const out = scrub(event);
  const text = JSON.stringify(out);
  for (const leaked of ["someone@example.com", "install-id", "Bearer", "sb=1", "40.1", "-74.2", "abc"]) {
    assert.ok(!text.includes(leaked), leaked);
  }
  assert.equal("user" in out, false);
  assert.deepEqual(Object.keys(out.request), ["url", "method"]);
  assert.equal(out.request.url, `https://getgapquest.com/v1/quests?${FILTERED}`);
  assert.equal(out.extra.access_token, FILTERED);
  assert.equal(out.extra.note, "ok");
  // The original is left as it was.
  assert.equal(event.user.id, "install-id");
});

test("scrub keeps ordinary text and handles empty input", () => {
  const crumb = { category: "navigation", message: "Is the map ready? yes" };
  assert.deepEqual(scrub(crumb), crumb);
  assert.equal(scrub(null), null);
});
