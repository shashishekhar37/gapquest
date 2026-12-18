/**
 * Crash reports with Sentry: the options, and the scrubbing that keeps personal data
 * out of them. Plain TypeScript (no Sentry import) so `npm test` can check it.
 * monitoring.ts passes these to Sentry.init.
 *
 * Sent: the error, its stack trace, the screen path, device model and OS, app version.
 * Never sent: the person's position (request query strings), email addresses, auth
 * tokens, cookies, request bodies, screenshots, the install id or the account.
 */

export type SentryEnv = {
  dsn?: string;
  environment?: string;
  release?: string;
  dev?: boolean;
};

/** A low share of sessions is traced for speed; every crash is still reported. */
export const TRACES_SAMPLE_RATE = 0.05;
export const FILTERED = "[Filtered]";

const EMAIL = /[\w.+-]+@[\w-]+(\.[\w-]+)+/g;
// "?lat=40.1&lon=-74.2" -> "?[Filtered]"
const QUERY = /\?[^\s"'?]*=[^\s"']*/g;
// Values under these keys are dropped whole.
const SECRET_KEYS = ["authorization", "cookie", "token", "password", "secret", "query", "email"];

function cleanText(text: string): string {
  return text.replace(QUERY, `?${FILTERED}`).replace(EMAIL, FILTERED);
}

function clean(value: unknown): unknown {
  if (typeof value === "string") return cleanText(value);
  if (Array.isArray(value)) return value.map(clean);
  if (value && typeof value === "object") {
    const out: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(value)) {
      out[k] = SECRET_KEYS.some((s) => k.toLowerCase().includes(s)) ? FILTERED : clean(v);
    }
    return out;
  }
  return value;
}

/** Remove personal data from an event, transaction or breadcrumb before it is sent. */
export function scrub<T>(event: T): T {
  if (!event || typeof event !== "object") return event;
  const e = { ...(event as Record<string, unknown>) };
  delete e.user;
  if (e.request && typeof e.request === "object") {
    const { url, method } = e.request as Record<string, unknown>;
    e.request = { url, method };
  }
  return clean(e) as T;
}

/** Options for Sentry.init, or null when no DSN is set (Sentry stays off). */
export function sentryOptions(env: SentryEnv) {
  const dsn = env.dsn?.trim();
  if (!dsn) return null;
  return {
    dsn,
    environment: env.environment || (env.dev ? "development" : "production"),
    release: env.release || undefined,
    tracesSampleRate: TRACES_SAMPLE_RATE,
    sendDefaultPii: false,
    attachScreenshot: false,
    attachViewHierarchy: false,
    reportAccessibilityIdentifier: false,
    beforeSend: scrub,
    beforeSendTransaction: scrub,
    beforeBreadcrumb: scrub,
  };
}
