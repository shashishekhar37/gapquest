import * as Sentry from "@sentry/react-native";

import { sentryOptions } from "./sentryConfig";

/** Crash reports go to Sentry only when EXPO_PUBLIC_SENTRY_DSN is set at build time.
 * The DSN is public (it only lets the app send reports), so it may live in the bundle. */
const options = sentryOptions({
  dsn: process.env.EXPO_PUBLIC_SENTRY_DSN,
  environment: process.env.EXPO_PUBLIC_SENTRY_ENVIRONMENT,
  release: process.env.EXPO_PUBLIC_SENTRY_RELEASE,
  dev: __DEV__,
});

if (options) Sentry.init(options);

export const sentryEnabled = options !== null;

/** Wraps the root layout so render crashes are reported; a no-op without a DSN. */
export function withSentry<P extends Record<string, unknown>>(
  Root: React.ComponentType<P>,
): React.ComponentType<P> {
  return sentryEnabled ? Sentry.wrap(Root) : Root;
}
