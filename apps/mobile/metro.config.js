// Sentry's Metro config: Expo's default config plus debug ids, so crash reports can
// be matched to source maps. It uploads nothing by itself (see docs/mlops.md).
const { getSentryExpoConfig } = require("@sentry/react-native/metro");

module.exports = getSentryExpoConfig(__dirname);
