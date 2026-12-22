# HEAD

## Fixes

- Send `prompt_cache_key` as `session-id` for Codex cache affinity on HTTP
  Responses requests. WebSocket handshakes now forward `session-id` and
  accept the legacy `session_id` spelling as a fallback.

## Distribution

- Build container images from digest-pinned Go, Node.js, and Alpine base
  images, and pin release workflow actions, including transitive action
  dependencies, through a GitHub Actions lockfile.
