// Package hotreload provides reusable building blocks for live CUDA kernel
// hot-reload loops: NVRTC compile input validation, a monotonic generation
// state machine with parity-gated promotion and rollback tracking, line-level
// diffing, and a self-contained Server-Sent Events (SSE) live view.
//
// # Compile Input Validation
//
// [ValidateSource] and [ValidateFlags] enforce a strict allowlist over CUDA C++
// sources and NVRTC compiler flags before invoking NVRTC. They reject absolute
// #include paths, parent-directory traversals (".."), angled or quoted includes
// outside an explicit allowlist, --options-file, arbitrary -I paths, and shell
// metacharacters. [SanitizeLog] strips control characters and caps compiler log
// output.
//
// # Generation State Machine
//
// [Session] tracks edit attempts under an immutable RunID with strictly
// monotonic, never-recycled GenerationIDs and a separate ServingGenerationID.
// Promotion to ServingGenerationID requires both a successful swap and a
// passing parity check; failures preserve the previous serving generation and
// record a [RollbackRecord]. [StageTimings] stores monotonic nanosecond
// durations as pointers so unexecuted stages are omitted from JSON rather than
// reported as zero. [NeedsRecapture] detects grid, block, shared-memory, or
// parameter-signature changes that require CUDA graph recapture instead of
// in-place kernel-node patching.
//
// # Live View
//
// [LiveView] is a read-only [net/http.Handler] serving a self-contained HTML
// instrument view with zero external CDN dependencies, JSON state snapshots at
// /api/state, SSE updates at /events, and optional read-only profile artifact
// slots at /artifacts/overview.html and /artifacts/compare.html. Every request
// is checked for an exact loopback Host header, absent Origin header,
// non-cross-site Sec-Fetch-Site, strict Content-Security-Policy and nosniff
// headers, and per-session bearer-token authentication (unless explicitly
// disabled for local interactive loopback use).
package hotreload
