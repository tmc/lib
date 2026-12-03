// Package devloop implements a model-agnostic GPU kernel hot-reload dev-loop
// engine with layered security controls, compare-and-swap (CAS) generation
// management, redacted audit receipts, a live SSE event bus, append-only txtar
// session notebooks, and a canonical kernel slot registry.
//
// Security architecture (Layers 2–7):
//   - Layer 2 (transport ceilings): EffectiveTier = min(PodTier, Transport.Ceiling()),
//     plus Origin and Sec-Fetch-Site validation on mutations.
//   - Layer 3 (endpoint guard): HTTPGuard enforces exact Host allowlisting,
//     constant-time bearer token authentication (0600 TokenStore) or HttpOnly
//     SameSite=Strict HMAC session cookies on read-only UI paths, and strict
//     application/json Content-Type on mutations.
//   - Layer 4 (immutable capability tiers): observe < kernel < config < code,
//     fixed at startup via TierPolicy with no runtime elevation API.
//   - Layer 5 (input validation): kernel source #include allowlists and size
//     caps, rejection of caller-supplied compiler flags at kernel tier, env key
//     denylists, typed config schemas, pull URL allowlists, safe relative path
//     checks, #define-safe CUDA kernel signature locks, and log redaction.
//   - Layer 6–7 (audit & notebooks): monotonic generation IDs separated from
//     serving_generation_id, redacted JSONL receipts, and append-only txtar
//     session notebooks with pre-edit acts_on locking, query provenance, and
//     content-addressed profile references.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package devloop
