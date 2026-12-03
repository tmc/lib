// Package bisect implements the target side of golang.org/x/tools/cmd/bisect
// for deterministic change bisection.
//
// The core [Matcher], [New], [Hash], and marker helpers are vendored verbatim
// from Go 1.27's internal/bisect. This package adds [FromEnv], [FromFile], and
// [Gate] for zero-allocation disabled fast paths and no-restart control-file
// reloads, along with a companion stdlib-only Python implementation in
// py/bisect_matcher.py sharing the exact FNV-1a 64-bit hash and wire protocol.
//
// # Deterministic Predicates Only
//
// Run cmd/bisect with -count=1 and only on deterministic boolean predicates
// such as exact greedy token identity, numerical parity, synchronization
// checks, or deterministic spill thresholds:
//
//	gpu-lock -- go tool -C nvidia/x/cmd bisect -count=1 -maxset=2 NN_BISECT=PATTERN ./probe.sh
//
// Note three rules when driving cmd/bisect:
//
//   - Placeholder casing: cmd/bisect substitutes literal uppercase PATTERN
//     (and RANDOM). Lowercase "pattern" is passed through unexpanded.
//   - Trial count: -count defaults to 2, which does not smooth noise; any
//     disagreement between trials immediately aborts with "target fails
//     inconsistently". Pass -count=1 for deterministic probes.
//   - Noisy timing: never use cmd/bisect for noisy 1–3% or additive GPU timing
//     regressions. cmd/bisect has no inconclusive exit status and treats
//     jitter as a failure or phantom multi-site interaction. Use paired ABBA
//     timing or leave-one-out ablation for timing regressions.
//
// # Long-Lived Servers and CUDA-Graph-Safe Keys
//
// Inference servers take minutes to load weights and capture CUDA graphs, so
// probes must not restart the server on every trial. Use [FromFile] (or a
// per-request pattern) so a fast client probe writes PATTERN to a control
// file, executes one deterministic check, emits matched [bisect-match 0x...]
// lines to stderr, and exits 0 (pass) or 1 (fail).
//
// Hash sites strictly on ("nn.layer", layer, op, variant) — never include a
// visit count, decode step, tensor-parallel rank, or pointer address. Omitting
// visit counts keeps gate choices stable across warmup and CUDA graph replay;
// omitting rank guarantees identical kernel selection across all TP ranks with
// zero collective divergence. Hold gpu-lock once across the entire cmd/bisect
// session rather than per trial.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package bisect
