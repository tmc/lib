// Package sys provides read-only file mapping, CLI flag hygiene checks, keyed
// text redaction, run identifiers, and deterministic virtual and test clocks.
//
// It groups zero-copy read-only file views ([Map]), flag validation
// ([CheckArgs], [ParseGoTest]), keyed hostname/token redaction ([Redactor],
// [NewRedactor]), run ID formatting ([ID]), step-driven virtual clocks
// ([VirtualClock], [NewVirtualClock]), synthetic monotonic clocks
// ([TestClock]), and CUDA toolkit executable lookup ([LookCUDATool]).
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package sys
