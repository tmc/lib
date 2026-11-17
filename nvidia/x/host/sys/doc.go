// Package sys provides read-only file mapping, CLI flag hygiene checks, keyed
// text redaction, run identifiers, and deterministic virtual and test clocks.
//
// It groups zero-copy read-only file views ([Map]), flag validation
// ([CheckArgs], [ParseGoTest]), keyed hostname/token redaction ([Redactor],
// [NewRedactor]), run ID formatting ([ID]), step-driven virtual clocks
// ([VirtualClock], [NewVirtualClock]), and synthetic monotonic clocks
// ([TestClock]).
package sys
