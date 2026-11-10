// Package tracecheck checks the claims a report makes about a trace
// against the exported span file the report cites.
//
// A claims file is a JSON array of [Claim] values. Each selects spans by
// span_kind, by name, or both, and states what the report says about
// them: how many there are, which attributes every one carries, and that
// every one has timings. For example:
//
//	[
//	  {"name": "decode steps", "kind": "step", "count": 64, "keys": ["serve.decode_rows"], "timed": true},
//	  {"name": "matmul stages", "kind": "iket_stage", "keys": ["iket.matmul.p50_ns"]}
//	]
//
// A claim about attributes or timings fails when it selects no spans, so
// a claim cannot hold vacuously. Kinds and keys must be registered in
// [github.com/tmc/lib/nvidia/x/spanschema], so a misspelled key is an
// error rather than a claim that cannot fail.
package tracecheck
