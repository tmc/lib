// Package shape compares kernel launches using explicitly observed application
// metadata and launch geometry. It preserves raw symbols, including templates,
// and never pairs launches by occurrence: an identity repeated within one
// annotated range matches as a multiset, with equal counts per raw symbol in
// both captures, and a count that differs is a shape difference. Missing
// evidence never matches. A comparison whose only unmatched kernels lack
// evidence, identically in both captures, is Unevaluable, not a difference.
//
// Compare requires token, operation, dtype, cache length, grid, and block.
// Phase is required by the marker schema. Optional layer, shared memory,
// lookahead, and materialization participate in matching when supplied;
// absence never matches an explicit value. An identity describes instrumentation
// claims, not an independent correctness check of the application. Annotated
// counts the kernels that carry the metadata; with none in either capture,
// Compare cannot apply to the workload at all.
//
// CompareComponents uses separate version 3 component contracts, explicit
// request mappings and observed root submissions. It compares repeated launch
// configurations as per-root multisets, including dynamic shared memory.
// Declared banks or construction scopes do not establish root execution.
//
// Duration distributions describe launches within captures. They are not
// independent-run confidence intervals. Completeness and stationarity gates
// belong to the caller and cannot be replaced by shape qualification.
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
package shape
