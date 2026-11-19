//go:build !prefixmutant_reuse && !prefixmutant_counter && !tpu

package main

// Planted prefix-cache mutants. Each is a known wrong behaviour that a
// serving gate must catch, kept in the serving code so the gate is tested
// against the code it guards. No flag, environment variable or setting
// reaches them, and no non-test code assigns them: tests set them, and a
// binary built with the build tag named below declares one true (see
// serve_prefix_mutant_*.go) and says so on stderr. TestPrefixMutantsGated
// checks this.
var (
	// servePrefixReuseMutant (tag prefixmutant_reuse) makes the in-place
	// slot match trust the slot's resident tokens without comparing them:
	// a request on a slot another prompt used reuses that prompt's keys
	// and values for as much of the prompt as the slot holds. It skips
	// that prefill, so it answers fast, and its outputs diverge. Slots are
	// still chosen by the honest match.
	servePrefixReuseMutant bool

	// servePrefixCounterMutant (tag prefixmutant_counter) makes the prefix
	// cache count every prompt token but the last as a hit in
	// prefix_cache_hits_tokens, while it reuses only what really matched:
	// the reported hit rate rises with no reuse behind it.
	servePrefixCounterMutant bool
)
