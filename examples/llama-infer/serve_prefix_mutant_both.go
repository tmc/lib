//go:build prefixmutant_reuse && prefixmutant_counter

package main

// A build plants one prefix-cache mutant at a time, so that a gate that
// catches it is known to have caught that one.
var _ = prefixMutantTagsAreExclusive
