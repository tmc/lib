//go:build prefixmutant_counter && !prefixmutant_reuse && !tpu

package main

import (
	"fmt"
	"os"
)

// A prefixmutant_counter build plants the counter mutant; see
// serve_prefix_mutant.go.
var (
	servePrefixReuseMutant   bool
	servePrefixCounterMutant = true
)

func init() {
	fmt.Fprintln(os.Stderr, "llama-infer: built with -tags prefixmutant_counter: prefix_cache_hits_tokens over-reports hits by design")
}
