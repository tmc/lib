//go:build prefixmutant_reuse && !prefixmutant_counter && !tpu

package main

import (
	"fmt"
	"os"
)

// A prefixmutant_reuse build plants the reuse mutant; see
// serve_prefix_mutant.go.
var (
	servePrefixReuseMutant   = true
	servePrefixCounterMutant bool
)

func init() {
	fmt.Fprintln(os.Stderr, "llama-infer: built with -tags prefixmutant_reuse: the prefix cache reuses keys and values of the wrong prompt; outputs are wrong by design")
}
