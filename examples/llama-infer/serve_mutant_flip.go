//go:build servemutant_flip && !tpu

package main

import (
	"fmt"
	"os"
)

// A servemutant_flip build plants the flip mutant; see serve_mutant.go.
var serveMutant = "flip"

func init() {
	fmt.Fprintln(os.Stderr, "llama-infer: built with -tags servemutant_flip: a planted serving mutant; outputs are wrong by design")
}
