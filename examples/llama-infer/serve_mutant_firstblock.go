//go:build servemutant_firstblock && !tpu

package main

import (
	"fmt"
	"os"
)

// A servemutant_firstblock build plants the firstblock mutant; see serve_mutant.go.
var serveMutant = "firstblock"

func init() {
	fmt.Fprintln(os.Stderr, "llama-infer: built with -tags servemutant_firstblock: a planted serving mutant; outputs are wrong by design")
}
