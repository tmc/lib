//go:build servemutant_loaddep && !tpu

package main

import (
	"fmt"
	"os"
)

// A servemutant_loaddep build plants the loaddep mutant; see serve_mutant.go.
var serveMutant = "loaddep"

func init() {
	fmt.Fprintln(os.Stderr, "llama-infer: built with -tags servemutant_loaddep: a planted serving mutant; outputs are wrong by design")
}
