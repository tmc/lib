//go:build servemutant_overflow && !tpu

package main

import (
	"fmt"
	"os"
)

// A servemutant_overflow build plants the overflow mutant; see serve_mutant.go.
var serveMutant = "overflow"

func init() {
	fmt.Fprintln(os.Stderr, "llama-infer: built with -tags servemutant_overflow: a planted serving mutant; outputs are wrong by design")
}
