// Egraph-facts writes the egraph model facts record for a Hugging Face
// config.json, as resolved by modelir, to standard output.
//
// Usage:
//
//	egraph-facts config.json > facts.json
//	egcompile -facts facts.json
//
// It refuses a config whose layers need facts modelir does not resolve;
// see [github.com/tmc/lib/examples/internal/egraphfacts].
package main

import (
	"fmt"
	"io"
	"os"

	"github.com/tmc/lib/examples/internal/egraphfacts"
	modelfacts "github.com/tmc/lib/nvidia/x/ir/graph"
)

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

func run(args []string, stdout, stderr io.Writer) int {
	if len(args) != 1 {
		fmt.Fprintln(stderr, "usage: egraph-facts config.json")
		return 2
	}
	data, err := os.ReadFile(args[0])
	if err != nil {
		fmt.Fprintf(stderr, "egraph-facts: %v\n", err)
		return 1
	}
	m, err := egraphfacts.FromConfig(data)
	if err != nil {
		fmt.Fprintf(stderr, "egraph-facts: %s: %v\n", args[0], err)
		return 1
	}
	if err := modelfacts.Encode(stdout, m); err != nil {
		fmt.Fprintf(stderr, "egraph-facts: %v\n", err)
		return 1
	}
	return 0
}
