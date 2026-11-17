package main

import (
	"fmt"
	"io"
	"os"

	"github.com/tmc/lib/nvidia/x/cmd/eg/internal/egbundlecmd"
	"github.com/tmc/lib/nvidia/x/cmd/eg/internal/egcompilecmd"
	"github.com/tmc/lib/nvidia/x/cmd/eg/internal/egservecmd"
	"github.com/tmc/lib/nvidia/x/cmd/eg/internal/egtunecmd"
	"github.com/tmc/lib/nvidia/x/cmd/eg/internal/egvariantscmd"
)

const usage = `Usage: eg <command> [flags] [args...]

Commands:
  bundle    Pack or verify reproducible e-graph compilation bundles
  compile   Compile model or layer facts through e-graph extraction
  serve     Serve the interactive e-graph explorer and benchmark UI
  tune      Autotune e-graph schedules with verified PGO caching
  variants  Enumerate and compare extracted e-graph kernel variants
  help      Show this help text
`

var subcommands = map[string]func([]string) int{
	"bundle":   egbundlecmd.Run,
	"compile":  egcompilecmd.Run,
	"serve":    egservecmd.Run,
	"tune":     egtunecmd.Run,
	"variants": egvariantscmd.Run,
}

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

func run(args []string, stdout, stderr io.Writer) int {
	if len(args) == 0 {
		fmt.Fprint(stderr, usage)
		return 2
	}
	switch args[0] {
	case "help", "-h", "--help":
		if len(args) == 2 {
			if fn, ok := subcommands[args[1]]; ok {
				return fn([]string{"-h"})
			}
			fmt.Fprintf(stderr, "eg: unknown command %q\n", args[1])
			return 2
		}
		fmt.Fprint(stdout, usage)
		return 0
	}
	fn, ok := subcommands[args[0]]
	if !ok {
		fmt.Fprintf(stderr, "eg: unknown command %q\n%s", args[0], usage)
		return 2
	}
	return fn(args[1:])
}
