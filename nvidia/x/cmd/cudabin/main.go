package main

import (
	"fmt"
	"io"
	"os"

	"github.com/tmc/lib/nvidia/x/cmd/cudabin/internal/admitcmd"
	"github.com/tmc/lib/nvidia/x/cmd/cudabin/internal/bulkloadcmd"
	"github.com/tmc/lib/nvidia/x/cmd/cudabin/internal/compilecheckcmd"
	"github.com/tmc/lib/nvidia/x/cmd/cudabin/internal/cubincheckcmd"
	"github.com/tmc/lib/nvidia/x/cmd/cudabin/internal/devicetablecmd"
	"github.com/tmc/lib/nvidia/x/cmd/cudabin/internal/devlayoutcmd"
	"github.com/tmc/lib/nvidia/x/cmd/cudabin/internal/equivcmd"
	"github.com/tmc/lib/nvidia/x/cmd/cudabin/internal/hubcheckcmd"
	"github.com/tmc/lib/nvidia/x/cmd/cudabin/internal/inspectcmd"
	"github.com/tmc/lib/nvidia/x/cmd/cudabin/internal/kernelsrccmd"
	"github.com/tmc/lib/nvidia/x/cmd/cudabin/internal/lineinfocmd"
	"github.com/tmc/lib/nvidia/x/cmd/cudabin/internal/lockcmd"
	"github.com/tmc/lib/nvidia/x/cmd/cudabin/internal/mutatecmd"
	"github.com/tmc/lib/nvidia/x/cmd/cudabin/internal/precompilecmd"
	"github.com/tmc/lib/nvidia/x/cmd/cudabin/internal/receiptcmd"
	"github.com/tmc/lib/nvidia/x/cmd/cudabin/internal/sassequivcmd"
	"github.com/tmc/lib/nvidia/x/cmd/cudabin/internal/shapesweepcmd"
	"github.com/tmc/lib/nvidia/x/cmd/cudabin/internal/stagetextcmd"
	"github.com/tmc/lib/nvidia/x/cmd/cudabin/internal/verifycmd"
)

const usage = `Usage: cudabin <command> [flags] [args...]

Commands:
  admit         Check CUDA kernel launch admission budgets
  bulkload      Measure cudabulkload storage-to-device backends
  cubincheck    Inspect ELF/cubin sections and architecture metadata
  compilecheck  Compile CUDA kernels and report register/spill/smem budgets
  devicetable   Probe or measure GPU device capability records
  devlayout     Generate Go layout headers from .devlayout specs
  equiv         Prove two elementwise PTX kernels equivalent with z3
  hubcheck      Verify and inspect Hugging Face kernel hub variants
  inspect       Inspect PTX, SASS, and cubin artifacts
  kernelsrc     Extract and pin reproducible kernel source units
  lineinfo      Attribute compiled PTX and SASS instructions to source lines
  lock          Acquire and hold the host GPU lock around a command
  mutate        Run bounded mutation sweeps over Go/CUDA packages
  precompile    Precompile CUDA sources into embedded fatbins
  receipt       Check a candidate cubin against a baseline and emit a receipt
  sassequiv     Check semantic equivalence of two SASS listings
  shapesweep    Sweep a kernel's launch shape against a reference output
  stagetext     Derive per-stage kernel text byte upper bounds from line info
  verify        Re-check a kernelreceipt/v0 receipt against local cubins
  help          Show this help text
`

var subcommands = map[string]func([]string) int{
	"admit":        admitcmd.Run,
	"bulkload":     bulkloadcmd.Run,
	"compilecheck": compilecheckcmd.Run,
	"cubincheck":   cubincheckcmd.Run,
	"devicetable":  devicetablecmd.Run,
	"devlayout":    devlayoutcmd.Run,
	"equiv":        equivcmd.Run,
	"hubcheck":     hubcheckcmd.Run,
	"inspect":      inspectcmd.Run,
	"kernelsrc":    kernelsrccmd.Run,
	"lineinfo":     lineinfocmd.Run,
	"lock":         lockcmd.Run,
	"mutate":       mutatecmd.Run,
	"precompile":   precompilecmd.Run,
	"receipt":      receiptcmd.Run,
	"sassequiv":    sassequivcmd.Run,
	"shapesweep":   shapesweepcmd.Run,
	"stagetext":    stagetextcmd.Run,
	"verify":       verifycmd.Run,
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
			fmt.Fprintf(stderr, "cudabin: unknown command %q\n", args[1])
			return 2
		}
		fmt.Fprint(stdout, usage)
		return 0
	}
	fn, ok := subcommands[args[0]]
	if !ok {
		fmt.Fprintf(stderr, "cudabin: unknown command %q\n%s", args[0], usage)
		return 2
	}
	return fn(args[1:])
}
