package main

import (
	"errors"
	"flag"
	"fmt"
	"io"

	cudasass "github.com/tmc/lib/nvidia/x/isa/sass"
)

const sassBlameUsage = "usage: cudaprof sass-blame [-json] [-kernel NAME] [-arch ARCH] <file.sass|file.cubin>"

type sassBlameReport struct {
	Function string              `json:"function"`
	Arch     cudasass.Arch       `json:"arch"`
	Arcs     []cudasass.BlameArc `json:"arcs"`
}

func runSASSBlameCommand(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("sass-blame", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	sf := registerSASSFlags(fs)
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			_, err = fmt.Fprintln(stdout, sassBlameUsage)
			return err
		}
		return fmt.Errorf("cudaprof: sass-blame: %w", err)
	}
	if fs.NArg() != 1 {
		return errors.New(sassBlameUsage)
	}

	dis, err := loadSASSDisassembly(fs.Arg(0))
	if err != nil {
		return fmt.Errorf("cudaprof: sass-blame: %w", err)
	}
	fn, err := selectSASSFunction(dis, sf.kernel)
	if err != nil {
		return fmt.Errorf("cudaprof: sass-blame: %w", err)
	}
	arch, err := resolveSASSArch(sf.arch, dis)
	if err != nil {
		return fmt.Errorf("cudaprof: sass-blame: %w", err)
	}

	arcs, err := cudasass.ScoreboardBlame(fn, arch)
	if err != nil {
		return fmt.Errorf("cudaprof: sass-blame: %w", err)
	}
	if arcs == nil {
		arcs = []cudasass.BlameArc{}
	}

	if sf.json {
		return writeSASSJSON(stdout, sassBlameReport{
			Function: fn.Name,
			Arch:     arch,
			Arcs:     arcs,
		})
	}

	if _, err := fmt.Fprintf(stdout, "Function: %s  Arch: %s  Arcs: %d\n", fn.Name, arch, len(arcs)); err != nil {
		return err
	}
	if len(arcs) == 0 {
		_, err := fmt.Fprintln(stdout, "no scoreboard blame arcs")
		return err
	}
	for _, arc := range arcs {
		if _, err := fmt.Fprintln(stdout, arc.String()); err != nil {
			return err
		}
	}
	return nil
}
