package main

import (
	"errors"
	"flag"
	"fmt"
	"io"

	cudasass "github.com/tmc/lib/nvidia/x/isa/sass"
)

const sassDeterminismUsage = "usage: cudaprof sass-determinism [-json] [-kernel NAME] [-arch ARCH] <file.sass|file.cubin>"

type sassDeterminismJSON struct {
	Arch    cudasass.Arch                `json:"arch"`
	Reports []cudasass.DeterminismReport `json:"reports"`
}

func runSASSDeterminismCommand(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("sass-determinism", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	sf := registerSASSFlags(fs)
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			_, err = fmt.Fprintln(stdout, sassDeterminismUsage)
			return err
		}
		return fmt.Errorf("cudaprof: sass-determinism: %w", err)
	}
	if fs.NArg() != 1 {
		return errors.New(sassDeterminismUsage)
	}

	dis, err := loadSASSDisassembly(fs.Arg(0))
	if err != nil {
		return fmt.Errorf("cudaprof: sass-determinism: %w", err)
	}
	fns, err := selectSASSFunctions(dis, sf.kernel)
	if err != nil {
		return fmt.Errorf("cudaprof: sass-determinism: %w", err)
	}
	arch, err := resolveSASSArch(sf.arch, dis)
	if err != nil {
		return fmt.Errorf("cudaprof: sass-determinism: %w", err)
	}

	reports := make([]cudasass.DeterminismReport, 0, len(fns))
	for _, fn := range fns {
		rep := cudasass.AuditDeterminism(fn)
		if rep.Findings == nil {
			rep.Findings = []cudasass.DeterminismFinding{}
		}
		reports = append(reports, rep)
	}

	if sf.json {
		return writeSASSJSON(stdout, sassDeterminismJSON{
			Arch:    arch,
			Reports: reports,
		})
	}

	for _, rep := range reports {
		if _, err := fmt.Fprintf(stdout, "Function: %s  Arch: %s  Pass: %v  Findings: %d\n",
			rep.Function, arch, rep.Pass, len(rep.Findings)); err != nil {
			return err
		}
		if len(rep.Findings) == 0 {
			if _, err := fmt.Fprintln(stdout, "no determinism hazards found"); err != nil {
				return err
			}
			continue
		}
		for _, f := range rep.Findings {
			if _, err := fmt.Fprintln(stdout, f.String()); err != nil {
				return err
			}
		}
	}
	return nil
}
