package main

import (
	"errors"
	"flag"
	"fmt"
	"io"

	cudasass "github.com/tmc/lib/nvidia/x/isa/sass"
)

const sassEquivUsage = "usage: cudaprof sass-equiv [-json] [-kernel NAME] [-arch ARCH] [-witness] [-scramble] [-scramble-seed N] <before.sass|before.cubin> [<after.sass|after.cubin>]"

type sassEquivJSON struct {
	Function     string                 `json:"function"`
	Arch         cudasass.Arch          `json:"arch"`
	Verdict      string                 `json:"verdict"`
	Reason       string                 `json:"reason,omitempty"`
	BeforePC     uint64                 `json:"before_pc,omitempty"`
	AfterPC      uint64                 `json:"after_pc,omitempty"`
	Assumes      []string               `json:"assumes,omitempty"`
	ScrambleSeed *int64                 `json:"scramble_seed,omitempty"`
	Witness      []cudasass.WitnessPair `json:"witness,omitempty"`
}

func runSASSEquivCommand(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("sass-equiv", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	sf := registerSASSFlags(fs)
	witness := fs.Bool("witness", false, "emit bisimulation witness pairs")
	scramble := fs.Bool("scramble", false, "scramble a single input and verify equivalence")
	scrambleSeed := fs.Int64("scramble-seed", 0, "PRNG seed for -scramble")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			_, err = fmt.Fprintln(stdout, sassEquivUsage)
			return err
		}
		return fmt.Errorf("cudaprof: sass-equiv: %w", err)
	}

	var seedUsed *int64
	var beforeFn, afterFn *cudasass.Function
	var arch cudasass.Arch

	switch fs.NArg() {
	case 1:
		if !*scramble {
			return errors.New(sassEquivUsage)
		}
		dis, err := loadSASSDisassembly(fs.Arg(0))
		if err != nil {
			return fmt.Errorf("cudaprof: sass-equiv: %w", err)
		}
		beforeFn, err = selectSASSFunction(dis, sf.kernel)
		if err != nil {
			return fmt.Errorf("cudaprof: sass-equiv: %w", err)
		}
		arch, err = resolveSASSArch(sf.arch, dis)
		if err != nil {
			return fmt.Errorf("cudaprof: sass-equiv: %w", err)
		}
		afterFn, err = cudasass.Scramble(beforeFn, *scrambleSeed)
		if err != nil {
			return fmt.Errorf("cudaprof: sass-equiv: scramble: %w", err)
		}
		seedVal := *scrambleSeed
		seedUsed = &seedVal
	case 2:
		if *scramble {
			return errors.New("cudaprof: sass-equiv: -scramble takes a single input file")
		}
		beforeDis, err := loadSASSDisassembly(fs.Arg(0))
		if err != nil {
			return fmt.Errorf("cudaprof: sass-equiv: before: %w", err)
		}
		afterDis, err := loadSASSDisassembly(fs.Arg(1))
		if err != nil {
			return fmt.Errorf("cudaprof: sass-equiv: after: %w", err)
		}
		beforeFn, err = selectSASSFunction(beforeDis, sf.kernel)
		if err != nil {
			return fmt.Errorf("cudaprof: sass-equiv: before: %w", err)
		}
		afterFn, err = selectSASSFunction(afterDis, sf.kernel)
		if err != nil {
			return fmt.Errorf("cudaprof: sass-equiv: after: %w", err)
		}
		arch, err = resolveSASSArch(sf.arch, beforeDis)
		if err != nil {
			return fmt.Errorf("cudaprof: sass-equiv: %w", err)
		}
	default:
		return errors.New(sassEquivUsage)
	}

	var res cudasass.Result
	var pairs []cudasass.WitnessPair
	if *witness || *scramble {
		res, pairs = cudasass.CompareWithWitness(beforeFn, afterFn)
	} else {
		res = cudasass.CompareEquiv(beforeFn, afterFn)
	}

	if sf.json {
		return writeSASSJSON(stdout, sassEquivJSON{
			Function:     res.Function,
			Arch:         arch,
			Verdict:      res.Verdict.String(),
			Reason:       res.Reason,
			BeforePC:     res.Before,
			AfterPC:      res.After,
			Assumes:      res.Assumes,
			ScrambleSeed: seedUsed,
			Witness:      pairs,
		})
	}

	if seedUsed != nil {
		if _, err := fmt.Fprintf(stdout, "ScrambleSeed: %d  Arch: %s\n", *seedUsed, arch); err != nil {
			return err
		}
	}
	if _, err := fmt.Fprintln(stdout, res.String()); err != nil {
		return err
	}
	if len(pairs) > 0 {
		if _, err := fmt.Fprintf(stdout, "Witness pairs: %d\n", len(pairs)); err != nil {
			return err
		}
		for _, p := range pairs {
			if _, err := fmt.Fprintln(stdout, "  "+p.String()); err != nil {
				return err
			}
		}
	}
	return nil
}
