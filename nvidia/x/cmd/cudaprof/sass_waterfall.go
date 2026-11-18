package main

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"text/tabwriter"

	cudasass "github.com/tmc/lib/nvidia/x/isa/sass"
)

const sassWaterfallUsage = "usage: cudaprof sass-waterfall [-json] [-kernel NAME] [-arch ARCH] [-warp-slots N] <file.sass|file.cubin>"

func runSASSWaterfallCommand(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("sass-waterfall", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	sf := registerSASSFlags(fs)
	warpSlots := fs.Int("warp-slots", 1, "number of warp tracks to emit")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			_, err = fmt.Fprintln(stdout, sassWaterfallUsage)
			return err
		}
		return fmt.Errorf("cudaprof: sass-waterfall: %w", err)
	}
	if fs.NArg() != 1 {
		return errors.New(sassWaterfallUsage)
	}

	dis, err := loadSASSDisassembly(fs.Arg(0))
	if err != nil {
		return fmt.Errorf("cudaprof: sass-waterfall: %w", err)
	}
	fn, err := selectSASSFunction(dis, sf.kernel)
	if err != nil {
		return fmt.Errorf("cudaprof: sass-waterfall: %w", err)
	}
	arch, err := resolveSASSArch(sf.arch, dis)
	if err != nil {
		return fmt.Errorf("cudaprof: sass-waterfall: %w", err)
	}

	opts := cudasass.WaterfallOptions{
		Arch:      arch,
		WarpSlots: *warpSlots,
	}
	if sf.json {
		if err := fn.WriteWaterfallJSON(stdout, opts); err != nil {
			return fmt.Errorf("cudaprof: sass-waterfall: %w", err)
		}
		return nil
	}

	tr, err := fn.WaterfallTrace(opts)
	if err != nil {
		return fmt.Errorf("cudaprof: sass-waterfall: %w", err)
	}
	return writeWaterfallText(stdout, tr)
}

func writeWaterfallText(w io.Writer, tr *cudasass.WaterfallTrace) error {
	if _, err := fmt.Fprintf(w, "Function: %s  Arch: %s  Timing: %s  WarpSlots: %d\n",
		tr.Metadata.Function, tr.Metadata.Arch, tr.Metadata.TimingModel, tr.Metadata.WarpSlots); err != nil {
		return err
	}
	tw := tabwriter.NewWriter(w, 0, 4, 2, ' ', 0)
	fmt.Fprintln(tw, "INST\tSLOT\tTS\tDUR\tSTALL\tWAIT\tWB\tRB")
	var instCount, flowCount int
	for _, ev := range tr.TraceEvents {
		switch ev.Phase {
		case "X":
			instCount++
			wb := "-"
			if v, ok := ev.Args["write_barrier"]; ok {
				wb = fmt.Sprintf("b%v", v)
			}
			rb := "-"
			if v, ok := ev.Args["read_barrier"]; ok {
				rb = fmt.Sprintf("b%v", v)
			}
			fmt.Fprintf(tw, "%s\t%d\t%d\t%d\t%v\t%v\t%s\t%s\n",
				ev.Name, ev.TID, ev.TS, ev.Dur, ev.Args["stall"], ev.Args["wait_mask"], wb, rb)
		case "s":
			flowCount++
		}
	}
	if err := tw.Flush(); err != nil {
		return err
	}
	_, err := fmt.Fprintf(w, "Events: %d instructions, %d scoreboard flows\n", instCount, flowCount)
	return err
}
