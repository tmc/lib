// Cuptimetrics lists the CUPTI range-profiling metrics an attached GPU offers.
//
// It exists because a metric name that a chip does not offer fails at
// collection time, well after the run has been set up, and the vendor's
// published lists cover architectures rather than the device in front of you.
//
// Usage:
//
//	cuptimetrics                        list every reachable metric
//	cuptimetrics -device 1              list metrics for device 1
//	cuptimetrics -additive              list only metrics that sum across ranges
//	cuptimetrics -match sm__ctas        list metrics whose name contains a string
//	cuptimetrics -sets                  list the curated sets instead
//
// The listing is an inventory for choosing metrics, not a set to collect: each
// scheduling group costs a replay pass, so asking for everything at once
// exceeds any sane pass budget.
package cuptimetricscmd

import (
	"errors"
	"flag"
	"fmt"
	"os"
	"strings"
	"text/tabwriter"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
)

func newInt(v int) *int          { return &v }
func newBool(v bool) *bool       { return &v }
func newString(v string) *string { return &v }

var (
	device   = newInt(0)
	additive = newBool(false)
	match    = newString("")
	sets     = newBool(false)
)

func Run(args []string) int {
	fs := flag.NewFlagSet("cuptimetrics", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	fs.IntVar(device, "device", 0, "CUDA device ordinal")
	fs.BoolVar(additive, "additive", false, "list only metrics that sum across disjoint ranges")
	fs.StringVar(match, "match", "", "list only metrics whose name contains this substring")
	fs.BoolVar(sets, "sets", false, "list the curated metric sets and exit")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if err := run(); err != nil {
		fmt.Fprintf(os.Stderr, "cuptimetrics: %v\n", err)
		return 1
	}
	return 0
}

func run() (err error) {
	w := tabwriter.NewWriter(os.Stdout, 0, 8, 2, ' ', 0)
	defer w.Flush()
	if *sets {
		for _, name := range cuptix.Sets() {
			metrics, err := cuptix.Resolve(name)
			if err != nil {
				return err
			}
			fmt.Fprintf(w, "%s\t%s\n", name, strings.Join(metrics, " "))
		}
		return nil
	}
	dev, err := cuda.NewDevice(*device)
	if err != nil {
		return err
	}
	defer func() {
		if cleanup := dev.Close(); cleanup != nil && err == nil {
			err = cleanup
		}
	}()
	all, err := cuptix.Reachable(dev)
	if err != nil {
		return err
	}
	fmt.Fprintln(w, "NAME\tUNIT\tADDITIVE\tDESCRIPTION")
	shown := 0
	for _, m := range all {
		if *additive && !m.Additive {
			continue
		}
		if *match != "" && !strings.Contains(m.Name, *match) {
			continue
		}
		shown++
		fmt.Fprintf(w, "%s\t%s\t%t\t%s\n", m.Name, m.Unit, m.Additive, m.Description)
	}
	fmt.Fprintf(w, "\n# %d of %d metrics on device %d\n", shown, len(all), *device)
	return nil
}
