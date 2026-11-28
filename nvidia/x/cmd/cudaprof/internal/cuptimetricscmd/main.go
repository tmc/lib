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
//	cuptimetrics -names a,b             require these exact metric names
//	cuptimetrics -sets                  list the curated sets instead
//
// The listing is an inventory for choosing metrics, not a set to collect: each
// scheduling group costs a replay pass, so asking for everything at once
// exceeds any sane pass budget.
package cuptimetricscmd

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"os"
	"strings"
	"text/tabwriter"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
)

func Run(args []string) int {
	fs := flag.NewFlagSet("cuptimetrics", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	device := fs.Int("device", 0, "CUDA device ordinal")
	additive := fs.Bool("additive", false, "list only metrics that sum across disjoint ranges")
	match := fs.String("match", "", "list metrics containing this literal substring")
	names := fs.String("names", "", "require comma-separated exact metric names (at most 128)")
	sets := fs.Bool("sets", false, "list the curated metric sets and exit")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	emptyFilter := false
	fs.Visit(func(f *flag.Flag) {
		if f.Name == "names" && f.Value.String() == "" {
			emptyFilter = true
		}
	})
	if emptyFilter {
		fmt.Fprintln(os.Stderr, "cuptimetrics: metric filter must not be empty")
		return 2
	}
	if fs.NArg() != 0 || (*match != "" && *names != "") || (*sets && (*match != "" || *names != "")) {
		fmt.Fprintln(os.Stderr, "cuptimetrics: expected at most one of -match, -names, or -sets, and no positional arguments")
		return 2
	}
	if *additive && *names != "" {
		fmt.Fprintln(os.Stderr, "cuptimetrics: -names and -additive are mutually exclusive")
		return 2
	}
	filter := cuptix.MetricFilter{Match: *match}
	if *names != "" {
		filter.Names = strings.Split(*names, ",")
	}
	if err := run(*device, *additive, *sets, filter); err != nil {
		fmt.Fprintf(os.Stderr, "cuptimetrics: %v\n", err)
		return 1
	}
	return 0
}

func run(device int, additive, sets bool, filter cuptix.MetricFilter) (err error) {
	w := tabwriter.NewWriter(os.Stdout, 0, 8, 2, ' ', 0)
	defer w.Flush()
	if sets {
		for _, name := range cuptix.Sets() {
			metrics, err := cuptix.Resolve(name)
			if err != nil {
				return err
			}
			fmt.Fprintf(w, "%s\t%s\n", name, strings.Join(metrics, " "))
		}
		return nil
	}
	dev, err := cuda.NewDevice(device)
	if err != nil {
		return err
	}
	defer func() {
		if cleanup := dev.Close(); cleanup != nil && err == nil {
			err = cleanup
		}
	}()
	ctx := context.Background()
	if len(filter.Names) != 0 {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, 30*time.Second)
		defer cancel()
	}
	all, total, err := cuptix.ReachableFiltered(ctx, dev, filter)
	if err != nil {
		return err
	}
	fmt.Fprintln(w, "NAME\tUNIT\tADDITIVE\tDESCRIPTION")
	shown := 0
	for _, m := range all {
		if additive && !m.Additive {
			continue
		}
		shown++
		fmt.Fprintf(w, "%s\t%s\t%t\t%s\n", m.Name, m.Unit, m.Additive, m.Description)
	}
	fmt.Fprintf(w, "\n# %d of %d metrics on device %d\n", shown, total, device)
	return nil
}
