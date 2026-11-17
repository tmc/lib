package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"sort"
	"strings"
	"text/tabwriter"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

const iketDiffUsage = "usage: cudaprof iket-diff [-a-name NAME] [-b-name NAME] [-otlp FILE] [-top N] [-json] a.jsonl b.jsonl"

// runIKETDiffCommand implements "cudaprof iket-diff": it aligns two IKET
// span JSONL traces with [cudaotlp.DiffIKETSpans], prints the largest
// layer, kernel and stage regressions and speedups, and optionally writes
// the differential trace as span JSONL.
func runIKETDiffCommand(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("iket-diff", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	aName := fs.String("a-name", "a", "name of arm A (`NAME`)")
	bName := fs.String("b-name", "b", "name of arm B (`NAME`)")
	otlpPath := fs.String("otlp", "", "write the differential trace as span JSONL to `FILE`")
	top := fs.Int("top", 10, "print the `N` largest regressions and speedups")
	jsonOut := fs.Bool("json", false, "print the comparison of every node as JSON")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			_, err = fmt.Fprintln(stdout, iketDiffUsage)
			return err
		}
		return fmt.Errorf("iket-diff: %w", err)
	}
	if fs.NArg() != 2 {
		return errors.New(iketDiffUsage)
	}
	if *top < 0 {
		return fmt.Errorf("iket-diff: negative -top %d", *top)
	}
	if strings.Contains(*otlpPath, "://") {
		return errors.New("iket-diff: -otlp must be a local file path")
	}
	a, err := cudaprof.ReadSpansFile(fs.Arg(0), 0)
	if err != nil {
		return fmt.Errorf("iket-diff: read %s: %w", fs.Arg(0), err)
	}
	b, err := cudaprof.ReadSpansFile(fs.Arg(1), 0)
	if err != nil {
		return fmt.Errorf("iket-diff: read %s: %w", fs.Arg(1), err)
	}
	spans, sum, err := cudaprof.DiffIKETSpans(*aName, a, *bName, b)
	if err != nil {
		return fmt.Errorf("iket-diff: %w", err)
	}
	if *otlpPath != "" {
		if err := writeIKETDiffOTLP(*otlpPath, spans); err != nil {
			return fmt.Errorf("iket-diff: %w", err)
		}
	}
	if *jsonOut {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(sum)
	}
	return writeIKETDiffText(stdout, sum, *top)
}

func writeIKETDiffOTLP(path string, spans []cudaprof.Span) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	if err := cudaprof.WriteSpansJSONL(f, spans); err != nil {
		f.Close()
		return fmt.Errorf("write %s: %w", path, err)
	}
	return f.Close()
}

// writeIKETDiffText prints the root comparison, the inter-step gap the
// root excludes, the node counts, and for
// each of the layer, kernel, stage and sub-stage levels the top largest
// regressions (positive delta) and speedups (negative delta).
func writeIKETDiffText(w io.Writer, sum *cudaprof.IKETDiffSummary, top int) error {
	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', 0)
	root := sum.Nodes[0]
	fmt.Fprintf(tw, "iket-diff %s vs %s\ttrace %s\n", sum.ArmA, sum.ArmB, sum.TraceID)
	fmt.Fprintf(tw, "total\t%s %s\t%s %s\tdelta %s\t%s\n", sum.ArmA, fmtNs(root.ADurNs), sum.ArmB, fmtNs(root.BDurNs), fmtSignedNs(root.DeltaNs), fmtSpeedup(root))
	if root.AGapNs != 0 || root.BGapNs != 0 {
		fmt.Fprintf(tw, "inter-step gap\t%s %s\t%s %s\t(excluded from total)\n", sum.ArmA, fmtNs(root.AGapNs), sum.ArmB, fmtNs(root.BGapNs))
	}
	fmt.Fprintf(tw, "nodes\tmatched %d\t%s only %d\t%s only %d\n", sum.Matched, sum.ArmA, sum.AOnly, sum.ArmB, sum.BOnly)
	for _, level := range []string{"layer", "kernel", "stage", "sub_stage"} {
		var regress, speed []cudaprof.IKETDiffNode
		for _, n := range sum.Nodes {
			switch {
			case n.Level != level:
			case n.DeltaNs > 0:
				regress = append(regress, n)
			case n.DeltaNs < 0:
				speed = append(speed, n)
			}
		}
		sort.SliceStable(regress, func(i, j int) bool { return regress[i].DeltaNs > regress[j].DeltaNs })
		sort.SliceStable(speed, func(i, j int) bool { return speed[i].DeltaNs < speed[j].DeltaNs })
		for _, group := range []struct {
			title string
			nodes []cudaprof.IKETDiffNode
		}{{"regressions", regress}, {"speedups", speed}} {
			if len(group.nodes) == 0 || top == 0 {
				continue
			}
			fmt.Fprintf(tw, "\n%s %s (%d)\n", level, group.title, len(group.nodes))
			fmt.Fprintf(tw, "  delta\t%s\t%s\tspeedup\tstatus\tpath\n", sum.ArmA, sum.ArmB)
			for _, n := range group.nodes[:min(top, len(group.nodes))] {
				fmt.Fprintf(tw, "  %s\t%s\t%s\t%s\t%s\t%s\n", fmtSignedNs(n.DeltaNs), fmtNs(n.ADurNs), fmtNs(n.BDurNs), fmtSpeedup(n), n.Status, n.Path)
			}
		}
	}
	return tw.Flush()
}

func fmtNs(ns int64) string {
	switch {
	case ns >= 1e6 || ns <= -1e6:
		return fmt.Sprintf("%.3fms", float64(ns)/1e6)
	case ns >= 1e3 || ns <= -1e3:
		return fmt.Sprintf("%.3fus", float64(ns)/1e3)
	}
	return fmt.Sprintf("%dns", ns)
}

func fmtSignedNs(ns int64) string {
	if ns > 0 {
		return "+" + fmtNs(ns)
	}
	return fmtNs(ns)
}

func fmtSpeedup(n cudaprof.IKETDiffNode) string {
	if n.SpeedupX == 0 {
		return "-"
	}
	return fmt.Sprintf("%.2fx", n.SpeedupX)
}
