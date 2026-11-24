package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"path/filepath"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
)

const fusePlanUsage = "usage: cudaprof fuse-plan [-window NAME|START:END [-name-windows a,b] [-window-file FILE]] [-process PID | -rank NAME] [-rank-pattern RE] [-top N] [-max-records=N] [-journal-bytes=N] [--capture-file-bytes=N] [--capture-total-bytes=N] [-json] capture.pprof"

// FusePlanCLIReport wraps advise.FusePlanReport with capture, window, and rank metadata.
type FusePlanCLIReport struct {
	Capture     string `json:"capture"`
	Window      string `json:"window,omitempty"`
	WindowNanos int64  `json:"window_nanos,omitempty"`
	WindowCount int    `json:"window_count,omitempty"`
	Rank        string `json:"rank,omitempty"`
	Process     uint64 `json:"process,omitempty"`
	*advise.FusePlanReport
}

func runFusePlanCommand(rawArgs []string, stdout io.Writer) error {
	args, limits, err := parseReadLimits(rawArgs)
	if err != nil {
		return fmt.Errorf("fuse-plan: %w", err)
	}
	var (
		wf           windowFlags
		sel          rankSelector
		top          int
		jsonOut      bool
		maxRecords   int64
		journalBytes int64
	)
	fs := flag.NewFlagSet("fuse-plan", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	wf.register(fs)
	sel.register(fs)
	fs.IntVar(&top, "top", 15, "maximum number of ranked fusion candidates to show (0 for all)")
	fs.BoolVar(&jsonOut, "json", false, "write the fusion plan as JSON")
	fs.Int64Var(&maxRecords, "max-records", 0, fmt.Sprintf("maximum journal records to decode (default: the larger of %d and what the capture records)", controllerMaxJournalRecords))
	fs.Int64Var(&journalBytes, "journal-bytes", 0, fmt.Sprintf("maximum decompressed bytes per journal (default: the larger of %d and what the capture records)", cudaprof.MaxCaptureInputBytes))

	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			fmt.Fprintln(stdout, fusePlanUsage)
			fs.SetOutput(stdout)
			fs.PrintDefaults()
			return nil
		}
		return fmt.Errorf("fuse-plan: %w\n%s", err, fusePlanUsage)
	}
	if fs.NArg() != 1 {
		return errors.New(fusePlanUsage)
	}
	if top < 0 {
		return fmt.Errorf("fuse-plan: invalid -top %d", top)
	}

	set := map[string]bool{}
	fs.Visit(func(f *flag.Flag) { set[f.Name] = true })
	sel.noteSet(set, "")
	if err := sel.validate(""); err != nil {
		return fmt.Errorf("fuse-plan: %w", err)
	}

	path, err := filepath.Abs(fs.Arg(0))
	if err != nil {
		return err
	}
	cap, err := readCapturePathLimits(path, limits)
	if err != nil {
		return fmt.Errorf("fuse-plan: read capture: %w", err)
	}

	var rankName string
	var procID uint64
	if sel.active() {
		filtered, chosen, err := filterCaptureByRank(cap, sel)
		if err != nil {
			return fmt.Errorf("fuse-plan: %w", err)
		}
		cap = filtered
		rankName = chosen.Label
		if rankName == "" && sel.rank != "" {
			rankName = sel.rank
		}
		procID = chosen.Process
	}

	decMaxRecords, decJournalBytes := decodeLimits(cap, maxRecords, journalBytes)

	var (
		keep        func(start, end int64) bool
		windowLabel string
		windowNanos int64
		windowCount int
	)
	if wf.spec != "" || wf.names != "" || wf.file != "" {
		keep, windowLabel, windowNanos, windowCount, err = resolveLaunchWindow(cap, wf, decMaxRecords, decJournalBytes)
		if err != nil {
			return fmt.Errorf("fuse-plan: %w", err)
		}
	}

	plan, err := advise.AnalyzeFusePlan(cap, advise.FusePlanOptions{
		Keep:         keep,
		Top:          top,
		MaxRecords:   decMaxRecords,
		JournalBytes: decJournalBytes,
	})
	if err != nil {
		return fmt.Errorf("fuse-plan: %w", decodeRemedy(cap, err, decMaxRecords, decJournalBytes))
	}

	out := FusePlanCLIReport{
		Capture:        fs.Arg(0),
		Window:         windowLabel,
		WindowNanos:    windowNanos,
		WindowCount:    windowCount,
		Rank:           rankName,
		Process:        procID,
		FusePlanReport: plan,
	}

	if jsonOut {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(out)
	}
	if out.Window != "" || out.Rank != "" {
		fmt.Fprintf(stdout, "Capture: %s", out.Capture)
		if out.Rank != "" {
			fmt.Fprintf(stdout, "  rank=%s", out.Rank)
		}
		if out.Window != "" {
			fmt.Fprintf(stdout, "  window=%s", out.Window)
		}
		fmt.Fprintln(stdout)
	}
	return plan.WriteTable(stdout)
}
