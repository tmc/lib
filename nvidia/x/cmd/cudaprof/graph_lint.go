package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

const graphLintUsage = "usage: cudaprof graph-lint [-window NAME|START:END [-name-windows a,b] [-window-file FILE]] [-per-process] [-process PID | -rank NAME] [-rank-pattern RE] [-prefill-buckets CSV] [-decode-buckets CSV] [-max-buckets N] [-max-records=N] [-journal-bytes=N] [--capture-file-bytes=N] [--capture-total-bytes=N] [-json] capture.pprof"

// GraphLintCLIReport is the JSON/text output envelope of "cudaprof graph-lint".
type GraphLintCLIReport struct {
	Capture     string                    `json:"capture"`
	Window      string                    `json:"window,omitempty"`
	WindowNanos int64                     `json:"window_nanos,omitempty"`
	WindowCount int                       `json:"window_count,omitempty"`
	Ranks       []*advise.GraphLintReport `json:"ranks"`
}

func runGraphLintCommand(rawArgs []string, stdout io.Writer) error {
	args, limits, err := parseReadLimits(rawArgs)
	if err != nil {
		return fmt.Errorf("graph-lint: %w", err)
	}
	var (
		wf                 windowFlags
		sel                rankSelector
		perProcess         bool
		prefillBucketsSpec string
		decodeBucketsSpec  string
		maxBuckets         int
		jsonOut            bool
		maxRecords         int64
		journalBytes       int64
	)
	fs := flag.NewFlagSet("graph-lint", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	wf.register(fs)
	sel.register(fs)
	fs.BoolVar(&perProcess, "per-process", false, "report each process generation with device activity as its own rank")
	fs.StringVar(&prefillBucketsSpec, "prefill-buckets", "", "comma-separated prefill CUDA graph token bucket sizes (default: 58 breakable prefill buckets)")
	fs.StringVar(&decodeBucketsSpec, "decode-buckets", "", "comma-separated decode CUDA graph token bucket sizes (default: 8 decode buckets: 1,2,4,8,16,32,64,128)")
	fs.IntVar(&maxBuckets, "max-buckets", 0, "maximum number of buckets in each recommended tighter bucket schedule (0 for auto elbow)")
	fs.BoolVar(&jsonOut, "json", false, "write the report as JSON")
	fs.Int64Var(&maxRecords, "max-records", 0, fmt.Sprintf("maximum journal records to decode (default: the larger of %d and what the capture records)", controllerMaxJournalRecords))
	fs.Int64Var(&journalBytes, "journal-bytes", 0, fmt.Sprintf("maximum decompressed bytes per journal (default: the larger of %d and what the capture records)", cudaprof.MaxCaptureInputBytes))

	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			fmt.Fprintln(stdout, graphLintUsage)
			fs.SetOutput(stdout)
			fs.PrintDefaults()
			return nil
		}
		return fmt.Errorf("graph-lint: %w\n%s", err, graphLintUsage)
	}
	if fs.NArg() != 1 {
		return errors.New(graphLintUsage)
	}
	if maxBuckets < 0 {
		return fmt.Errorf("graph-lint: invalid -max-buckets %d", maxBuckets)
	}

	prefillBuckets, err := parseBucketCSV(prefillBucketsSpec)
	if err != nil {
		return fmt.Errorf("graph-lint: -prefill-buckets: %w", err)
	}
	decodeBuckets, err := parseBucketCSV(decodeBucketsSpec)
	if err != nil {
		return fmt.Errorf("graph-lint: -decode-buckets: %w", err)
	}

	set := map[string]bool{}
	fs.Visit(func(f *flag.Flag) { set[f.Name] = true })
	sel.noteSet(set, "")

	var rankPattern *regexp.Regexp
	if perProcess {
		if sel.processSet || sel.process != 0 || sel.rank != "" {
			return errors.New("graph-lint: -per-process cannot be combined with -process or -rank")
		}
		if sel.rankPattern != "" {
			re, err := regexp.Compile(sel.rankPattern)
			if err != nil {
				return fmt.Errorf("graph-lint: -rank-pattern: %w", err)
			}
			rankPattern = re
		}
	} else {
		if err := sel.validate(""); err != nil {
			return fmt.Errorf("graph-lint: %w", err)
		}
	}

	path, err := filepath.Abs(fs.Arg(0))
	if err != nil {
		return err
	}
	cap, err := readCapturePathLimits(path, limits)
	if err != nil {
		return fmt.Errorf("graph-lint: read capture: %w", err)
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
			return fmt.Errorf("graph-lint: %w", err)
		}
	}

	opts := advise.GraphLintOptions{
		Window:         windowLabel,
		Keep:           keep,
		PrefillBuckets: prefillBuckets,
		DecodeBuckets:  decodeBuckets,
		MaxBuckets:     maxBuckets,
		MaxRecords:     decMaxRecords,
		JournalBytes:   decJournalBytes,
	}

	ranks, err := analyzeGraphLintRanks(cap, perProcess, sel, rankPattern, opts)
	if err != nil {
		return fmt.Errorf("graph-lint: %w", err)
	}

	report := GraphLintCLIReport{
		Capture:     fs.Arg(0),
		Window:      windowLabel,
		WindowNanos: windowNanos,
		WindowCount: windowCount,
		Ranks:       ranks,
	}

	if jsonOut {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(report)
	}
	return writeGraphLintCLIReport(stdout, report)
}

func parseBucketCSV(spec string) ([]int, error) {
	spec = strings.TrimSpace(spec)
	if spec == "" {
		return nil, nil
	}
	parts := strings.Split(spec, ",")
	out := make([]int, 0, len(parts))
	for _, p := range parts {
		p = strings.TrimSpace(p)
		if p == "" {
			continue
		}
		v, err := strconv.Atoi(p)
		if err != nil || v <= 0 {
			return nil, fmt.Errorf("invalid positive integer bucket %q", p)
		}
		out = append(out, v)
	}
	if len(out) == 0 {
		return nil, errors.New("empty bucket list")
	}
	return out, nil
}

func analyzeGraphLintRanks(
	cap *cudaprof.Capture,
	perProcess bool,
	sel rankSelector,
	rankPattern *regexp.Regexp,
	opts advise.GraphLintOptions,
) ([]*advise.GraphLintReport, error) {
	if !perProcess && sel.active() {
		filtered, chosen, err := filterCaptureByRank(cap, sel)
		if err != nil {
			return nil, err
		}
		name := chosen.Label
		if name == "" || !isSetproctitleRankName(name) {
			if sel.rank != "" {
				name = sel.rank
			} else if isSetproctitleRankName(chosen.Command) {
				name = chosen.Command
			} else if chosen.Process != 0 {
				name = fallbackPIDName(chosen.Process, chosen.Generation)
			}
		}
		rep, err := advise.ExtractGraphLint(filtered, opts)
		if err != nil {
			return nil, decodeRemedy(filtered, err, opts.MaxRecords, opts.JournalBytes)
		}
		rep.Rank = name
		rep.Process = chosen.Process
		rep.Generation = chosen.Generation
		rep.Command = chosen.Command
		return []*advise.GraphLintReport{rep}, nil
	}

	procs, err := timeline.SplitProcesses(cap)
	if err != nil {
		if perProcess {
			return nil, err
		}
		rep, aerr := advise.ExtractGraphLint(cap, opts)
		if aerr != nil {
			return nil, decodeRemedy(cap, aerr, opts.MaxRecords, opts.JournalBytes)
		}
		return []*advise.GraphLintReport{rep}, nil
	}
	if len(procs) == 0 {
		return nil, errors.New("capture has no process generation with device activity")
	}
	commands := captureGenerationCommands(cap)
	names, err := nameProcessRanks(procs, commands, rankPattern)
	if err != nil {
		return nil, err
	}
	out := make([]*advise.GraphLintReport, 0, len(procs))
	for i, p := range procs {
		rep, err := advise.ExtractGraphLint(p.Capture, opts)
		if err != nil {
			return nil, decodeRemedy(p.Capture, err, opts.MaxRecords, opts.JournalBytes)
		}
		rep.Rank = names[i]
		rep.Process = p.Process
		rep.Generation = p.Generation
		rep.Devices = p.Devices
		rep.Command = commands[[2]uint64{p.Process, p.Generation}]
		out = append(out, rep)
	}
	return out, nil
}

func writeGraphLintCLIReport(w io.Writer, r GraphLintCLIReport) error {
	fmt.Fprintf(w, "capture %s\n", r.Capture)
	if r.Window != "" {
		fmt.Fprintf(w, "window %s: %d occurrence(s) covering %s (%d ns)\n", r.Window, r.WindowCount, formatNanosDuration(r.WindowNanos), r.WindowNanos)
	}
	for _, rk := range r.Ranks {
		fmt.Fprintln(w)
		if err := rk.WriteTable(w); err != nil {
			return err
		}
	}
	return nil
}
