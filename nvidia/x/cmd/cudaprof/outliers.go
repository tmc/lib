package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"path/filepath"
	"regexp"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
)

const outliersUsage = "usage: cudaprof outliers [-top N] [-metrics-file FILE] [-window NAME [-name-windows a,b] [-window-file FILE]] [-rank-pattern RE] [-align clock|collective] [-auto-warmup] [-json] <capture.pprof | rank0.pprof rank1.pprof...>"

type outliersOptions struct {
	top         int
	metricsFile string
	window      windowFlags
	rankPattern *regexp.Regexp
	align       advise.Alignment
	alignSet    bool
	autoWarmup  bool
	json        bool
	captures    []string
}

func parseOutliersArgs(rawArgs []string) (outliersOptions, cudaprof.Limits, error) {
	args, limits, err := parseReadLimits(rawArgs)
	if err != nil {
		return outliersOptions{}, cudaprof.Limits{}, err
	}
	fs := flag.NewFlagSet("outliers", flag.ContinueOnError)
	fs.SetOutput(io.Discard)

	var (
		opts     outliersOptions
		rankPat  string
		alignStr string
	)
	fs.IntVar(&opts.top, "top", advise.DefaultOutlierTop, "maximum number of slowest outlier steps to report")
	fs.StringVar(&opts.metricsFile, "metrics-file", "", "path to timestamped KV telemetry JSONL file (auto-discovers embedded sglang-metrics.jsonl or kv-telemetry.jsonl when omitted)")
	opts.window.register(fs)
	fs.StringVar(&rankPat, "rank-pattern", "", "regexp naming each worker rank from its command line (first submatch or whole match)")
	fs.StringVar(&alignStr, "align", "", "cross-rank alignment: clock or collective (default clock for single multi-process capture, collective for multiple rank captures)")
	fs.BoolVar(&opts.autoWarmup, "auto-warmup", false, "detect and exclude per-rank warm-up steps automatically")
	fs.BoolVar(&opts.json, "json", false, "emit JSON report")

	if err := fs.Parse(args); err != nil {
		return outliersOptions{}, cudaprof.Limits{}, fmt.Errorf("%w\n%s", err, outliersUsage)
	}

	if opts.top <= 0 {
		return outliersOptions{}, cudaprof.Limits{}, fmt.Errorf("outliers: -top must be positive, got %d", opts.top)
	}

	if alignStr != "" {
		switch advise.Alignment(alignStr) {
		case advise.AlignClock, advise.AlignCollective:
			opts.align = advise.Alignment(alignStr)
			opts.alignSet = true
		default:
			return outliersOptions{}, cudaprof.Limits{}, fmt.Errorf("outliers: unknown -align %q (want clock or collective)", alignStr)
		}
	}

	if rankPat != "" {
		re, err := regexp.Compile(rankPat)
		if err != nil {
			return outliersOptions{}, cudaprof.Limits{}, fmt.Errorf("outliers: -rank-pattern: %w", err)
		}
		opts.rankPattern = re
	}

	if _, err := opts.window.request(true); err != nil {
		return outliersOptions{}, cudaprof.Limits{}, fmt.Errorf("outliers: %w", err)
	}

	opts.captures = fs.Args()
	if len(opts.captures) == 0 {
		return outliersOptions{}, cudaprof.Limits{}, fmt.Errorf("outliers: need a multi-process capture or two or more rank captures\n%s", outliersUsage)
	}
	if len(opts.captures) > 1 && opts.rankPattern != nil {
		return outliersOptions{}, cudaprof.Limits{}, errors.New("outliers: -rank-pattern applies to a single multi-process capture, not separate rank files")
	}
	if !opts.alignSet {
		if len(opts.captures) == 1 {
			opts.align = advise.AlignClock
		} else {
			opts.align = advise.AlignCollective
		}
	}
	return opts, limits, nil
}

func runOutliersCommand(rawArgs []string, stdout, stderr io.Writer) error {
	opts, limits, err := parseOutliersArgs(rawArgs)
	if err != nil {
		return err
	}

	var ranks []advise.Rank
	if len(opts.captures) == 1 {
		path, err := filepath.Abs(opts.captures[0])
		if err != nil {
			return err
		}
		cap, err := readCapturePathLimits(path, limits)
		if err != nil {
			return fmt.Errorf("outliers: read capture: %w", err)
		}
		ranks, err = processRanks(cap, opts.rankPattern, stderr)
		if err != nil {
			return fmt.Errorf("outliers: %w", err)
		}
		if opts.window.spec != "" {
			keep, err := processWindow(cap, opts.window, stderr)
			if err != nil {
				return fmt.Errorf("outliers: %w", err)
			}
			for i := range ranks {
				ranks[i].Keep = keep
			}
		}
	} else {
		ranks = make([]advise.Rank, 0, len(opts.captures))
		for _, rawPath := range opts.captures {
			path, err := filepath.Abs(rawPath)
			if err != nil {
				return err
			}
			cap, err := readCapturePathLimits(path, limits)
			if err != nil {
				return fmt.Errorf("outliers: read capture %s: %w", rawPath, err)
			}
			var keep func(start, end uint64) bool
			if opts.window.spec != "" {
				keep, err = processWindow(cap, opts.window, stderr)
				if err != nil {
					return fmt.Errorf("outliers: %s: %w", rawPath, err)
				}
			}
			name := strings.TrimSuffix(filepath.Base(rawPath), filepath.Ext(rawPath))
			ranks = append(ranks, advise.Rank{Name: name, Capture: cap, Keep: keep})
		}
	}

	var kvTel *advise.KVTelemetry
	if opts.metricsFile != "" {
		kvTel, err = advise.ParseKVTelemetryFile(opts.metricsFile)
		if err != nil {
			return fmt.Errorf("outliers: %w", err)
		}
	}

	rep, err := advise.AnalyzeOutliers(ranks, opts.align, advise.OutlierOptions{
		StepOptions: advise.StepOptions{
			AutoWarmup: opts.autoWarmup,
		},
		Top:         opts.top,
		KVTelemetry: kvTel,
	})
	if err != nil {
		return err
	}

	if opts.json {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(rep)
	}
	_, err = io.WriteString(stdout, rep.Table())
	return err
}
