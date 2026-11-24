package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
)

const whatifUsage = "usage: cudaprof whatif [-window NAME [-name-windows a,b] [-window-file FILE]] [-rank-pattern RE] [-align clock|collective] [-remove-cause CAUSE] [-cause-rank RANK] [-remove-launch-gaps DURATION] [-speedup RE=PCT]... [-zero-skew] [-json] <capture.pprof | rank0.pprof rank1.pprof...>"

type speedupFlagList []advise.KernelSpeedup

func (l *speedupFlagList) String() string {
	parts := make([]string, len(*l))
	for i, ks := range *l {
		parts[i] = fmt.Sprintf("%s=%g", ks.Pattern, ks.Percent)
	}
	return strings.Join(parts, ",")
}

func (l *speedupFlagList) Set(v string) error {
	idx := strings.LastIndex(v, "=")
	if idx <= 0 || idx == len(v)-1 {
		return fmt.Errorf("invalid -speedup %q (want REGEX=PCT, e.g. fa4_attention=30)", v)
	}
	pat := v[:idx]
	pctStr := strings.TrimSuffix(strings.TrimSpace(v[idx+1:]), "%")
	pct, err := strconv.ParseFloat(pctStr, 64)
	if err != nil || math.IsNaN(pct) || math.IsInf(pct, 0) || pct <= 0 || pct >= 100 {
		return fmt.Errorf("invalid -speedup percentage in %q (want 0 < pct < 100)", v)
	}
	if _, err := regexp.Compile(pat); err != nil {
		return fmt.Errorf("invalid -speedup regexp %q: %w", pat, err)
	}
	*l = append(*l, advise.KernelSpeedup{Pattern: pat, Percent: pct})
	return nil
}

type whatifOptions struct {
	window      windowFlags
	rankPattern *regexp.Regexp
	align       advise.Alignment
	alignSet    bool
	scenario    advise.WhatIfScenario
	json        bool
	captures    []string
}

func parseWhatIfArgs(rawArgs []string) (whatifOptions, cudaprof.Limits, error) {
	args, limits, err := parseReadLimits(rawArgs)
	if err != nil {
		return whatifOptions{}, cudaprof.Limits{}, err
	}
	fs := flag.NewFlagSet("whatif", flag.ContinueOnError)
	fs.SetOutput(io.Discard)

	var (
		opts       whatifOptions
		rankPat    string
		alignStr   string
		launchGaps string
		speedups   speedupFlagList
	)
	opts.window.register(fs)
	fs.StringVar(&rankPat, "rank-pattern", "", "regexp naming each worker rank from its command line (first submatch or whole match)")
	fs.StringVar(&alignStr, "align", "", "cross-rank alignment: clock or collective (default clock for single multi-process capture, collective for multiple rank captures)")
	fs.StringVar(&opts.scenario.RemoveCause, "remove-cause", "", "remove host-attributed pre-collective cause: eager-launch, python-gc, ipc-wait, python-scheduler, os-sched-wait, sync-api, nvtx-range, unattributed, or all")
	fs.StringVar(&opts.scenario.CauseRank, "cause-rank", "", "scope -remove-cause to one rank name")
	fs.StringVar(&launchGaps, "remove-launch-gaps", "", "remove intra-stream host launch gaps strictly greater than this duration (e.g. 50us, 1ms)")
	fs.Var(&speedups, "speedup", "speed up device kernels matching REGEX by PCT percent (repeatable, e.g. fa4_attention=30)")
	fs.BoolVar(&opts.scenario.ZeroStragglerSkew, "zero-skew", false, "align all ranks to the fastest arrival at each collective barrier")
	fs.BoolVar(&opts.json, "json", false, "emit JSON report")

	if err := fs.Parse(args); err != nil {
		return whatifOptions{}, cudaprof.Limits{}, fmt.Errorf("%w\n%s", err, whatifUsage)
	}

	if alignStr != "" {
		switch advise.Alignment(alignStr) {
		case advise.AlignClock, advise.AlignCollective:
			opts.align = advise.Alignment(alignStr)
			opts.alignSet = true
		default:
			return whatifOptions{}, cudaprof.Limits{}, fmt.Errorf("whatif: unknown -align %q (want clock or collective)", alignStr)
		}
	}

	if rankPat != "" {
		re, err := regexp.Compile(rankPat)
		if err != nil {
			return whatifOptions{}, cudaprof.Limits{}, fmt.Errorf("whatif: -rank-pattern: %w", err)
		}
		opts.rankPattern = re
	}

	if launchGaps != "" {
		d, err := time.ParseDuration(launchGaps)
		if err != nil || d <= 0 {
			return whatifOptions{}, cudaprof.Limits{}, fmt.Errorf("whatif: invalid -remove-launch-gaps %q (want positive duration like 50us or 1ms)", launchGaps)
		}
		opts.scenario.RemoveLaunchGapsNanos = d.Nanoseconds()
	}

	opts.scenario.SpeedupKernels = speedups

	if _, err := opts.window.request(true); err != nil {
		return whatifOptions{}, cudaprof.Limits{}, fmt.Errorf("whatif: %w", err)
	}

	opts.captures = fs.Args()
	if len(opts.captures) == 0 {
		return whatifOptions{}, cudaprof.Limits{}, fmt.Errorf("whatif: need a multi-process capture or two or more rank captures\n%s", whatifUsage)
	}
	if len(opts.captures) > 1 && opts.rankPattern != nil {
		return whatifOptions{}, cudaprof.Limits{}, errors.New("whatif: -rank-pattern applies to a single multi-process capture, not separate rank files")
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

func runWhatIfCommand(rawArgs []string, stdout, stderr io.Writer) error {
	opts, limits, err := parseWhatIfArgs(rawArgs)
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
			return fmt.Errorf("whatif: read capture: %w", err)
		}
		ranks, err = processRanks(cap, opts.rankPattern, stderr)
		if err != nil {
			return fmt.Errorf("whatif: %w", err)
		}
		if opts.window.spec != "" {
			keep, err := processWindow(cap, opts.window, stderr)
			if err != nil {
				return fmt.Errorf("whatif: %w", err)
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
				return fmt.Errorf("whatif: read capture %s: %w", rawPath, err)
			}
			var keep func(start, end uint64) bool
			if opts.window.spec != "" {
				keep, err = processWindow(cap, opts.window, stderr)
				if err != nil {
					return fmt.Errorf("whatif: %s: %w", rawPath, err)
				}
			}
			name := strings.TrimSuffix(filepath.Base(rawPath), filepath.Ext(rawPath))
			ranks = append(ranks, advise.Rank{Name: name, Capture: cap, Keep: keep})
		}
	}

	rep, err := advise.SimulateWhatIf(ranks, opts.align, opts.scenario)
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
