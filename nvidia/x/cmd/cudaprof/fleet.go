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

const fleetUsage = "usage: cudaprof fleet [-a a1.pprof,a2.pprof,...] [-b b1.pprof,b2.pprof,...] [-window NAME [-name-windows a,b] [-window-file FILE]] [-rank-pattern RE] [-align clock|collective] [-json] [replica.pprof...]"

type fleetPathList []string

func (l *fleetPathList) String() string { return strings.Join(*l, ",") }

func (l *fleetPathList) Set(v string) error {
	for _, part := range strings.Split(v, ",") {
		p := strings.TrimSpace(part)
		if p == "" {
			continue
		}
		*l = append(*l, p)
	}
	return nil
}

type fleetOptions struct {
	a           []string
	b           []string
	window      windowFlags
	rankPattern *regexp.Regexp
	align       advise.Alignment
	json        bool
}

func parseFleetArgs(rawArgs []string) (fleetOptions, cudaprof.Limits, error) {
	args, limits, err := parseReadLimits(rawArgs)
	if err != nil {
		return fleetOptions{}, cudaprof.Limits{}, err
	}
	fs := flag.NewFlagSet("fleet", flag.ContinueOnError)
	fs.SetOutput(io.Discard)

	var (
		listA   fleetPathList
		listB   fleetPathList
		rankPat string
		align   string
		opts    fleetOptions
	)
	fs.Var(&listA, "a", "comma-separated or repeatable capture paths for config A (or replica set)")
	fs.Var(&listB, "b", "comma-separated or repeatable capture paths for config B (enables A/B mode)")
	opts.window.register(fs)
	fs.StringVar(&rankPat, "rank-pattern", "", "regexp naming each worker rank from its command line (first submatch or whole match)")
	fs.StringVar(&align, "align", string(advise.AlignClock), "cross-rank alignment: clock or collective")
	fs.BoolVar(&opts.json, "json", false, "emit JSON report")

	if err := fs.Parse(args); err != nil {
		return fleetOptions{}, cudaprof.Limits{}, fmt.Errorf("%w\n%s", err, fleetUsage)
	}

	switch advise.Alignment(align) {
	case advise.AlignClock, advise.AlignCollective:
		opts.align = advise.Alignment(align)
	default:
		return fleetOptions{}, cudaprof.Limits{}, fmt.Errorf("fleet: unknown -align %q (want clock or collective)", align)
	}

	if rankPat != "" {
		re, err := regexp.Compile(rankPat)
		if err != nil {
			return fleetOptions{}, cudaprof.Limits{}, fmt.Errorf("fleet: -rank-pattern: %w", err)
		}
		opts.rankPattern = re
	}

	if _, err := opts.window.request(true); err != nil {
		return fleetOptions{}, cudaprof.Limits{}, fmt.Errorf("fleet: %w", err)
	}

	pos := fs.Args()
	if len(listB) > 0 && len(pos) > 0 {
		return fleetOptions{}, cudaprof.Limits{}, errors.New("fleet: positional capture files cannot be combined with -b; pass config A via -a")
	}
	opts.a = append(append([]string(nil), listA...), pos...)
	opts.b = append([]string(nil), listB...)

	if len(opts.a) == 0 {
		return fleetOptions{}, cudaprof.Limits{}, fmt.Errorf("fleet: need at least one capture\n%s", fleetUsage)
	}
	return opts, limits, nil
}

func runFleetCommand(rawArgs []string, stdout, stderr io.Writer) error {
	opts, limits, err := parseFleetArgs(rawArgs)
	if err != nil {
		return err
	}

	loadSamples := func(paths []string) ([]advise.FleetSample, error) {
		samples := make([]advise.FleetSample, 0, len(paths))
		for _, p := range paths {
			abs, err := filepath.Abs(p)
			if err != nil {
				return nil, err
			}
			cap, err := readCapturePathLimits(abs, limits)
			if err != nil {
				return nil, fmt.Errorf("fleet: read capture %s: %w", p, err)
			}
			ranks, err := processRanks(cap, opts.rankPattern, stderr)
			if err != nil {
				return nil, fmt.Errorf("fleet: %s: %w", p, err)
			}
			if opts.window.spec != "" {
				keep, err := processWindow(cap, opts.window, stderr)
				if err != nil {
					return nil, fmt.Errorf("fleet: %s: %w", p, err)
				}
				for i := range ranks {
					ranks[i].Keep = keep
				}
			}
			sample, err := advise.SummarizeFleetCapture(filepath.Base(p), ranks, opts.align)
			if err != nil {
				return nil, fmt.Errorf("fleet: %s: %w", p, err)
			}
			samples = append(samples, sample)
		}
		return samples, nil
	}

	samplesA, err := loadSamples(opts.a)
	if err != nil {
		return err
	}

	if len(opts.b) == 0 {
		rep := advise.AnalyzeReplicas(samplesA)
		if opts.json {
			enc := json.NewEncoder(stdout)
			enc.SetIndent("", "  ")
			return enc.Encode(rep)
		}
		_, err := io.WriteString(stdout, rep.Table())
		return err
	}

	samplesB, err := loadSamples(opts.b)
	if err != nil {
		return err
	}
	cmp := advise.CompareFleets(samplesA, samplesB)
	if opts.json {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(cmp)
	}
	_, err = io.WriteString(stdout, cmp.Table())
	return err
}
