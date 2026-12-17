package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"regexp"
	"strings"

	"github.com/tmc/lib/nvidia/internal/cudaevidence"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
)

const fleetUsage = "usage: cudaprof fleet [-a a1.pprof,a2.pprof,...] [-b b1.pprof,b2.pprof,...] [-hw-receipt FILE[,...]] [-window NAME [-name-windows a,b] [-window-file FILE]] [-rank-pattern RE] [-align clock|collective] [-allow-incomparable] [-diagnose-hardware] [-json] [-html FILE] [replica.pprof...]"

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
	evidence          *cudaevidence.Panels
	a                 []string
	b                 []string
	hwReceipts        []string
	window            windowFlags
	rankPattern       *regexp.Regexp
	align             advise.Alignment
	allowIncomparable bool
	diagnoseHardware  bool
	json              bool
	htmlPath          string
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
		listHW  fleetPathList
		rankPat string
		align   string
		opts    fleetOptions
	)
	fs.Var(&listA, "a", "comma-separated or repeatable capture paths for config A (or replica set)")
	fs.Var(&listB, "b", "comma-separated or repeatable capture paths for config B (enables A/B mode)")
	fs.Var(&listHW, "hw-receipt", "comma-separated or repeatable gpustraggler -json receipt path(s)")
	opts.window.register(fs)
	fs.StringVar(&rankPat, "rank-pattern", "", "regexp naming each worker rank from its command line (first submatch or whole match)")
	fs.StringVar(&align, "align", string(advise.AlignClock), "cross-rank alignment: clock or collective")
	fs.BoolVar(&opts.allowIncomparable, "allow-incomparable", false, "exit 0 even when captures fail comparability checks")
	fs.BoolVar(&opts.diagnoseHardware, "diagnose-hardware", false, "diagnose per-tray and per-rank hardware vs workload slowdowns")
	fs.BoolVar(&opts.json, "json", false, "emit JSON report")
	fs.StringVar(&opts.htmlPath, "html", "", "write standalone fleet dashboard HTML")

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
	opts.hwReceipts = append([]string(nil), listHW...)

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

	if opts.htmlPath != "" {
		opts.evidence = new(cudaevidence.Panels)
	}
	loadSamples := func(paths []string) ([]advise.FleetSample, error) {
		samples := make([]advise.FleetSample, 0, len(paths))
		for _, p := range paths {
			sample, err := loadFleetSample(p, opts, limits, stderr)
			if err != nil {
				return nil, err
			}
			samples = append(samples, sample)
		}
		return samples, nil
	}

	samplesA, err := loadSamples(opts.a)
	if err != nil {
		return err
	}

	if opts.diagnoseHardware {
		allSamples := samplesA
		if len(opts.b) > 0 {
			samplesB, err := loadSamples(opts.b)
			if err != nil {
				return err
			}
			allSamples = append(append([]advise.FleetSample(nil), samplesA...), samplesB...)
		}
		diag := advise.DiagnoseFleetHardware(allSamples)
		if opts.json {
			enc := json.NewEncoder(stdout)
			enc.SetIndent("", "  ")
			return enc.Encode(diag)
		}
		_, err := io.WriteString(stdout, diag.Table())
		return err
	}

	var hwBase *advise.HWBaselineSummary
	if len(opts.hwReceipts) > 0 {
		hwBase, err = advise.LoadHWBaseline(opts.hwReceipts)
		if err != nil {
			return fmt.Errorf("fleet: %w", err)
		}
	}

	if len(opts.b) == 0 {
		rep := advise.AnalyzeReplicas(samplesA)
		if hwBase != nil {
			rep.HardwareBaseline = hwBase.CorrelateStragglers(rep.Stragglers)
		}
		if opts.htmlPath != "" {
			if err := writeFleetHTMLFile(opts.htmlPath, fleetHTMLInput{Replica: &rep, Options: opts}); err != nil {
				return fmt.Errorf("fleet: write HTML: %w", err)
			}
		}
		if opts.json {
			enc := json.NewEncoder(stdout)
			enc.SetIndent("", "  ")
			if err := enc.Encode(rep); err != nil {
				return err
			}
		} else {
			if _, err := io.WriteString(stdout, rep.Table()); err != nil {
				return err
			}
		}
		if !rep.Comparable && !opts.allowIncomparable {
			return fmt.Errorf("fleet: captures are INCOMPARABLE (%d issue(s)); pass -allow-incomparable to ignore", len(rep.ComparabilityIssues))
		}
		return nil
	}

	samplesB, err := loadSamples(opts.b)
	if err != nil {
		return err
	}
	cmp := advise.CompareFleets(samplesA, samplesB)
	if hwBase != nil {
		combined := append(append([]advise.StragglerCount(nil), cmp.A.Stragglers...), cmp.B.Stragglers...)
		cmp.HardwareBaseline = hwBase.CorrelateStragglers(combined)
	}
	if opts.htmlPath != "" {
		if err := writeFleetHTMLFile(opts.htmlPath, fleetHTMLInput{Compare: &cmp, Options: opts}); err != nil {
			return fmt.Errorf("fleet: write HTML: %w", err)
		}
	}
	if opts.json {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(cmp); err != nil {
			return err
		}
	} else {
		if _, err := io.WriteString(stdout, cmp.Table()); err != nil {
			return err
		}
	}
	if !cmp.Comparable && !opts.allowIncomparable {
		return fmt.Errorf("fleet: captures are INCOMPARABLE (%d issue(s)); pass -allow-incomparable to ignore", len(cmp.ComparabilityIssues))
	}
	return nil
}
