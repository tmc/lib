// Command pairedtiming scores paired ABBA timings of a candidate against a
// baseline and prints per-shape ratios, per-load ratios, the weighted
// geometric-mean score, a block bootstrap interval and a sign test.
//
// Usage:
//
//	pairedtiming [-estimator geometric|sum] [-bootstrap N] [-seed S] [-format blocks|okc] [-kernels] [-elasticity] [-clock-tolerance-frac F] [-allow-void] [-require-environment] [-json] [file.json]
//
// The default blocks format is
//
//	{"series": [{
//	  "name": "decode-1", "load": "decode", "weight": 46,
//	  "intercept": 4.29,                   // optional; or:
//	  "control": [[one1, two1, two2, one2], ...],
//	  "blocks": [[a1, b1, b2, a2], ...],
//	  "environment": [{"arm": "a1", "process_samples": 2, ...}, ...]
//	}]}
//
// where a is the baseline, b the candidate, all in one time unit, in the
// order they ran. The optional environment key holds one
// telemetry.ArmCheck per timed arm of the series: what was on the device
// and what its SM clock did while the arm ran. The arms of all series are
// judged together with telemetry.JudgeArms, SM clocks being compared within
// a series, and the verdict is printed first. A void verdict (a foreign
// process, a clock-reducing event, or SM clocks further apart than
// -clock-tolerance-frac, a fraction) is an error and prints no score unless
// -allow-void is given. An input that carries no environment records, as
// every okc profile does, is unchecked, and so is one in which any series
// carries none, whatever the other series carry; unchecked is an error only
// under -require-environment. The okc format is an Open Kernel Challenge judge profile
// (benchmarks[].baseline_runs_ns, runs_ns, replay_overhead.overhead_ns,
// case.load, case.weight); consecutive sample pairs form one block. With
// -kernels, the judge's per-case kernel tables are summed into one
// case-weighted table per load. With -elasticity, each kernel's share of the
// log score is printed: cutting a kernel with elasticity E by 10% on every
// shape raises log(score) by about 0.1·E (see package okcprofile).
//
// The command reads samples only; it never runs a workload.
package pairedtimingcmd

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"text/tabwriter"

	"github.com/tmc/lib/nvidia/x/host/timing"
	"github.com/tmc/lib/nvidia/x/obs/telemetry"
)

func Run(args []string) int {
	if err := run(args, os.Stdin, os.Stdout, os.Stderr); err != nil {
		fmt.Fprintln(os.Stderr, "pairedtiming:", err)
		return 1
	}
	return 0
}

type input struct {
	Series []struct {
		Name      string
		Load      string
		Weight    float64
		Intercept float64
		Control   [][4]float64
		Blocks    [][4]float64

		// Environment is the device evidence for the series' timed arms.
		Environment []telemetry.ArmCheck
	}
}

type shapeReport struct {
	Name      string    `json:"name"`
	Load      string    `json:"load"`
	Weight    float64   `json:"weight"`
	Intercept float64   `json:"intercept"`
	Blocks    int       `json:"blocks"`
	Ratio     float64   `json:"ratio"`
	MinRatio  float64   `json:"min_ratio"`
	Baseline  float64   `json:"baseline"`
	Candidate float64   `json:"candidate"`
	Ratios    []float64 `json:"ratios"`
}

type report struct {
	Estimator  string                  `json:"estimator"`
	Shapes     []shapeReport           `json:"shapes"`
	Loads      []timing.LoadScore      `json:"loads"`
	Speedup    float64                 `json:"speedup"`
	Interval   *timing.Interval        `json:"interval,omitempty"`
	Draws      int                     `json:"draws,omitempty"`
	Seed       uint64                  `json:"seed,omitempty"`
	Wins       int                     `json:"block_wins"`
	Losses     int                     `json:"block_losses"`
	SignP      float64                 `json:"sign_p"`
	Kernels    *timing.Table           `json:"kernels,omitempty"`
	Elasticity *timing.ElasticityTable `json:"elasticity,omitempty"`

	// Environment is the verdict over the environment records the input
	// carried; never clear when a series carried none.
	Environment *telemetry.Environment `json:"environment,omitempty"`
}

func run(args []string, stdin io.Reader, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("pairedtiming", flag.ContinueOnError)
	fs.SetOutput(stderr)
	estimator := fs.String("estimator", "geometric", "block ratio: geometric or sum")
	draws := fs.Int("bootstrap", 10000, "bootstrap resamples; 0 disables the interval")
	seed := fs.Uint64("seed", 1, "bootstrap seed")
	format := fs.String("format", "blocks", "input format: blocks or okc")
	kernels := fs.Bool("kernels", false, "with -format okc, also print the weighted per-kernel table from the judge's profile reports")
	elasticity := fs.Bool("elasticity", false, "with -format okc, also print each kernel's share of the log score")
	clockTolerance := fs.Float64("clock-tolerance-frac", 0, "void when SM clocks within a series differ by more than this `fraction` of the lowest (0 means telemetry.DefaultClockTolerance)")
	allowVoid := fs.Bool("allow-void", false, "score an input whose environment is void")
	requireEnv := fs.Bool("require-environment", false, "refuse an input whose environment is not clear")
	asJSON := fs.Bool("json", false, "print JSON")
	fs.Usage = func() {
		fmt.Fprintln(stderr, "usage: pairedtiming [flags] [file.json]")
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if fs.NArg() > 1 {
		return errors.New("expected at most one input file")
	}
	e, err := timing.ParseEstimator(*estimator)
	if err != nil {
		return err
	}
	r := stdin
	if fs.NArg() == 1 {
		f, err := os.Open(fs.Arg(0))
		if err != nil {
			return err
		}
		defer f.Close()
		r = f
	}
	if (*kernels || *elasticity) && *format != "okc" {
		return errors.New("-kernels and -elasticity need -format okc")
	}
	series, profile, arms, bare, err := decode(r, *format)
	if err != nil {
		return err
	}
	env := judgeEnvironment(arms, bare, *clockTolerance)
	refuse := env.Require(*requireEnv)
	if *allowVoid && env.State == telemetry.EnvironmentVoid {
		refuse = nil
	}
	if refuse != nil {
		// A refused input prints no number: a partial table or JSON
		// document would be read as a result.
		if !*asJSON {
			printEnvironment(stdout, env)
		}
		return fmt.Errorf("environment: %w", refuse)
	}
	rep, err := analyze(series, e, *draws, *seed)
	if err != nil {
		return err
	}
	rep.Environment = &env
	if *kernels {
		t, err := timing.Kernels(profile)
		if err != nil {
			return err
		}
		rep.Kernels = &t
	}
	if *elasticity {
		t, err := timing.Elasticities(profile)
		if err != nil {
			return err
		}
		rep.Elasticity = &t
	}
	if *asJSON {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(rep)
	}
	printEnvironment(stdout, env)
	return printText(stdout, rep)
}

// judgeEnvironment judges the environment records an input carried. bare
// names the series that carried none. An input that carried none at all is
// unchecked, and one with a bare series is never clear: the records of the
// other series say nothing about the arms of that one. A void verdict
// stays void.
func judgeEnvironment(arms []telemetry.ArmCheck, bare []string, tolerance float64) telemetry.Environment {
	env := telemetry.JudgeArms(arms, tolerance)
	if len(arms) == 0 {
		env.Reasons = []telemetry.EnvironmentReason{{Kind: telemetry.EnvUnread, Text: "input carries no environment records"}}
		return env
	}
	for _, name := range bare {
		env.Reasons = append(env.Reasons, telemetry.EnvironmentReason{
			Kind: telemetry.EnvUnread,
			Text: fmt.Sprintf("series %s: no environment records", name),
		})
	}
	if len(bare) > 0 && env.State == telemetry.EnvironmentClear {
		env.State = telemetry.EnvironmentUnchecked
	}
	return env
}

// printEnvironment prints the verdict, its reasons and an empty line.
func printEnvironment(w io.Writer, env telemetry.Environment) {
	fmt.Fprintf(w, "environment: %s\n", env.State)
	for _, r := range env.Reasons {
		fmt.Fprintf(w, "  %s\n", r.Text)
	}
	fmt.Fprintln(w)
}

// decode returns the series in r, for the okc format the judge profile they
// came from, and for the blocks format the environment records the series
// carried, each in the group of its series, and the names of the series
// that carried none.
func decode(r io.Reader, format string) ([]timing.Series, *timing.File, []telemetry.ArmCheck, []string, error) {
	dec := json.NewDecoder(r)
	switch format {
	case "blocks":
		dec.DisallowUnknownFields()
		var in input
		if err := dec.Decode(&in); err != nil {
			return nil, nil, nil, nil, fmt.Errorf("decode blocks: %w", err)
		}
		var out []timing.Series
		var arms []telemetry.ArmCheck
		var bare []string
		for i, s := range in.Series {
			name := s.Name
			if name == "" {
				name = fmt.Sprint(i)
			}
			h := s.Intercept
			if len(s.Control) > 0 {
				if h != 0 {
					return nil, nil, nil, nil, fmt.Errorf("series %s: both intercept and control given", name)
				}
				var cb []timing.ControlBlock
				for _, c := range s.Control {
					cb = append(cb, timing.ControlBlock{One1: c[0], Two1: c[1], Two2: c[2], One2: c[3]})
				}
				var err error
				if h, err = timing.Intercept(cb); err != nil {
					return nil, nil, nil, nil, fmt.Errorf("series %s: %w", name, err)
				}
			}
			ps := timing.Series{Name: name, Load: s.Load, Weight: s.Weight, Intercept: h}
			for _, b := range s.Blocks {
				ps.Blocks = append(ps.Blocks, timing.Block{A1: b[0], B1: b[1], B2: b[2], A2: b[3]})
			}
			out = append(out, ps)
			if len(s.Environment) == 0 {
				bare = append(bare, name)
			}
			for _, a := range s.Environment {
				a.Group = name
				arms = append(arms, a)
			}
		}
		return out, nil, arms, bare, nil
	case "okc":
		f, err := timing.Decode(r)
		if err != nil {
			return nil, nil, nil, nil, err
		}
		series, err := f.Series()
		return series, f, nil, nil, err
	}
	return nil, nil, nil, nil, fmt.Errorf("unknown format %q", format)
}

func analyze(series []timing.Series, e timing.Estimator, draws int, seed uint64) (*report, error) {
	sc, results, err := timing.ScoreSeries(series, e)
	if err != nil {
		return nil, err
	}
	rep := &report{Estimator: e.String(), Loads: sc.Loads, Speedup: sc.Speedup}
	for i, s := range series {
		r := results[i]
		rep.Shapes = append(rep.Shapes, shapeReport{
			Name: s.Name, Load: s.Load, Weight: s.Weight, Intercept: s.Intercept,
			Blocks: len(s.Blocks), Ratio: r.Ratio, MinRatio: r.MinRatio,
			Baseline: r.Baseline, Candidate: r.Candidate, Ratios: r.Ratios,
		})
		for _, x := range r.Ratios {
			switch {
			case x > 1:
				rep.Wins++
			case x < 1:
				rep.Losses++
			}
		}
	}
	rep.SignP = timing.SignTest(rep.Wins, rep.Losses)
	if draws > 0 {
		iv, err := timing.Bootstrap(series, e, draws, seed)
		if err != nil {
			return nil, err
		}
		rep.Interval, rep.Draws, rep.Seed = &iv, draws, seed
	}
	return rep, nil
}

func printText(w io.Writer, rep *report) error {
	tw := tabwriter.NewWriter(w, 0, 4, 2, ' ', tabwriter.AlignRight)
	fmt.Fprintln(tw, "shape\tload\tweight\tblocks\tintercept\tbaseline\tcandidate\tratio\tmin\t")
	for _, s := range rep.Shapes {
		fmt.Fprintf(tw, "%s\t%s\t%g\t%d\t%.4g\t%.4g\t%.4g\t%.4f\t%.4f\t\n",
			s.Name, s.Load, s.Weight, s.Blocks, s.Intercept, s.Baseline, s.Candidate, s.Ratio, s.MinRatio)
	}
	if err := tw.Flush(); err != nil {
		return err
	}
	fmt.Fprintln(w)
	tw = tabwriter.NewWriter(w, 0, 4, 2, ' ', tabwriter.AlignRight)
	fmt.Fprintln(tw, "load\tweighted baseline\tweighted candidate\tspeedup\t")
	for _, l := range rep.Loads {
		fmt.Fprintf(tw, "%s\t%.6g\t%.6g\t%.4f\t\n", l.Load, l.Baseline, l.Candidate, l.Speedup)
	}
	if err := tw.Flush(); err != nil {
		return err
	}
	fmt.Fprintf(w, "\nscore %.4f (%s estimator, geometric mean over %d loads)\n", rep.Speedup, rep.Estimator, len(rep.Loads))
	if rep.Interval != nil {
		fmt.Fprintf(w, "95%% block bootstrap [%.4f, %.4f] (%d draws, seed %d; within this campaign only)\n",
			rep.Interval.Lo, rep.Interval.Hi, rep.Draws, rep.Seed)
	}
	fmt.Fprintf(w, "blocks won %d, lost %d, sign test p=%.3g\n", rep.Wins, rep.Losses, rep.SignP)
	if rep.Kernels != nil {
		if err := printKernels(w, rep.Kernels); err != nil {
			return err
		}
	}
	if rep.Elasticity != nil {
		return printElasticity(w, rep.Elasticity)
	}
	return nil
}

func printElasticity(w io.Writer, t *timing.ElasticityTable) error {
	fmt.Fprintf(w, "\nratio-of-medians score %.4f over %d loads; kernel tables cover %.1f%% of judged time\n",
		t.Score, t.Loads, 100*t.Coverage)
	tw := tabwriter.NewWriter(w, 0, 4, 2, ' ', 0)
	fmt.Fprintln(tw, "elasticity\tcalls\tkernel")
	for _, k := range t.Kernels {
		name := k.Kernel
		if k.Truncated {
			name += "..."
		}
		if k.Merged {
			name += " (merged rows)"
		}
		fmt.Fprintf(tw, "%.1f%%\t%d\t%s\n", 100*k.E, k.Calls, name)
	}
	return tw.Flush()
}

func printKernels(w io.Writer, t *timing.Table) error {
	fmt.Fprintln(w)
	tw := tabwriter.NewWriter(w, 0, 4, 2, ' ', 0)
	fmt.Fprintln(tw, "load\tweighted µs\tshare\tcases\tcalls\tkernel")
	for _, k := range t.Kernels {
		name := k.Kernel
		if k.Truncated {
			name += "..."
		}
		if k.Merged {
			name += " (merged rows)"
		}
		fmt.Fprintf(tw, "%s\t%.1f\t%.1f%%\t%d\t%d\t%s\n", k.Load, float64(k.Weighted)/1e3, 100*k.Share, k.Cases, k.Calls, name)
	}
	if err := tw.Flush(); err != nil {
		return err
	}
	if t.Hidden > 0 {
		fmt.Fprintf(w, "%d kernel groups hidden by the judge; calls are lower bounds\n", t.Hidden)
	}
	if t.Overlap {
		fmt.Fprintln(w, "kernels overlapped; rows include waits and shares can sum past 100%")
	}
	return nil
}
