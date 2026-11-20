package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"strconv"

	"github.com/tmc/lib/nvidia/x/obs/cudacallgraph"
	"github.com/tmc/lib/nvidia/x/host/otlp"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

const coverageUsage = "Usage: cudaprof coverage [--capture-file-bytes=N] [--capture-total-bytes=N] [-expect-process pid] [-scopes file.json] [-sglang-spans file.jsonl] capture"

type stepScope struct {
	cudacallgraph.Scope
	TraceID string `json:"trace_id,omitempty"`
	StepID  string `json:"step_id,omitempty"`
}

type stepScopeCoverage struct {
	stepScope
	KernelSamples int `json:"kernel_samples"`
}

type stepCoverageSummary struct {
	Observed          int `json:"observed"`
	Mapped            int `json:"mapped"`
	WithKernelSamples int `json:"with_kernel_samples"`
}

type workerCoverageReport struct {
	Steps        *stepCoverageSummary           `json:"steps,omitempty"`
	Completeness string                         `json:"run_completeness,omitempty"`
	Generations  *processCompleteness           `json:"process_completeness,omitempty"`
	Workers      []cudacallgraph.WorkerCoverage `json:"workers"`
	Scopes       []stepScopeCoverage            `json:"scopes,omitempty"`
	SGLang       *cudaprof.SGLangAttribution    `json:"sglang_tokens,omitempty"`
}

func runCoverageCommand(args []string, out io.Writer) error {
	args, limits, err := parseReadLimits(args)
	if err != nil {
		return err
	}
	fs := flag.NewFlagSet("coverage", flag.ContinueOnError)
	scopes := fs.String("scopes", "", "JSON array mapping step scopes to exact process and NVTX range names")
	sglang := fs.String("sglang-spans", "", "SGLang request, step, and token span JSONL")
	var expected []string
	fs.Func("expect-process", "expected worker PID (repeatable)", func(s string) error {
		pid, err := strconv.ParseUint(s, 10, 64)
		if err != nil || pid == 0 {
			return fmt.Errorf("invalid expected PID %q", s)
		}
		expected = append(expected, strconv.FormatUint(pid, 10))
		return nil
	})
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if fs.NArg() != 1 {
		return errors.New(coverageUsage)
	}
	cap, err := readCapturePathLimits(fs.Arg(0), limits)
	if err != nil {
		return err
	}
	status := captureExportStatus(cap)
	g := coverageGraph(cap)
	if receipt := status.ProcessCompleteness; receipt != nil {
		for _, gen := range receipt.Generations {
			if gen.Selected && gen.Process != 0 {
				expected = append(expected, strconv.FormatUint(gen.Process, 10))
			}
		}
	}
	report := workerCoverageReport{Completeness: status.RunCompleteness, Generations: status.ProcessCompleteness, Workers: g.Coverage(expected)}
	if *scopes != "" {
		f, err := os.Open(*scopes)
		if err != nil {
			return err
		}
		defer f.Close()
		var wanted []stepScope
		dec := json.NewDecoder(f)
		dec.DisallowUnknownFields()
		if err := dec.Decode(&wanted); err != nil {
			return fmt.Errorf("read scopes: %w", err)
		}
		for _, s := range wanted {
			if s.Process == "" || s.Range == "" {
				return errors.New("scope requires process and range")
			}
		}
		scopes := make([]cudacallgraph.Scope, len(wanted))
		for i, s := range wanted {
			if (s.TraceID == "") != (s.StepID == "") {
				return errors.New("scope step mapping requires both trace_id and step_id")
			}
			scopes[i] = s.Scope
		}
		for i, c := range g.CountScopes(scopes) {
			report.Scopes = append(report.Scopes, stepScopeCoverage{stepScope: wanted[i], KernelSamples: c.KernelSamples})
		}
	}
	if *sglang != "" {
		f, err := os.Open(*sglang)
		if err != nil {
			return err
		}
		defer f.Close()
		spans, err := cudaprof.ReadSGLangSpans(f)
		if err != nil {
			return err
		}
		result, err := cudaprof.AttributeSGLang(spans)
		if err != nil {
			return err
		}
		report.SGLang = &result
		report.Steps, err = joinStepScopes(spans, report.Scopes)
		if err != nil {
			return err
		}

	}
	enc := json.NewEncoder(out)
	enc.SetIndent("", "  ")
	return enc.Encode(report)
}

func joinStepScopes(spans []otlp.Span, scopes []stepScopeCoverage) (*stepCoverageSummary, error) {
	type key struct{ trace, step string }
	steps := make(map[key]bool)
	for _, span := range spans {
		if span.Attrs["span_kind"] == "step" {
			steps[key{span.TraceID, fmt.Sprint(span.Attrs["step_id"])}] = true
		}
	}
	mapped := make(map[key]bool)
	observed := make(map[key]bool)
	owners := make(map[cudacallgraph.Scope]key)
	for _, row := range scopes {
		if row.TraceID == "" {
			continue
		}
		k := key{row.TraceID, row.StepID}
		if !steps[k] {
			return nil, fmt.Errorf("scope names unknown step %q in trace %q", k.step, k.trace)
		}
		if prev, ok := owners[row.Scope]; ok && prev != k {
			return nil, fmt.Errorf("process %s range %q maps to multiple steps", row.Process, row.Range)
		}
		owners[row.Scope] = k
		mapped[k] = true
		if row.KernelSamples > 0 {
			observed[k] = true
		}
	}
	return &stepCoverageSummary{Observed: len(steps), Mapped: len(mapped), WithKernelSamples: len(observed)}, nil
}

func coverageGraph(cap *cudaprof.Capture) *cudacallgraph.Graph {
	g := new(cudacallgraph.Graph)
	if cap.Profile == nil {
		return g
	}
	for _, s := range cap.Profile.Sample {
		label := func(key string) string {
			if v := s.Label[key]; len(v) == 1 {
				return v[0]
			}
			return ""
		}
		if label("subtype") != "kernel" {
			continue
		}
		pid := label("pid")
		if pid == "0" {
			pid = ""
		}
		launch := &cudacallgraph.LaunchSite{Process: pid, GraphNode: label("graph_node_id"), NVTX: s.Label["nvtx"]}
		if label("cupti.external.stack_status") == "matched" && label("cupti.external.stack") != "" {
			launch.Attribution = "retained host stack"
		} else if len(launch.NVTX) > 0 {
			launch.Attribution = "recorded NVTX range"
		}
		g.Launches = append(g.Launches, launch)
	}
	return g
}
