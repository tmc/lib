package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/signal"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"sync"
	"syscall"

	obs_cudaprof "github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

// The controller summary.
//
// A capture has two voices on one terminal: the target's output and the
// controller's own -- its warnings, its status line, the reason it exits
// nonzero. A script that needs the second has to pick it out of the first,
// and a target that logs heavily to stderr buries it. So the controller
// keeps off the target's stdout altogether -- its status goes there only
// under --json -- and writes one JSON document when the capture is over:
// beside the output, at OUTPUT.status.json, or at --summary=PATH. With
// --summary it writes nothing of its own to stderr either while the target
// runs.
//
// The document is schema captureSummarySchema, version captureSummaryVersion.
// A field is added without changing the version; a field that is removed or
// changes meaning changes it. Status is the same object capture-status.json
// holds in the artifact and grows with it.
const (
	captureSummarySchema  = "cudaprof.capture-summary"
	captureSummaryVersion = 1

	fleetSampleSchema      = "cudaprof.fleet-sample"
	fleetSampleVersion     = 1
	fleetSampleFileName    = "fleet-sample.json"
	maxSummaryFleetWindows = 32
)

// captureSummary is the document --summary writes.
type captureSummary struct {
	Schema  string `json:"schema"`
	Version int    `json:"version"`
	// ExitCode is the status cudaprof capture exits with, and Error the
	// message it exits on, which is also the one line the command still
	// prints to stderr on its way out.
	ExitCode int    `json:"exit_code"`
	Error    string `json:"error,omitempty"`
	// Output is the -o path, when one was given.
	Output string `json:"output,omitempty"`
	// Outcome, CaptureSuccess and RunCompleteness are the status fields a
	// caller branches on; Ran is false when the target never ran, and the
	// rest of the capture fields are then absent.
	Ran             bool   `json:"ran"`
	Outcome         string `json:"outcome,omitempty"`
	CaptureSuccess  bool   `json:"capture_success"`
	RunCompleteness string `json:"run_completeness,omitempty"`
	CaptureError    string `json:"capture_error,omitempty"`
	// Target is how the target ended.
	Target          *summaryTarget `json:"target,omitempty"`
	ActivityRecords uint64         `json:"activity_records"`
	DroppedRecords  uint64         `json:"dropped_records"`
	FinalizeTrigger string         `json:"finalize_trigger,omitempty"`
	// FinalizeRequest and ProcessCompleteness are the blocks of the same
	// names in the status.
	FinalizeRequest     *finalizeReceipt     `json:"finalize_request,omitempty"`
	ProcessCompleteness *processCompleteness `json:"process_completeness,omitempty"`
	RunIdentity         *RunIdentity         `json:"run_identity,omitempty"`
	// GraphTraceMode is the active graph trace mode ("node", "graph", "off",
	// or "requested_unavailable") recorded for this capture.
	GraphTraceMode string `json:"graph_trace_mode,omitempty"`
	// Messages are the lines the controller would have written to stderr,
	// in order, without their "cudaprof: " prefix.
	Messages []string `json:"messages"`
	// Status is the capture status, as capture-status.json holds it.
	Status *captureStatus `json:"status,omitempty"`
}

// summaryTarget is how the target ended.
type summaryTarget struct {
	PID      int    `json:"pid"`
	ExitCode int    `json:"exit_code"`
	Signal   string `json:"signal,omitempty"`
}

// lineLog collects the controller's messages.
type lineLog struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (l *lineLog) Write(p []byte) (int, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.buf.Write(p)
}

func (l *lineLog) lines() []string {
	l.mu.Lock()
	defer l.mu.Unlock()
	lines := []string{}
	for _, line := range strings.Split(l.buf.String(), "\n") {
		// A line that starts with a tab continues the message above it.
		if strings.HasPrefix(line, "\t") && len(lines) > 0 {
			lines[len(lines)-1] += "\n" + strings.TrimRight(line, " \t\r")
			continue
		}
		if line = strings.TrimSpace(strings.TrimPrefix(line, "cudaprof: ")); line != "" {
			lines = append(lines, line)
		}
	}
	return lines
}

// summaryBesideOutput is where a capture's summary goes when --summary
// names no path.
func summaryBesideOutput(output string) string { return output + ".status.json" }

// runSummarizedCapture runs a capture and writes its summary.
//
// With --summary the controller's output goes to that file instead of the
// terminal. Without it the controller's messages stay on stderr and the
// summary is written beside the output, once this run has written the
// output: a capture that was refused, or failed before it published, leaves
// the summary of whatever capture is already there alone.
func runSummarizedCapture(opts captureOptions, iketSpec string, iketFromFlag bool) error {
	log := new(lineLog)
	path := opts.SummaryFile
	stdout, stderr := io.Writer(os.Stdout), io.MultiWriter(os.Stderr, log)
	if path != "" {
		// Refuse now what would otherwise be found out after the workload ran.
		if err := writeFileAtomic(path, nil); err != nil {
			return fmt.Errorf("summary file: %w", err)
		}
		stderr = log
		if !opts.JSON {
			stdout = io.Discard
		}
	}
	if opts.SummaryDir != "" {
		if err := os.MkdirAll(opts.SummaryDir, 0755); err != nil {
			return fmt.Errorf("summary dir: %w", err)
		}
	}
	// Trap SIGTERM across the whole capture + summary publication so a
	// supervisor killpg cannot interrupt writing <-o>.status.json or
	// --summary-dir after the capture finishes.
	if opts.termCh == nil {
		sigterm := make(chan os.Signal, 1)
		signal.Notify(sigterm, syscall.SIGTERM)
		defer signal.Stop(sigterm)
		termCh := make(chan struct{})
		done := make(chan struct{})
		defer close(done)
		go func() {
			select {
			case <-sigterm:
				close(termCh)
			case <-done:
			}
		}()
		opts.termCh = termCh
	}
	status, err := captureCommand(opts, iketSpec, iketFromFlag, stdout, stderr)
	var writeErrs []error
	if path != "" {
		if werr := writeCaptureSummary(path, buildCaptureSummary(opts, status, log.lines(), err)); werr != nil {
			writeErrs = append(writeErrs, fmt.Errorf("write summary file: %w", werr))
		}
	} else if status != nil && opts.Output != "" {
		if werr := writeCaptureSummary(summaryBesideOutput(opts.Output), buildCaptureSummary(opts, status, log.lines(), err)); werr != nil {
			writeErrs = append(writeErrs, fmt.Errorf("write summary file: %w", werr))
		}
	}
	if opts.SummaryDir != "" && status != nil {
		if werr := writeSummaryDir(opts.SummaryDir, opts, status); werr != nil {
			writeErrs = append(writeErrs, fmt.Errorf("write summary dir: %w", werr))
		}
	}
	if len(writeErrs) > 0 {
		return errors.Join(append([]error{err}, writeErrs...)...)
	}
	return err
}

type summaryDirError struct {
	Capture string `json:"capture,omitempty"`
	Error   string `json:"error"`
}

type summaryProcessKernels struct {
	Process    uint64        `json:"process"`
	Generation uint64        `json:"generation,omitempty"`
	Rank       string        `json:"rank,omitempty"`
	Report     *KernelReport `json:"report,omitempty"`
	Error      string        `json:"error,omitempty"`
}

type summaryMultiProcessKernels struct {
	Capture       string                  `json:"capture"`
	CaptureSHA256 string                  `json:"capture_sha256,omitempty"`
	Processes     []summaryProcessKernels `json:"processes"`
}

func multiProcessKernelSummary(cap *obs_cudaprof.Capture, output string, copts compareOptions) summaryMultiProcessKernels {
	out := summaryMultiProcessKernels{Capture: output}
	if sha, err := captureSHA256(output); err == nil {
		out.CaptureSHA256 = sha
	}
	candidates := discoverRankCandidates(cap)
	gens := make([]processGeneration, 0, len(candidates))
	for _, c := range candidates {
		gens = append(gens, c.gen)
	}
	names := fallbackRankNames(gens)
	re := regexp.MustCompile("")
	for _, c := range candidates {
		if c.journal == "" {
			continue
		}
		filtered := *cap
		filtered.Files = make(map[string][]byte, len(cap.Files))
		for name, data := range cap.Files {
			if isJournalMember(name) && name != c.journal {
				continue
			}
			filtered.Files[name] = data
		}
		entry := summaryProcessKernels{
			Process:    c.gen.Process,
			Generation: c.gen.Generation,
			Rank:       names[[2]uint64{c.gen.Process, c.gen.Generation}],
		}
		if kr, err := kernelReport(&filtered, re, copts, kernelOptions{sort: "time"}); err != nil {
			entry.Error = err.Error()
		} else {
			kr.Capture = output
			kr.CaptureSHA256 = out.CaptureSHA256
			entry.Report = kr
		}
		out.Processes = append(out.Processes, entry)
	}
	return out
}

// fleetSampleFile is the JSON document written to fleet-sample.json inside
// --summary-dir so cudaprof fleet can aggregate trays in milliseconds without
// re-decoding multi-hundred-MB .pprof captures.
type fleetSampleFile struct {
	Schema         string                        `json:"schema"`
	Version        int                           `json:"version"`
	Capture        string                        `json:"capture,omitempty"`
	CaptureSHA256  string                        `json:"capture_sha256,omitempty"`
	RunIdentity    *RunIdentity                  `json:"run_identity,omitempty"`
	GraphTraceMode string                        `json:"graph_trace_mode,omitempty"`
	Align          advise.Alignment              `json:"align,omitempty"`
	Sample         advise.FleetSample            `json:"sample"`
	Windows        map[string]advise.FleetSample `json:"windows,omitempty"`
	Error          string                        `json:"error,omitempty"`
}

func extractCaptureGraphTraceMode(cap *obs_cudaprof.Capture) string {
	if cap == nil {
		return ""
	}
	raw, ok := cap.Files["capture-status.json"]
	if !ok || len(raw) == 0 {
		return ""
	}
	var env struct {
		GraphTraceMode string          `json:"graph_trace_mode"`
		Capability     json.RawMessage `json:"capability"`
		Status         struct {
			GraphTraceMode string          `json:"graph_trace_mode"`
			Capability     json.RawMessage `json:"capability"`
			RunIdentity    *RunIdentity    `json:"run_identity"`
		} `json:"status"`
	}
	if json.Unmarshal(raw, &env) != nil {
		return ""
	}
	if env.Status.GraphTraceMode != "" {
		return env.Status.GraphTraceMode
	}
	if m, ok := captureGraphTraceMode(env.Status.Capability); ok && m != "" {
		return string(m)
	}
	if env.GraphTraceMode != "" {
		return env.GraphTraceMode
	}
	if m, ok := captureGraphTraceMode(env.Capability); ok && m != "" {
		return string(m)
	}
	if env.Status.RunIdentity != nil && env.Status.RunIdentity.ProfilerMode == profilerModeOff {
		return "off"
	}
	return ""
}

func buildFleetSampleSummary(cap *obs_cudaprof.Capture, output string, copts compareOptions) (fleetSampleFile, error) {
	ranks, err := fleetCaptureRanks(cap, nil, io.Discard)
	if err != nil {
		return fleetSampleFile{}, err
	}
	sampleName := filepath.Base(output)
	if sampleName == "" || sampleName == "." {
		sampleName = "capture"
	}
	overall, err := advise.SummarizeFleetCapture(sampleName, ranks, advise.AlignClock)
	if err != nil {
		return fleetSampleFile{}, err
	}
	if overall.SGLangMetrics == nil && output != "" {
		overall.SGLangMetrics = readSiblingSGLangMetrics(filepath.Dir(output))
	}
	runID := extractCaptureRunIdentity(cap)
	applyRunIdentityToFleetSample(&overall, runID)
	graphTraceMode := extractCaptureGraphTraceMode(cap)
	if graphTraceMode != "" {
		overall.GraphTraceMode = graphTraceMode
	}
	doc := fleetSampleFile{
		Schema:         fleetSampleSchema,
		Version:        fleetSampleVersion,
		Capture:        output,
		RunIdentity:    runID,
		GraphTraceMode: graphTraceMode,
		Align:          advise.AlignClock,
		Sample:         overall,
	}
	if output != "" {
		if sha, err := captureSHA256(output); err == nil {
			doc.CaptureSHA256 = sha
		}
	}

	decMaxRecords, decJournalBytes := decodeLimits(cap, copts.maxRecords, copts.journalBytes)
	if journals, jerr := timeline.Journals(cap); jerr == nil {
		if records, derr := timeline.Decode(journals, decMaxRecords, decJournalBytes); derr == nil {
			if set, werr := captureWindows(captureExportStatus(cap), records, windowRequest{}); werr == nil {
				names := set.Names()
				if len(names) > 0 && len(names) <= maxSummaryFleetWindows {
					windows := make(map[string]advise.FleetSample, len(names))
					for _, wn := range names {
						spec := wn.Name
						sel, serr := set.Select(spec)
						if serr != nil {
							spec = wn.Source + ":" + wn.Name
							sel, serr = set.Select(spec)
							if serr != nil {
								continue
							}
						}
						wList := sel.Windows
						keep := func(start, end uint64) bool {
							for _, win := range wList {
								if int64(start) >= win.Start && int64(end) <= win.End {
									return true
								}
							}
							return false
						}
						wRanks := make([]advise.Rank, len(ranks))
						copy(wRanks, ranks)
						for i := range wRanks {
							wRanks[i].Keep = keep
						}
						if ws, serr := advise.SummarizeFleetCapture(sampleName, wRanks, advise.AlignClock); serr == nil {
							ws.WindowName = spec
							applyRunIdentityToFleetSample(&ws, runID)
							if graphTraceMode != "" {
								ws.GraphTraceMode = graphTraceMode
							}
							windows[spec] = ws
						}
					}
					if len(windows) > 0 {
						doc.Windows = windows
					}
				}
			}
		}
	}
	return doc, nil
}

// readSiblingSGLangMetrics loads SGLang /metrics deltas from a sibling
// sglang-run.json or sglang-metrics.json beside a capture if present.
func readSiblingSGLangMetrics(dir string) *advise.SGLangMetrics {
	if dir == "" {
		return nil
	}
	if data, err := os.ReadFile(filepath.Join(dir, "sglang-metrics.json")); err == nil && len(data) > 0 {
		var m advise.SGLangMetrics
		if json.Unmarshal(data, &m) == nil && !m.Empty() {
			return &m
		}
	}
	if data, err := os.ReadFile(filepath.Join(dir, "sglang-run.json")); err == nil && len(data) > 0 {
		var env struct {
			SGLangMetrics *advise.SGLangMetrics `json:"sglang_metrics"`
		}
		if json.Unmarshal(data, &env) == nil && !env.SGLangMetrics.Empty() {
			return env.SGLangMetrics
		}
	}
	return nil
}

func readFleetSampleFile(path, displayPath, windowSpec string) (advise.FleetSample, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return advise.FleetSample{}, fmt.Errorf("fleet: read %s: %w", displayPath, err)
	}
	var doc fleetSampleFile
	if err := json.Unmarshal(data, &doc); err != nil {
		return advise.FleetSample{}, fmt.Errorf("fleet: decode %s: %w", displayPath, err)
	}
	if doc.Error != "" {
		return advise.FleetSample{}, fmt.Errorf("fleet: %s: %s", displayPath, doc.Error)
	}
	if doc.Schema != fleetSampleSchema || doc.Version != fleetSampleVersion {
		return advise.FleetSample{}, fmt.Errorf("fleet: %s: unsupported fleet-sample schema %q version %d (want %q version %d)",
			displayPath, doc.Schema, doc.Version, fleetSampleSchema, fleetSampleVersion)
	}
	if windowSpec == "" {
		s := doc.Sample
		if s.Name == "" {
			s.Name = filepath.Base(displayPath)
		}
		applyRunIdentityToFleetSample(&s, doc.RunIdentity)
		if s.GraphTraceMode == "" {
			s.GraphTraceMode = doc.GraphTraceMode
		}
		return s, nil
	}
	if s, ok := doc.Windows[windowSpec]; ok {
		if s.Name == "" {
			s.Name = filepath.Base(displayPath)
		}
		if s.WindowName == "" {
			s.WindowName = windowSpec
		}
		applyRunIdentityToFleetSample(&s, doc.RunIdentity)
		if s.GraphTraceMode == "" {
			s.GraphTraceMode = doc.GraphTraceMode
		}
		return s, nil
	}
	if _, bare, ok := strings.Cut(windowSpec, ":"); ok {
		if s, ok := doc.Windows[bare]; ok {
			if s.Name == "" {
				s.Name = filepath.Base(displayPath)
			}
			if s.WindowName == "" {
				s.WindowName = bare
			}
			applyRunIdentityToFleetSample(&s, doc.RunIdentity)
			if s.GraphTraceMode == "" {
				s.GraphTraceMode = doc.GraphTraceMode
			}
			return s, nil
		}
	}
	if len(doc.Windows) == 0 {
		return advise.FleetSample{}, fmt.Errorf("fleet: %s: -window %q requested, but %s has no named windows", displayPath, windowSpec, fleetSampleFileName)
	}
	avail := make([]string, 0, len(doc.Windows))
	for k := range doc.Windows {
		avail = append(avail, k)
	}
	sort.Strings(avail)
	return advise.FleetSample{}, fmt.Errorf("fleet: %s: window %q not found in %s (available: %s)", displayPath, windowSpec, fleetSampleFileName, strings.Join(avail, ", "))
}

// loadFleetSample loads one fleet input: a --summary-dir directory (resolving
// fleet-sample.json), a direct fleet-sample.json file, or a .pprof capture.
func loadFleetSample(p string, opts fleetOptions, limits obs_cudaprof.Limits, stderr io.Writer) (advise.FleetSample, error) {
	abs, err := filepath.Abs(p)
	if err != nil {
		return advise.FleetSample{}, err
	}
	fi, err := os.Stat(abs)
	if err != nil {
		return advise.FleetSample{}, fmt.Errorf("fleet: read capture %s: %w", p, err)
	}
	if fi.IsDir() {
		candidate := filepath.Join(abs, fleetSampleFileName)
		if cfi, cerr := os.Stat(candidate); cerr == nil && !cfi.IsDir() {
			return readFleetSampleFile(candidate, p, opts.window.spec)
		}
	} else if strings.HasSuffix(strings.ToLower(abs), ".json") {
		return readFleetSampleFile(abs, p, opts.window.spec)
	}

	cap, err := readCapturePathLimits(abs, limits)
	if err != nil {
		return advise.FleetSample{}, fmt.Errorf("fleet: read capture %s: %w", p, err)
	}
	if opts.evidence != nil {
		opts.evidence.Add(filepath.Base(p), cap)
	}
	ranks, err := fleetCaptureRanks(cap, opts.rankPattern, stderr)
	if err != nil {
		return advise.FleetSample{}, fmt.Errorf("fleet: %s: %w", p, err)
	}
	if opts.window.spec != "" {
		keep, err := processWindow(cap, opts.window, stderr)
		if err != nil {
			return advise.FleetSample{}, fmt.Errorf("fleet: %s: %w", p, err)
		}
		for i := range ranks {
			ranks[i].Keep = keep
		}
	}
	sample, err := advise.SummarizeFleetCapture(filepath.Base(p), ranks, opts.align)
	if err != nil {
		return advise.FleetSample{}, fmt.Errorf("fleet: %s: %w", p, err)
	}
	if opts.window.spec != "" {
		sample.WindowName = opts.window.spec
	}
	if gtm := extractCaptureGraphTraceMode(cap); gtm != "" {
		sample.GraphTraceMode = gtm
	}
	return sample, nil
}

// fleetCaptureRanks extracts one or more process ranks from cap for fleet and
// gate analysis. Multi-process captures delegate to processRanks; single-process
// captures (including legacy single-journal captures without a journal process
// ID) return a single rank so fleet works uniformly on 1-process and TP runs.
func fleetCaptureRanks(cap *obs_cudaprof.Capture, pattern *regexp.Regexp, w io.Writer) ([]advise.Rank, error) {
	procs, err := timeline.SplitProcesses(cap)
	if err == nil && len(procs) >= 2 {
		return processRanks(cap, pattern, w)
	}
	if err == nil && len(procs) == 1 {
		p := procs[0]
		commands := captureGenerationCommands(cap)
		command := commands[[2]uint64{p.Process, p.Generation}]
		name := fmt.Sprintf("pid%d", p.Process)
		if p.Generation > 1 {
			name = fmt.Sprintf("pid%d.%d", p.Process, p.Generation)
		}
		if pattern != nil {
			m := pattern.FindStringSubmatch(command)
			switch {
			case m == nil && command == "":
				return nil, fmt.Errorf("process %d generation %d has no recorded command, so -rank-pattern cannot name it", p.Process, p.Generation)
			case m == nil:
				return nil, fmt.Errorf("process %d generation %d: command %q does not match -rank-pattern %q", p.Process, p.Generation, command, pattern)
			case len(m) > 1:
				name = m[1]
			default:
				name = m[0]
			}
		}
		fmt.Fprintf(w, "rank %s: pid %d generation %d devices %v command %q\n", name, p.Process, p.Generation, p.Devices, command)
		return []advise.Rank{{Name: name, Capture: p.Capture}}, nil
	}
	// Fallback for single-journal captures whose journal omits process IDs.
	if journals, jerr := timeline.Journals(cap); jerr == nil && len(journals) == 1 {
		if streams, _ := timeline.Events(cap); len(streams) > 0 {
			name := "rank0"
			if pattern != nil {
				commands := captureGenerationCommands(cap)
				matched := false
				for _, cmd := range commands {
					if m := pattern.FindStringSubmatch(cmd); m != nil {
						if len(m) > 1 {
							name = m[1]
						} else {
							name = m[0]
						}
						matched = true
						break
					}
				}
				if !matched {
					return nil, fmt.Errorf("single-process capture has no command matching -rank-pattern %q", pattern)
				}
			}
			return []advise.Rank{{Name: name, Capture: cap}}, nil
		}
	}
	if err != nil {
		return nil, err
	}
	return nil, errors.New("capture has 0 process generations with device activity")
}

// writeSummaryDir writes processes.json, kernels.json, advise.json,
// launches.json, fleet-sample.json, and overhead.json into dir so compact JSON
// summaries can leave a Pod without copying the full .pprof.
func writeSummaryDir(dir string, opts captureOptions, status *captureStatus) error {
	if err := os.MkdirAll(dir, 0755); err != nil {
		return err
	}
	var errs []error

	// 1. processes.json
	proc := status.ProcessCompleteness
	if proc == nil {
		proc = deriveProcessCompleteness(status.captureResult)
	}
	if data, err := json.MarshalIndent(proc, "", "  "); err != nil {
		errs = append(errs, fmt.Errorf("processes.json: %w", err))
	} else if err := writeFileAtomic(filepath.Join(dir, "processes.json"), append(data, '\n')); err != nil {
		errs = append(errs, fmt.Errorf("processes.json: %w", err))
	}

	var cap *obs_cudaprof.Capture
	var readErr error
	if opts.Output == "" {
		readErr = errors.New("no capture output path (-o)")
	} else {
		limits := obs_cudaprof.Limits{FileBytes: opts.CaptureFileBytes, TotalBytes: opts.CaptureTotalBytes}
		cap, readErr = readCapturePathLimits(opts.Output, limits)
	}

	copts := compareOptions{
		phase:           -1,
		maxRecords:      opts.MaxJournalRecords,
		allowUnresolved: true,
		limits:          obs_cudaprof.Limits{FileBytes: opts.CaptureFileBytes, TotalBytes: opts.CaptureTotalBytes},
	}

	// 2. kernels.json
	var kernelsData []byte
	if readErr != nil {
		kernelsData, _ = json.MarshalIndent(summaryDirError{Capture: opts.Output, Error: readErr.Error()}, "", "  ")
	} else {
		if kr, kerr := kernelReport(cap, regexp.MustCompile(""), copts, kernelOptions{sort: "time"}); kerr != nil {
			if errors.Is(kerr, timeline.ErrMultiProcess) {
				kernelsData, _ = json.MarshalIndent(multiProcessKernelSummary(cap, opts.Output, copts), "", "  ")
			} else {
				kernelsData, _ = json.MarshalIndent(summaryDirError{Capture: opts.Output, Error: kerr.Error()}, "", "  ")
			}
		} else {
			kr.Capture = opts.Output
			if sha, serr := captureSHA256(opts.Output); serr == nil {
				kr.CaptureSHA256 = sha
			}
			kernelsData, _ = json.MarshalIndent(kr, "", "  ")
		}
	}
	if err := writeFileAtomic(filepath.Join(dir, "kernels.json"), append(kernelsData, '\n')); err != nil {
		errs = append(errs, fmt.Errorf("kernels.json: %w", err))
	}

	// 3. advise.json
	var adviseData []byte
	if readErr != nil {
		adviseData, _ = json.MarshalIndent(summaryDirError{Capture: opts.Output, Error: readErr.Error()}, "", "  ")
	} else {
		if rep, aerr := advise.Analyze(cap); aerr != nil {
			adviseData, _ = json.MarshalIndent(summaryDirError{Capture: opts.Output, Error: aerr.Error()}, "", "  ")
		} else if raw, jerr := rep.JSON(); jerr != nil {
			adviseData, _ = json.MarshalIndent(summaryDirError{Capture: opts.Output, Error: jerr.Error()}, "", "  ")
		} else {
			adviseData = []byte(raw)
		}
	}
	if !bytes.HasSuffix(adviseData, []byte("\n")) {
		adviseData = append(adviseData, '\n')
	}
	if err := writeFileAtomic(filepath.Join(dir, "advise.json"), adviseData); err != nil {
		errs = append(errs, fmt.Errorf("advise.json: %w", err))
	}

	// 4. launches.json (per-rank graphed vs eager launch breakdown)
	var launchesData []byte
	if readErr != nil {
		launchesData, _ = json.MarshalIndent(summaryDirError{Capture: opts.Output, Error: readErr.Error()}, "", "  ")
	} else {
		decMaxRecords, decJournalBytes := decodeLimits(cap, opts.MaxJournalRecords, 0)
		launchOpts := timeline.LaunchOptions{
			Top:          15,
			MaxRecords:   decMaxRecords,
			JournalBytes: decJournalBytes,
		}
		if ranks, lerr := analyzeLaunchRanks(cap, false, rankSelector{}, nil, launchOpts); lerr != nil {
			launchesData, _ = json.MarshalIndent(summaryDirError{Capture: opts.Output, Error: lerr.Error()}, "", "  ")
		} else {
			launchesData, _ = json.MarshalIndent(LaunchReport{
				Capture: opts.Output,
				Ranks:   ranks,
			}, "", "  ")
		}
	}
	if err := writeFileAtomic(filepath.Join(dir, "launches.json"), append(launchesData, '\n')); err != nil {
		errs = append(errs, fmt.Errorf("launches.json: %w", err))
	}

	// 5. fleet-sample.json (compact advise.FleetSample for fast cudaprof fleet)
	var fleetData []byte
	if readErr != nil {
		fleetData, _ = json.MarshalIndent(summaryDirError{Capture: opts.Output, Error: readErr.Error()}, "", "  ")
	} else {
		if doc, ferr := buildFleetSampleSummary(cap, opts.Output, copts); ferr != nil {
			fleetData, _ = json.MarshalIndent(summaryDirError{Capture: opts.Output, Error: ferr.Error()}, "", "  ")
		} else {
			fleetData, _ = json.MarshalIndent(doc, "", "  ")
		}
	}
	if err := writeFileAtomic(filepath.Join(dir, fleetSampleFileName), append(fleetData, '\n')); err != nil {
		errs = append(errs, fmt.Errorf("%s: %w", fleetSampleFileName, err))
	}

	// 6. overhead.json (per-rank and aggregate profiler overhead report)
	var overheadData []byte
	if readErr != nil {
		overheadData, _ = json.MarshalIndent(summaryDirError{Capture: opts.Output, Error: readErr.Error()}, "", "  ")
	} else {
		if rep, oerr := analyzeCaptureOverhead(cap, opts.Output, nil, opts.MaxJournalRecords, 0); oerr != nil {
			overheadData, _ = json.MarshalIndent(summaryDirError{Capture: opts.Output, Error: oerr.Error()}, "", "  ")
		} else {
			overheadData, _ = json.MarshalIndent(rep, "", "  ")
		}
	}
	if err := writeFileAtomic(filepath.Join(dir, "overhead.json"), append(overheadData, '\n')); err != nil {
		errs = append(errs, fmt.Errorf("overhead.json: %w", err))
	}

	return errors.Join(errs...)
}

// buildCaptureSummary assembles the summary of a capture that ended with err.
func buildCaptureSummary(opts captureOptions, status *captureStatus, messages []string, err error) captureSummary {
	s := captureSummary{Schema: captureSummarySchema, Version: captureSummaryVersion, Output: opts.Output, Messages: messages, Status: status}
	if err != nil {
		s.ExitCode, s.Error = 1, err.Error()
		var coded *exitCodeError
		if errors.As(err, &coded) {
			s.ExitCode = coded.Code
		}
	}
	if status == nil {
		return s
	}
	s.Ran = status.TargetPID != 0
	s.Outcome, s.CaptureSuccess, s.RunCompleteness, s.CaptureError = status.Outcome, status.CaptureSuccess, status.RunCompleteness, status.CaptureError
	if s.Ran {
		s.Target = &summaryTarget{PID: status.TargetPID, ExitCode: status.TargetExitCode, Signal: status.TargetSignal}
	}
	s.ActivityRecords, s.DroppedRecords, s.FinalizeTrigger = status.ActivityRecords, status.DroppedRecords, status.FinalizeTrigger
	s.FinalizeRequest, s.ProcessCompleteness, s.RunIdentity = status.FinalizeRequest, status.ProcessCompleteness, status.RunIdentity
	switch {
	case status.GraphTraceMode != "":
		s.GraphTraceMode = status.GraphTraceMode
	default:
		if m, ok := captureGraphTraceMode(status.Capability); ok && m != "" {
			s.GraphTraceMode = string(m)
		} else if opts.NoInject {
			s.GraphTraceMode = "off"
		} else if opts.GraphTrace != "" {
			s.GraphTraceMode = string(opts.GraphTrace)
		} else {
			s.GraphTraceMode = string(graphTraceGraph)
		}
	}
	return s
}

func writeCaptureSummary(path string, s captureSummary) error {
	data, err := json.MarshalIndent(s, "", "  ")
	if err != nil {
		return err
	}
	return writeFileAtomic(path, append(data, '\n'))
}
