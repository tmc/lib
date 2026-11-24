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

// writeSummaryDir writes processes.json, kernels.json, and advise.json into dir
// so compact JSON summaries can leave a Pod without copying the full .pprof.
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

	// 2. kernels.json
	var kernelsData []byte
	if readErr != nil {
		kernelsData, _ = json.MarshalIndent(summaryDirError{Capture: opts.Output, Error: readErr.Error()}, "", "  ")
	} else {
		copts := compareOptions{
			phase:           -1,
			maxRecords:      opts.MaxJournalRecords,
			allowUnresolved: true,
			limits:          obs_cudaprof.Limits{FileBytes: opts.CaptureFileBytes, TotalBytes: opts.CaptureTotalBytes},
		}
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
	s.FinalizeRequest, s.ProcessCompleteness = status.FinalizeRequest, status.ProcessCompleteness
	return s
}

func writeCaptureSummary(path string, s captureSummary) error {
	data, err := json.MarshalIndent(s, "", "  ")
	if err != nil {
		return err
	}
	return writeFileAtomic(path, append(data, '\n'))
}
