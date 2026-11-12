package main

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"strings"
	"sync"

	"encoding/json"
)

// The controller summary.
//
// A capture has two voices on one terminal: the target's output and the
// controller's own -- its warnings, its status line, the reason it exits
// nonzero. A script that needs the second has to pick it out of the first,
// and a target that logs heavily to stderr buries it. --summary-file=PATH
// separates them: the controller writes nothing of its own to stdout or
// stderr while the target runs, and puts all of it in one JSON document at
// PATH once the capture is over.
//
// The document is schema captureSummarySchema, version captureSummaryVersion.
// A field is added without changing the version; a field that is removed or
// changes meaning changes it. Status is the same object capture-status.json
// holds in the artifact and grows with it.
const (
	captureSummarySchema  = "cudaprof.capture-summary"
	captureSummaryVersion = 1
)

// captureSummary is the document --summary-file writes.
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
		if line = strings.TrimSpace(strings.TrimPrefix(line, "cudaprof: ")); line != "" {
			lines = append(lines, line)
		}
	}
	return lines
}

// runSummarizedCapture runs a capture whose controller output goes to
// opts.SummaryFile instead of the terminal.
func runSummarizedCapture(opts captureOptions, iketSpec string, iketFromFlag bool) error {
	// Refuse now what would otherwise be found out after the workload ran.
	if err := writeFileAtomic(opts.SummaryFile, nil); err != nil {
		return fmt.Errorf("summary file: %w", err)
	}
	log := new(lineLog)
	status, err := captureCommand(opts, iketSpec, iketFromFlag, io.Discard, log)
	if werr := writeCaptureSummary(opts.SummaryFile, buildCaptureSummary(opts, status, log.lines(), err)); werr != nil {
		return errors.Join(err, fmt.Errorf("write summary file: %w", werr))
	}
	return err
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
