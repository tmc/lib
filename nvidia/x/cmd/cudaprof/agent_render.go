package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/diff"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/parity"
)

// runAdviseAgent runs the parity.SnapshotFromCapture -> diff.Compare ->
// parity.RenderAgent/RenderFactTable pipeline for `cudaprof advise --format=agent|facts`,
// bypassing legacy advise prose rules and returning the deterministic 4-code exit status (0/1/2/4).
func runAdviseAgent(opts adviseOptions, limits cudaprof.Limits, stdout io.Writer) error {
	var receipt *parity.Receipt
	if opts.parityReceipt != "" {
		b, err := os.ReadFile(opts.parityReceipt)
		if err != nil {
			return &exitCodeError{Code: diff.ExitError, Err: fmt.Errorf("read parity receipt %s: %w", opts.parityReceipt, err)}
		}
		receipt = new(parity.Receipt)
		if err := json.Unmarshal(b, receipt); err != nil {
			return &exitCodeError{Code: diff.ExitUsage, Err: fmt.Errorf("parse parity receipt %s: %w", opts.parityReceipt, err)}
		}
	}

	loadSnap := func(path, label string, r *parity.Receipt, memFloor *float64) (*diff.Snapshot, error) {
		absPath, err := filepath.Abs(path)
		if err != nil {
			return nil, &exitCodeError{Code: diff.ExitError, Err: err}
		}
		cap, err := readCapturePathLimits(absPath, limits)
		if err != nil {
			return nil, &exitCodeError{Code: diff.ExitError, Err: fmt.Errorf("read %s capture %s: %w", label, path, err)}
		}
		capSHA, err := parity.SHA256File(absPath)
		if err != nil {
			return nil, &exitCodeError{Code: diff.ExitError, Err: fmt.Errorf("hash %s capture %s: %w", label, path, err)}
		}
		return parity.SnapshotFromCapture(cap, parity.SnapshotOptions{
			Label:         label,
			CaptureSHA256: capSHA,
			MemFloorGiB:   memFloor,
			ParityReceipt: r,
		}), nil
	}

	var baseSnap, prevSnap *diff.Snapshot
	var err error
	if opts.base != "" {
		baseSnap, err = loadSnap(opts.base, "base", nil, nil)
		if err != nil {
			return err
		}
	}
	if opts.prev != "" {
		prevSnap, err = loadSnap(opts.prev, "prev", nil, nil)
		if err != nil {
			return err
		}
	}
	candSnap, err := loadSnap(opts.capture, "cand", receipt, opts.memFloorGiB)
	if err != nil {
		return err
	}

	d := diff.Compare(baseSnap, prevSnap, candSnap)
	switch opts.format {
	case "agent":
		_, err = io.WriteString(stdout, parity.RenderAgent(d, parity.RenderOptions{}))
	case "facts":
		_, err = io.WriteString(stdout, parity.RenderFactTable(d))
	default:
		return &exitCodeError{Code: diff.ExitUsage, Err: fmt.Errorf("unknown format %q", opts.format)}
	}
	if err != nil {
		return &exitCodeError{Code: diff.ExitError, Err: err}
	}
	if code := parity.ExitCode(d); code != diff.ExitOK {
		return &exitCodeError{Code: code}
	}
	return nil
}

// runAgentDiffCommand compares JSON snapshots with diff.Compare, renders
// --format=agent|facts|json (bypassing legacy advise prose rules), and returns
// the deterministic 4-code exit status (0/1/2/4).
func runAgentDiffCommand(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("agent-diff", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	basePath := fs.String("base", "", "baseline snapshot JSON")
	prevPath := fs.String("prev", "", "previous snapshot JSON")
	candPath := fs.String("cand", "", "candidate snapshot JSON")
	format := fs.String("format", "agent", "agent, facts, or json")
	nextCmd := fs.String("next-cmd", "", "concrete next command")
	parallelSafe := fs.Bool("parallel-safe", false, "mark disjoint [2]/[3] PARALLEL_SAFE")
	if err := fs.Parse(args); err != nil || *candPath == "" {
		return &exitCodeError{Code: diff.ExitUsage, Err: fmt.Errorf("agent-diff usage: %v", err)}
	}
	var snaps [3]*diff.Snapshot
	for i, p := range [3]string{*basePath, *prevPath, *candPath} {
		if p == "" {
			continue
		}
		b, err := os.ReadFile(p)
		if err == nil {
			snaps[i] = new(diff.Snapshot)
			err = json.Unmarshal(b, snaps[i])
		}
		if err != nil {
			return &exitCodeError{Code: diff.ExitError, Err: err}
		}
	}
	d := diff.Compare(snaps[0], snaps[1], snaps[2])
	var err error
	switch *format {
	case "", "agent":
		_, err = io.WriteString(stdout, parity.RenderAgent(d, parity.RenderOptions{NextCmd: *nextCmd, AllowParallelSafe: *parallelSafe}))
	case "facts":
		_, err = io.WriteString(stdout, parity.RenderFactTable(d))
	case "json":
		err = json.NewEncoder(stdout).Encode(d)
	default:
		return &exitCodeError{Code: diff.ExitUsage, Err: fmt.Errorf("unknown format %q", *format)}
	}
	if err != nil {
		return &exitCodeError{Code: diff.ExitError, Err: err}
	}
	if code := parity.ExitCode(d); code != diff.ExitOK {
		return &exitCodeError{Code: code}
	}
	return nil
}
