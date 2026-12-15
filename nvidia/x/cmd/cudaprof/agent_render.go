package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/diff"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/parity"
)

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
