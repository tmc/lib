package main

import (
	"fmt"
	"io"
	"regexp"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

// processRanks splits one capture of several processes, such as the
// tensor-parallel workers of a server, into one rank per process generation
// that recorded device activity, and writes which process each rank is to w.
//
// Without pattern a rank is named pidP, or pidP.G for a generation after the
// first. With it, a rank is named by pattern's first submatch in the
// generation's command line, or its whole match when it has no submatch, so
// 'TP\d+' names SGLang's scheduler processes by their tensor-parallel rank.
// A generation whose command does not match is an error: a rank named by
// guess would bind findings to the wrong worker.
func processRanks(cap *cudaprof.Capture, pattern *regexp.Regexp, w io.Writer) ([]advise.Rank, error) {
	procs, err := timeline.SplitProcesses(cap)
	if err != nil {
		return nil, err
	}
	if len(procs) < 2 {
		return nil, fmt.Errorf("capture has %d process generation(s) with device activity; -per-process needs at least two", len(procs))
	}
	type key struct{ process, generation uint64 }
	commands := map[key]string{}
	if _, ok := cap.Files["capture-status.json"]; ok {
		status := captureExportStatus(cap)
		p := status.ProcessCompleteness
		if p == nil {
			p = deriveProcessCompleteness(status)
		}
		for _, g := range p.Generations {
			commands[key{g.Process, g.Generation}] = g.Command
		}
	}
	var ranks []advise.Rank
	seen := map[string]uint64{}
	for _, p := range procs {
		command := commands[key{p.Process, p.Generation}]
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
		if other, dup := seen[name]; dup {
			return nil, fmt.Errorf("processes %d and %d are both named rank %q", other, p.Process, name)
		}
		seen[name] = p.Process
		fmt.Fprintf(w, "rank %s: pid %d generation %d devices %v command %q\n", name, p.Process, p.Generation, p.Devices, command)
		ranks = append(ranks, advise.Rank{Name: name, Capture: p.Capture})
	}
	return ranks, nil
}
