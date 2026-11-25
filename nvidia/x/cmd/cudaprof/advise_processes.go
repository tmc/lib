package main

import (
	"fmt"
	"io"
	"regexp"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

var autoRankTokenRe = regexp.MustCompile(`(?i)(?:^|[^A-Za-z0-9])(?:(TP|EP|DP|PP)(\d+)|rank[_\-:]?(\d+))(?:$|[^A-Za-z0-9])`)

// autoProcessRankNames derives clean rank labels when no explicit -rank-pattern
// is provided. It first tries extracting unique rank tokens (TP0, EP0, rank0,
// ...) from every process's command line; if unavailable, it uses rank<device>
// when each process maps to a single distinct GPU device; otherwise it returns
// nil so callers fall back to pid<P>.
func autoProcessRankNames(procs []timeline.ProcessCapture, commandOf func(timeline.ProcessCapture) string) []string {
	if len(procs) == 0 {
		return nil
	}
	// 1. Try rank tokens in command lines (e.g. sglang::scheduler_TP0 -> TP0).
	cmdNames := make([]string, len(procs))
	cmdSeen := make(map[string]bool, len(procs))
	cmdOK := true
	for i, p := range procs {
		m := autoRankTokenRe.FindStringSubmatch(commandOf(p))
		if m == nil {
			cmdOK = false
			break
		}
		var label string
		if m[1] != "" {
			label = strings.ToUpper(m[1]) + m[2]
		} else {
			label = "rank" + m[3]
		}
		if cmdSeen[label] {
			cmdOK = false
			break
		}
		cmdSeen[label] = true
		cmdNames[i] = label
	}
	if cmdOK {
		return cmdNames
	}

	// 2. Fall back to rank<device> when every process owns one distinct GPU.
	devNames := make([]string, len(procs))
	devSeen := make(map[uint32]bool, len(procs))
	devOK := true
	for i, p := range procs {
		if len(p.Devices) != 1 || devSeen[p.Devices[0]] {
			devOK = false
			break
		}
		devSeen[p.Devices[0]] = true
		devNames[i] = fmt.Sprintf("rank%d", p.Devices[0])
	}
	if devOK {
		return devNames
	}
	return nil
}

// processRanks splits one capture of several processes, such as the
// tensor-parallel workers of a server, into one rank per process generation
// that recorded device activity, and writes which process each rank is to w.
//
// Without pattern a rank is named from its command line rank token (such as
// TP0..TP3 or rank0..rank3) when every process carries a unique one, else
// rank<device> when each process owns a single distinct GPU, falling back to
// pidP (or pidP.G for a generation after the first). With pattern, a rank is
// named by pattern's first submatch in the generation's command line, or its
// whole match when it has no submatch, so 'TP\d+' names SGLang's scheduler
// processes by their tensor-parallel rank. A generation whose command does not
// match is an error: a rank named by guess would bind findings to the wrong
// worker.
func processRanks(cap *cudaprof.Capture, pattern *regexp.Regexp, w io.Writer) ([]advise.Rank, error) {
	maxRecords, journalBytes := decodeLimits(cap, 0, 0)
	procs, err := timeline.SplitProcessesLimits(cap, maxRecords, journalBytes)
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
	var autoNames []string
	if pattern == nil {
		autoNames = autoProcessRankNames(procs, func(p timeline.ProcessCapture) string {
			return commands[key{p.Process, p.Generation}]
		})
	}
	var ranks []advise.Rank
	seen := map[string]uint64{}
	for i, p := range procs {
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
		} else if autoNames != nil {
			name = autoNames[i]
		}
		if other, dup := seen[name]; dup {
			return nil, fmt.Errorf("processes %d and %d are both named rank %q", other, p.Process, name)
		}
		seen[name] = p.Process
		routeProcessIKETSidecars(p.Capture, p.Process, p.Generation)
		fmt.Fprintf(w, "rank %s: pid %d generation %d devices %v command %q\n", name, p.Process, p.Generation, p.Devices, command)
		ranks = append(ranks, advise.Rank{Name: name, Capture: p.Capture})
	}
	return ranks, nil
}

// routeProcessIKETSidecars keeps only the per-PID IKET sidecars belonging to
// (pid, gen) in a split process capture. Multi-process captures embed one
// sidecar per rank (such as iket-pid-<pid>.iket.json or .cprf); leaving other
// ranks' sidecars in cap.Files causes capturefiles.IKET to fail closed with
// multiple candidate traces.
func routeProcessIKETSidecars(cap *cudaprof.Capture, pid, gen uint64) {
	if cap == nil || len(cap.Files) == 0 || pid == 0 {
		return
	}
	for name := range cap.Files {
		if !isProcessIKETSidecar(name) {
			continue
		}
		attr := cudaprof.ParseIKETAttribution(name)
		if attr.PID == 0 {
			continue
		}
		if attr.PID != pid || (attr.Generation != 0 && gen != 0 && attr.Generation != gen) {
			delete(cap.Files, name)
		}
	}
}

func isProcessIKETSidecar(name string) bool {
	if isIKETSidecarFileName(name) {
		return true
	}
	return strings.HasSuffix(strings.ToLower(name), ".cprf")
}

// processWindow resolves a -window of a multi-process capture and returns a
// filter that keeps the device records lying wholly inside it. The window is
// resolved once, from every process's records, so one named window -- a
// supplied window from window-mark, an NVTX range one process pushed, or a
// profiler range -- selects the same interval on every rank.
func processWindow(cap *cudaprof.Capture, f windowFlags, w io.Writer) (func(start, end uint64) bool, error) {
	req, err := f.request(true)
	if err != nil {
		return nil, err
	}
	journals, err := timeline.Journals(cap)
	if err != nil {
		return nil, err
	}
	maxRecords, journalBytes := decodeLimits(cap, 0, 0)
	records, err := timeline.Decode(journals, maxRecords, journalBytes)
	if err != nil {
		return nil, err
	}
	set, err := captureWindows(captureExportStatus(cap), records, *req)
	if err != nil {
		return nil, err
	}
	sel, err := set.Select(req.spec)
	if err != nil {
		return nil, fmt.Errorf("-window: %w", err)
	}
	fmt.Fprintf(w, "window %s: %d occurrence(s) covering %d ns\n", req.spec, len(sel.Windows), sel.Nanos())
	windows := sel.Windows
	return func(start, end uint64) bool {
		for _, win := range windows {
			if int64(start) >= win.Start && int64(end) <= win.End {
				return true
			}
		}
		return false
	}, nil
}
