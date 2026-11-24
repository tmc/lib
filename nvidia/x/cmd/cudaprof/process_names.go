package main

import (
	"fmt"
	"path/filepath"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

type processKey struct {
	process    uint64
	generation uint64
}

// processNameTable maps (process, generation) and pid to the recorded command
// line from capture-status.json, including setproctitle renames recorded by
// the capture watch.
type processNameTable struct {
	byGen map[processKey]string
	byPID map[uint64]string
}

// captureProcessNames reads recorded process command lines from
// capture-status.json using the same ProcessCompleteness / deriveProcessCompleteness
// source as advise -per-process.
func captureProcessNames(cap *cudaprof.Capture) processNameTable {
	var t processNameTable
	if cap == nil {
		return t
	}
	if _, ok := cap.Files["capture-status.json"]; !ok {
		return t
	}
	status := captureExportStatus(cap)
	p := status.ProcessCompleteness
	if p == nil {
		p = deriveProcessCompleteness(status)
	}
	if p == nil || len(p.Generations) == 0 {
		return t
	}
	t.byGen = make(map[processKey]string, len(p.Generations))
	t.byPID = make(map[uint64]string, len(p.Generations))
	for _, g := range p.Generations {
		if g.Command == "" {
			continue
		}
		t.byGen[processKey{g.Process, g.Generation}] = g.Command
		if t.byPID[g.Process] == "" {
			t.byPID[g.Process] = g.Command
		}
	}
	return t
}

func (t processNameTable) empty() bool {
	return len(t.byGen) == 0 && len(t.byPID) == 0
}

func (t processNameTable) command(process, generation uint64) string {
	if process == 0 {
		return ""
	}
	if generation != 0 {
		if cmd := t.byGen[processKey{process, generation}]; cmd != "" {
			return cmd
		}
	}
	return t.byPID[process]
}

func (t processNameTable) displayName(process, generation uint64) string {
	return readableProcessName(t.command(process, generation))
}

// readableProcessName extracts a concise process or rank title from a recorded
// command line. A setproctitle rename (such as "sglang::scheduler_TP0") is a
// single non-path token and is returned directly; a full spawn argv (such as
// "python3 -c from multiprocessing.spawn import spawn_main") returns "" so
// callers fall back cleanly to PID-based naming.
func readableProcessName(command string) string {
	cmd := strings.TrimSpace(strings.TrimRight(command, "\x00"))
	if cmd == "" {
		return ""
	}
	fields := strings.Fields(cmd)
	if len(fields) != 1 {
		return ""
	}
	tok := fields[0]
	if strings.Contains(tok, "/") {
		tok = filepath.Base(tok)
	}
	if tok == "" || isGenericInterpreterName(tok) {
		return ""
	}
	if len(tok) > 64 {
		tok = tok[:64]
	}
	return tok
}

func isGenericInterpreterName(name string) bool {
	low := strings.ToLower(name)
	if low == "sh" || low == "bash" || low == "zsh" || low == "dash" || low == "env" || low == "python" {
		return true
	}
	if strings.HasPrefix(low, "python3") {
		rest := strings.TrimPrefix(low, "python3")
		if rest == "" || rest[0] == '.' {
			return true
		}
	}
	return false
}

// formatProcessTrackPrefix formats a Perfetto track prefix for a process.
// When a readable setproctitle name is present, it formats "name (pid P)"
// (or "name (pid P gen G)" for generation > 1); otherwise it falls back to
// "pid P" (or "pid P gen G").
func formatProcessTrackPrefix(name string, pid, generation uint64) string {
	if name != "" {
		if pid == 0 {
			return name
		}
		if generation > 1 {
			return fmt.Sprintf("%s (pid %d gen %d)", name, pid, generation)
		}
		return fmt.Sprintf("%s (pid %d)", name, pid)
	}
	if pid == 0 {
		return ""
	}
	if generation > 1 {
		return fmt.Sprintf("pid %d gen %d", pid, generation)
	}
	return fmt.Sprintf("pid %d", pid)
}

func traceRecordPID(r traceRecord) uint32 {
	if r.rec.ProcessID != 0 {
		return r.rec.ProcessID
	}
	if r.process != 0 {
		return uint32(r.process)
	}
	if r.kind != trackDevice {
		return r.group[0]
	}
	return 0
}
