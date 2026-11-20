//go:build unix

package nccllaunchcmd

import (
	"context"
	"io"
	"slices"
	"sync"
	"syscall"
	"testing"
	"time"
)

type signalRecord struct {
	pid int
	sig syscall.Signal
}

// recordSignals records every signal supervise sends to a process group,
// and still delivers it.
func recordSignals(t *testing.T) func() []signalRecord {
	var mu sync.Mutex
	var sent []signalRecord
	old := signalGroup
	signalGroup = func(pid int, sig syscall.Signal) {
		mu.Lock()
		sent = append(sent, signalRecord{pid, sig})
		mu.Unlock()
		old(pid, sig)
	}
	t.Cleanup(func() { signalGroup = old })
	return func() []signalRecord {
		mu.Lock()
		defer mu.Unlock()
		return append([]signalRecord(nil), sent...)
	}
}

func shProc(name, script string) *proc {
	return &proc{name: name, argv: []string{"sh", "-c", script}, stdout: io.Discard, stderr: io.Discard}
}

// A process group whose leader supervise has reaped may be gone and its ID
// reused by an unrelated process, so the SIGKILL that follows the grace
// period must reach only groups still running, and none after supervise
// returns. A group that ignores SIGTERM is still killed. (The failing proc
// waits so that the stubborn one has set its trap before SIGTERM.)
func TestSuperviseKillsOnlyRunningGroups(t *testing.T) {
	const grace = 200 * time.Millisecond
	tests := []struct {
		name   string
		procs  []*proc
		status int
		killed []string // names of procs that must receive SIGKILL
	}{
		{
			name:   "all exit on SIGTERM",
			procs:  []*proc{shProc("fail", "exit 3"), shProc("sleep", "exec sleep 30")},
			status: 3,
		},
		{
			name:   "one ignores SIGTERM",
			procs:  []*proc{shProc("fail", "sleep 0.5; exit 3"), shProc("stubborn", `trap "" TERM; exec sleep 30`)},
			status: 3,
			killed: []string{"stubborn"},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			sent := recordSignals(t)
			if got := supervise(context.Background(), tt.procs, grace); got != tt.status {
				t.Errorf("supervise = %d, want %d", got, tt.status)
			}
			time.Sleep(3 * grace)
			names := make(map[int]string)
			for _, p := range tt.procs {
				names[p.cmd.Process.Pid] = p.name
			}
			var killed []string
			for _, s := range sent() {
				if s.sig == syscall.SIGKILL {
					killed = append(killed, names[s.pid])
				}
			}
			if !slices.Equal(killed, tt.killed) {
				t.Errorf("SIGKILL sent to %q, want %q", killed, tt.killed)
			}
		})
	}
}
