//go:build linux && !android

package gpucampaign

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"golang.org/x/sys/unix"
)

func TestGroupLinuxOwnedChildHelper(t *testing.T) {
	mode := os.Getenv("GPUCAMPAIGN_OWNED_CPU_CHILD")
	selected := false
	for _, arg := range os.Args[1:] {
		selected = selected || arg == "-test.run=^TestGroupLinuxOwnedChildHelper$"
	}
	if mode == "" || !selected {
		return
	}
	fmt.Printf("owned-pid=%d\n", os.Getpid())
	switch mode {
	case "pass":
		os.Exit(0)
	case "fail":
		os.Exit(3)
	case "sleep":
		time.Sleep(10 * time.Second)
		os.Exit(0)
	default:
		os.Exit(99)
	}
}

// These are only direct CPU child processes owned by this test runner. No PID
// reuse is induced and no unrelated process/group is ever signaled.
func TestGroupLinuxOwnedLeafs(t *testing.T) {
	tests := []struct {
		name     string
		mode     string
		cap      time.Duration
		status   Status
		exit     int
		timedOut bool
	}{
		{"pass", "pass", time.Second, Pass, 0, false},
		{"exit3", "fail", time.Second, Hold, 3, false},
		{"cancel", "sleep", 100 * time.Millisecond, Hold, -1, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			log := filepath.Join(t.TempDir(), "owned.log")
			r := NewRunner(5 * time.Second)
			r.Grace = 250 * time.Millisecond
			started := time.Now()
			got := r.Run(context.Background(), Phase{Name: tt.name,
				Argv: []string{os.Args[0], "-test.run=^TestGroupLinuxOwnedChildHelper$"},
				Env:  []string{"GPUCAMPAIGN_OWNED_CPU_CHILD=" + tt.mode}, Cap: tt.cap, Log: log,
			})
			if got.Status != tt.status || got.ExitCode != tt.exit || got.TimedOut != tt.timedOut || time.Since(started) > 3*time.Second {
				t.Fatalf("Run = %+v, elapsed %v", got, time.Since(started))
			}
			body, err := os.ReadFile(log)
			if err != nil {
				t.Fatal(err)
			}
			text := strings.TrimSpace(string(body))
			pid, err := strconv.Atoi(strings.TrimPrefix(text, "owned-pid="))
			if err != nil || pid <= 0 {
				t.Fatalf("owned child did not report PID: %q", text)
			}
			var info unix.Siginfo
			if err := unix.Waitid(unix.P_PID, pid, &info, unix.WEXITED|unix.WNOHANG|unix.WNOWAIT, nil); !errors.Is(err, unix.ECHILD) {
				t.Fatalf("owned child not reaped: %v", err)
			}
		})
	}
}

func TestGroupLinuxPreCanceledStartsNoChild(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	r := NewRunner(time.Second)
	got := r.Run(ctx, Phase{Name: "pre-canceled", Argv: []string{os.Args[0], "-test.run=^TestGroupLinuxOwnedChildHelper$"},
		Env: []string{"GPUCAMPAIGN_OWNED_CPU_CHILD=pass"}, Cap: time.Second / 2})
	if got.Status != Hold || !strings.Contains(got.Reason, "canceled") {
		t.Fatalf("Run = %+v", got)
	}
}

func TestGroupLinuxPreStartDeadlineMakesNoSignalClaim(t *testing.T) {
	ctx, cancel := context.WithDeadline(context.Background(), time.Now().Add(-time.Second))
	defer cancel()
	cmd := exec.CommandContext(ctx, "not-started")
	buf := &boundedBuffer{max: 1024}
	cmd.Stdout, cmd.Stderr = buf, buf
	err := runProcessGroup(ctx, cmd)
	if !errors.Is(err, context.DeadlineExceeded) || errors.Is(err, errGroupSignaled) || strings.Contains(processGroupDeadlineReason(err, time.Second), "group killed") {
		t.Fatalf("pre-start error claimed signal: %v", err)
	}
}
