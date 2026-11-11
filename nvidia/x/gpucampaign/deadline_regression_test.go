//go:build unix

package gpucampaign

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"sync/atomic"
	"testing"
	"time"
)

func markerCommand(path string, delay string) []string {
	return []string{"/bin/sh", "-c", `sleep "$1"; printf child > "$2"`, "cpu-only", delay, path}
}

func assertAbsent(t *testing.T, path string) {
	t.Helper()
	if _, err := os.Stat(path); !os.IsNotExist(err) {
		t.Fatalf("CPU child marker exists or stat failed: %v", err)
	}
}

func TestAbsoluteCampaignDeadlineAfterChildStarts(t *testing.T) {
	marker := filepath.Join(t.TempDir(), "child")
	r := NewRunner(time.Second)
	var calls atomic.Int32
	r.now = func() time.Time {
		if calls.Add(1) == 2 {
			time.Sleep(700 * time.Millisecond)
		}
		return time.Now()
	}
	result := r.Run(context.Background(), Phase{Name: "cpu-post-start", Argv: markerCommand(marker, "0.6"), Cap: 800 * time.Millisecond})
	if !result.TimedOut || result.Status != Hold {
		t.Fatalf("late child result = %+v", result)
	}
	assertAbsent(t, marker)
}

func TestAbsoluteCampaignDeadlinePassedToHealth(t *testing.T) {
	marker := filepath.Join(t.TempDir(), "health-child")
	r := NewRunner(100 * time.Millisecond)
	caller, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	var healthDeadline time.Time
	r.Health = func(ctx context.Context) error {
		healthDeadline, _ = ctx.Deadline()
		time.Sleep(time.Until(r.deadline.Add(30 * time.Millisecond)))
		// CPU-only fake health: no SMI/driver/tool invocation.
		err := exec.CommandContext(ctx, "/bin/sh", "-c", `printf health > "$1"`, "cpu-only", marker).Run()
		if err != nil {
			return err
		}
		return nil
	}
	result := r.Run(caller, Phase{Name: "cpu-failure-health-branch", Argv: []string{"/bin/sh", "-c", "exit 7"}, Cap: 50 * time.Millisecond, GPU: true})
	if result.Status != Hold {
		t.Fatal(result)
	}
	if !healthDeadline.Equal(r.deadline) {
		t.Errorf("health got deadline %v, want campaign %v", healthDeadline, r.deadline)
	}
	if r.Lost() == "" {
		t.Error("expired fake health should retain failure")
	}
	assertAbsent(t, marker)
}

// Delayed runner bookkeeping exhausts campaign time before CommandContext is
// built. This portable CPU control needs no FIFO or health subprocess.
func TestAbsoluteCampaignDeadlineBeforeChildStart(t *testing.T) {
	marker := filepath.Join(t.TempDir(), "child")
	r := NewRunner(200 * time.Millisecond)
	var calls atomic.Int32
	r.now = func() time.Time {
		if calls.Add(1) == 2 {
			time.Sleep(300 * time.Millisecond)
		}
		return time.Now()
	}
	result := r.Run(context.Background(), Phase{Name: "cpu-late-start", Argv: markerCommand(marker, "0"), Cap: 150 * time.Millisecond})
	if !result.TimedOut || result.Status != Hold {
		t.Fatalf("pre-start deadline result=%+v", result)
	}
	assertAbsent(t, marker)
}
