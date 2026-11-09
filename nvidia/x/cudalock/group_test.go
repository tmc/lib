//go:build darwin || linux

package cudalock

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"syscall"
	"testing"
	"time"
)

// exitedGroup returns the process group of a child that has exited.
func exitedGroup(t *testing.T) int {
	t.Helper()
	cmd := exec.Command("/bin/sh", "-c", "exit 0")
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	if err := cmd.Run(); err != nil {
		t.Fatal(err)
	}
	pgid := cmd.Process.Pid
	if groupAlive(pgid) {
		t.Skipf("process group %d reused", pgid)
	}
	return pgid
}

func deadPID(t *testing.T) int {
	t.Helper()
	pid := 99999999
	for isAlive(pid) {
		pid++
	}
	return pid
}

func TestParseOwnerPGID(t *testing.T) {
	const base = "pid=42 host=h label=l token=h-42-1-2 epoch=1 at=2026-11-09T00:00:00+00:00 lane=short"
	for _, tc := range []struct {
		name string
		line string
		pgid int
		ok   bool
	}{
		{"absent", base, 0, true},
		{"present", base + " pgid=4242", 4242, true},
		{"zero", base + " pgid=0", 0, false},
		{"negative", base + " pgid=-5", 0, false},
		{"text", base + " pgid=abc", 0, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			o, err := ParseOwner([]byte(tc.line + "\n"))
			if (err == nil) != tc.ok {
				t.Fatalf("ParseOwner error=%v want ok=%v", err, tc.ok)
			}
			if o.PGID != tc.pgid {
				t.Fatalf("PGID=%d want %d", o.PGID, tc.pgid)
			}
		})
	}
	o := Owner{PID: 42, Host: "h", Label: "l", Epoch: 1, At: time.Unix(1, 0).UTC(), PGID: 77}
	if got, err := ParseOwner([]byte(o.String())); err != nil || got.PGID != 77 {
		t.Fatalf("round trip %q: owner=%+v error=%v", o.String(), got, err)
	}
}

func TestGroupAlive(t *testing.T) {
	if !groupAlive(syscall.Getpgrp()) {
		t.Fatal("own process group reported empty")
	}
	if pgid := exitedGroup(t); groupAlive(pgid) {
		t.Fatalf("exited group %d reported alive", pgid)
	}
}

func TestDeadHolderReclaimRequiresEmptyGroup(t *testing.T) {
	for _, tc := range []struct {
		name    string
		pgid    func(*testing.T) int
		reclaim bool
	}{
		{"no group recorded", func(*testing.T) int { return 0 }, true},
		{"empty group", exitedGroup, true},
		{"live group", func(*testing.T) int { return syscall.Getpgrp() }, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			lockDir := filepath.Join(t.TempDir(), "lock")
			if err := os.Mkdir(lockDir, 0755); err != nil {
				t.Fatal(err)
			}
			owner := Owner{
				PID:   deadPID(t),
				Host:  shortHostname(),
				Label: "dead-wrapper",
				Epoch: time.Now().Unix() - 100,
				At:    time.Now().Add(-100 * time.Second),
				PGID:  tc.pgid(t),
			}
			if err := os.WriteFile(filepath.Join(lockDir, "owner"), []byte(owner.String()), 0644); err != nil {
				t.Fatal(err)
			}
			if s, err := Status(lockDir); err != nil || s.OwnerAlive == tc.reclaim {
				t.Fatalf("status alive=%v error=%v want alive=%v", s.OwnerAlive, err, !tc.reclaim)
			}
			ctx, cancel := context.WithTimeout(context.Background(), 300*time.Millisecond)
			defer cancel()
			h, err := Acquire(ctx, WithDir(lockDir), WithLabel("reclaimer"), WithPollInterval(50*time.Millisecond))
			if (err == nil) != tc.reclaim {
				t.Fatalf("Acquire error=%v want reclaim=%v", err, tc.reclaim)
			}
			if err == nil {
				if err := h.Release(); err != nil {
					t.Fatal(err)
				}
			}
		})
	}
}
