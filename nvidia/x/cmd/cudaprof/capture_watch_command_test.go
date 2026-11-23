package main

import (
	"os"
	"path/filepath"
	"testing"
	"time"
)

// TestSessionWatchRefreshesCommands checks that a process which renames
// itself after it starts is recorded by its last name, and that a pid taken
// over by another process does not rename the generation that held it.
func TestSessionWatchRefreshesCommands(t *testing.T) {
	dir := t.TempDir()
	for _, d := range []string{"process-21-1", "process-22-1"} {
		if err := os.Mkdir(filepath.Join(dir, d), 0700); err != nil {
			t.Fatal(err)
		}
	}
	cmdline := map[int]string{21: "python3 -c from multiprocessing.spawn import spawn_main", 22: "python3 -c from multiprocessing.spawn import spawn_main"}
	started := map[int]string{21: "100", 22: "101"}
	w := &sessionWatch{
		dir: dir, seen: map[string]bool{}, command: map[[2]uint64]string{}, first: map[[2]uint64]string{}, start: map[[2]uint64]string{},
		cmdline: func(pid int) string { return cmdline[pid] },
		started: func(pid int) string { return started[pid] },
	}
	w.readCommands()

	// Process 21 sets its title; pid 22 exits and is reused by another process.
	cmdline[21] = "sglang::scheduler_TP1"
	cmdline[22], started[22] = "sleep 60", "900"
	w.readCommands()
	if got := w.command[[2]uint64{21, 1}]; got != "python3 -c from multiprocessing.spawn import spawn_main" {
		t.Fatalf("refreshed before the interval: pid 21 is %q", got)
	}
	w.refreshed = time.Now().Add(-commandRefreshInterval)
	w.readCommands()
	if got := w.command[[2]uint64{21, 1}]; got != "sglang::scheduler_TP1" {
		t.Errorf("pid 21 is %q, want its title", got)
	}
	if got := w.command[[2]uint64{22, 1}]; got != "python3 -c from multiprocessing.spawn import spawn_main" {
		t.Errorf("pid 22 is %q, want the command of the process that held the pid", got)
	}
	if got := w.first[[2]uint64{21, 1}]; got != "python3 -c from multiprocessing.spawn import spawn_main" {
		t.Errorf("pid 21 was first %q, want its spawn argv", got)
	}
}

// TestSelectsRenamedWorker checks that --processes=cmd: selects a worker
// by either the command it started with or the name it took later.
func TestSelectsRenamedWorker(t *testing.T) {
	k := [2]uint64{21, 1}
	tests := []struct {
		spec string
		want bool
	}{
		{"cmd:spawn_main", true},
		{"cmd:scheduler_TP", true},
		{"cmd:detokenizer", false},
	}
	for _, tt := range tests {
		s, err := parseProcessSelection(tt.spec)
		if err != nil {
			t.Fatal(err)
		}
		s.first = map[[2]uint64]string{k: "python3 -c from multiprocessing.spawn import spawn_main"}
		s.commands = map[[2]uint64]string{k: "sglang::scheduler_TP1"}
		if got := s.selectsWorker(21, 1); got != tt.want {
			t.Errorf("%s selects the renamed worker: %v, want %v", tt.spec, got, tt.want)
		}
	}
}
