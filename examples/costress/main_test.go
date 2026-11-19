package main

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"
)

func TestParseAndFormatCoreSet(t *testing.T) {
	tests := []struct {
		name    string
		in      string
		want    []int
		wantFmt string
		wantErr bool
	}{
		{"empty", "", nil, "", false},
		{"single", "3", []int{3}, "3", false},
		{"range", "0-3", []int{0, 1, 2, 3}, "0-3", false},
		{"mixed and unsorted", "6,0-2,8-9,1", []int{0, 1, 2, 6, 8, 9}, "0-2,6,8-9", false},
		{"negative", "-1", nil, "", true},
		{"inverted range", "5-2", nil, "", true},
		{"empty element", "0,,2", nil, "", true},
		{"non-numeric", "a-b", nil, "", true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := parseCoreSet(tt.in)
			if (err != nil) != tt.wantErr {
				t.Fatalf("parseCoreSet(%q) err = %v, wantErr %v", tt.in, err, tt.wantErr)
			}
			if tt.wantErr {
				return
			}
			if !slices.Equal(got, tt.want) {
				t.Errorf("parseCoreSet(%q) = %v, want %v", tt.in, got, tt.want)
			}
			if fmtGot := formatCoreSet(got); fmtGot != tt.wantFmt {
				t.Errorf("formatCoreSet(%v) = %q, want %q", got, fmtGot, tt.wantFmt)
			}
		})
	}
}

// checkSingleCycle verifies that perm forms one cycle visiting every element
// in [0, len(perm)) exactly once.
func checkSingleCycle(perm []uint32) error {
	n := len(perm)
	if n == 0 {
		return fmt.Errorf("empty permutation")
	}
	visited := make([]bool, n)
	idx := uint32(0)
	for step := range n {
		if int(idx) >= n {
			return fmt.Errorf("out-of-bounds index %d at step %d", idx, step)
		}
		if visited[idx] {
			return fmt.Errorf("cycle closed early at step %d (visited %d of %d)", step, step, n)
		}
		visited[idx] = true
		idx = perm[idx]
	}
	if idx != 0 {
		return fmt.Errorf("did not return to 0 after %d steps (at %d)", n, idx)
	}
	return nil
}

func TestPointerChaseSingleCycle(t *testing.T) {
	for _, n := range []int{1, 2, 16, 1024} {
		perm := buildPointerChase(n, 42)
		if err := checkSingleCycle(perm); err != nil {
			t.Errorf("n=%d: %v", n, err)
		}
	}
	buf := buildStridedChase(64*128, 7)
	idx := uint32(0)
	for step := range 128 {
		idx = buf[idx]
		if idx%cacheLineUint32s != 0 {
			t.Fatalf("step %d: unaligned stride index %d", step, idx)
		}
		if step < 127 && idx == 0 {
			t.Fatalf("strided chase closed early at step %d", step)
		}
	}
	if idx != 0 {
		t.Fatalf("strided chase did not return to 0 after 128 hops (at %d)", idx)
	}
}

// TestPointerChaseMutantFails verifies that a broken pointer-chase builder
// (a self-loop mutant that defeats 2x LLC traversal) is rejected by checkSingleCycle.
func TestPointerChaseMutantFails(t *testing.T) {
	mutant := make([]uint32, 64)
	for i := range mutant {
		mutant[i] = uint32(i) // identity self-loops: never leaves slot 0
	}
	if err := checkSingleCycle(mutant); err == nil {
		t.Fatal("planted self-loop pointer-chase mutant unexpectedly passed checkSingleCycle")
	}
}

func checkNullArm(sum *Summary) error {
	if sum.Arm != ArmIdle {
		return fmt.Errorf("arm = %q, want %q", sum.Arm, ArmIdle)
	}
	if sum.Ops != 0 {
		return fmt.Errorf("idle arm recorded %d ops, want 0", sum.Ops)
	}
	return nil
}

func TestNullArmMutantFails(t *testing.T) {
	mutant := &Summary{
		ReadyRecord: ReadyRecord{Arm: ArmIdle, Workers: 2},
		Ops:         4096, // planted mutant: idle arm secretly burned CPU
	}
	if err := checkNullArm(mutant); err == nil {
		t.Fatal("planted active-idle mutant unexpectedly passed checkNullArm")
	}
}

func TestAllArms(t *testing.T) {
	arms := []struct {
		arm      string
		wantUnit string
		wantZero bool
	}{
		{ArmIdle, "none", true},
		{ArmCPU, "iterations", false},
		{ArmLLC, "hops", false},
		{ArmTLB, "mmap_cycles", false},
		{ArmMemBW, "bytes", false},
	}
	for _, tc := range arms {
		t.Run(tc.arm, func(t *testing.T) {
			readyPath := filepath.Join(t.TempDir(), "ready.json")
			sum, err := run(context.Background(), Config{
				Arm:        tc.arm,
				Cores:      []int{0, 1},
				Duration:   30 * time.Millisecond,
				LLCBytes:   128 << 10,
				TLBPages:   8,
				MemBWBytes: 256 << 10,
				ReadyFile:  readyPath,
				Seed:       1,
			})
			if err != nil {
				t.Fatalf("run(%s): %v", tc.arm, err)
			}
			if sum.Workers != 2 {
				t.Errorf("workers = %d, want 2", sum.Workers)
			}
			if sum.RequestedCores != "0-1" {
				t.Errorf("requested_cores = %q, want 0-1", sum.RequestedCores)
			}
			if sum.OpsUnit != tc.wantUnit {
				t.Errorf("ops_unit = %q, want %q", sum.OpsUnit, tc.wantUnit)
			}
			if tc.wantZero {
				if err := checkNullArm(sum); err != nil {
					t.Error(err)
				}
			} else if sum.Ops == 0 {
				t.Errorf("arm %s recorded 0 ops", tc.arm)
			}
			raw, err := os.ReadFile(readyPath)
			if err != nil {
				t.Fatalf("read ready file: %v", err)
			}
			var rec ReadyRecord
			if err := json.Unmarshal(raw, &rec); err != nil {
				t.Fatalf("unmarshal ready file: %v", err)
			}
			if rec.Arm != tc.arm || rec.Workers != 2 || rec.RequestedCores != "0-1" {
				t.Errorf("ready record = %+v, want arm=%s workers=2 cores=0-1", rec, tc.arm)
			}
		})
	}
}

func TestReadyAndCancelShutdown(t *testing.T) {
	readyPath := filepath.Join(t.TempDir(), "ready.json")
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	done := make(chan *Summary, 1)
	errCh := make(chan error, 1)
	go func() {
		sum, err := run(ctx, Config{
			Arm:       ArmCPU,
			Threads:   2,
			Duration:  0,
			ReadyFile: readyPath,
		})
		if err != nil {
			errCh <- err
			return
		}
		done <- sum
	}()

	deadline := time.Now().Add(5 * time.Second)
	for {
		if _, err := os.Stat(readyPath); err == nil {
			break
		}
		if time.Now().After(deadline) {
			cancel()
			t.Fatal("timed out waiting for ready file")
		}
		time.Sleep(5 * time.Millisecond)
	}
	time.Sleep(15 * time.Millisecond)
	cancel()

	select {
	case err := <-errCh:
		t.Fatalf("run returned error: %v", err)
	case sum := <-done:
		if sum.Ops == 0 {
			t.Errorf("expected >0 ops before cancel")
		}
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for clean shutdown")
	}
}

func TestUnknownArmRejected(t *testing.T) {
	if _, err := run(context.Background(), Config{Arm: "bogus"}); err == nil {
		t.Fatal("expected error for unknown arm")
	}
}
