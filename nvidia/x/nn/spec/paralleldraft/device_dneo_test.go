package paralleldraft

import (
	"errors"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// hostDNeo is a DeviceDNeo with no device memory, enough to reach the
// argument checks that must run before any slicing or launch.
func hostDNeo() *DeviceDNeo {
	return &DeviceDNeo{
		Config:  DNeoConfig{Hidden: 4, TargetLayers: []int{0, 2, 3}},
		ctx:     &DeviceContext{Capacity: 8},
		maxRows: 2,
	}
}

func TestDeviceDNeoStageShape(t *testing.T) {
	// 3 layers of stride 2 rows of width 4: reading rows [first, first+rows)
	// needs ((3-1)·2 + first + rows)·4 values.
	tests := []struct {
		name                        string
		n, first, rows, stride, pos int
		ok                          bool
	}{
		{"empty tap", 0, 1, 1, 2, 0, false},
		{"empty tap at row 0", 0, 0, 1, 2, 0, false},
		{"truncated tap", 4, 1, 1, 2, 0, false},
		{"one value short", 23, 1, 1, 2, 0, false},
		{"row offset past stride", 24, 2, 1, 2, 0, false},
		{"row offset past maxRows", 40, 3, 1, 4, 0, false},
		{"rows past maxRows", 40, 0, 3, 4, 0, false},
		{"no rows", 24, 0, 0, 2, 0, false},
		{"negative row", 24, -1, 1, 2, 0, false},
		{"negative position", 24, 0, 1, 2, -1, false},
		{"zero stride", 24, 0, 1, 0, 0, false},
		{"exact extent", 24, 1, 1, 2, 0, true},
		{"two rows", 24, 0, 2, 2, 5, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			d := hostDNeo()
			err := d.checkStage(tt.n, tt.first, tt.rows, tt.stride, tt.pos)
			if tt.ok {
				if err != nil {
					t.Fatalf("checkStage = %v, want nil", err)
				}
				return
			}
			if !errors.Is(err, errShape) {
				t.Fatalf("checkStage = %v, want a shape error", err)
			}
			if tt.n == 0 {
				// The repro: an empty tap must fail in Stage, not panic.
				if err := d.Stage(cuda.Slice[uint16]{}, tt.first, tt.rows, tt.stride, tt.pos); !errors.Is(err, errShape) {
					t.Fatalf("Stage = %v, want a shape error", err)
				}
			}
			if d.staged != 0 {
				t.Fatalf("staged = %d after a rejected Stage, want 0", d.staged)
			}
		})
	}
}

func TestDeviceDNeoCommitStaged(t *testing.T) {
	tests := []struct {
		name            string
		prefix          int
		staged, at      int
		committed, rows int
		shape, ok       bool
	}{
		{"nothing staged", 0, 0, 0, 1, 1, false, false},
		{"more rows than staged", 0, 1, 0, 1, 2, false, false},
		{"staged at a stale position", 3, 2, 1, 1, 2, false, false},
		{"staged past the prefix", 3, 2, 4, 1, 2, false, false},
		{"committed past rows", 0, 2, 0, 3, 2, true, false},
		{"rows past maxRows", 0, 2, 0, 1, 3, true, false},
		{"past capacity", 7, 2, 7, 1, 2, true, false},
		{"no rows", 0, 2, 0, 0, 0, true, false},
		{"all staged", 3, 2, 3, 1, 2, false, true},
		{"prefix of staged", 0, 2, 0, 1, 1, false, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			d := hostDNeo()
			d.ctx.Prefix, d.staged, d.stagedPos = tt.prefix, tt.staged, tt.at
			err := d.checkCommit(tt.committed, tt.rows)
			switch {
			case tt.ok && err != nil:
				t.Fatalf("checkCommit = %v, want nil", err)
			case !tt.ok && err == nil:
				t.Fatal("checkCommit = nil, want an error")
			case tt.shape && !errors.Is(err, errShape):
				t.Fatalf("checkCommit = %v, want a shape error", err)
			}
			if !tt.ok {
				if err := d.Commit(tt.committed, tt.rows); err == nil {
					t.Fatal("Commit = nil, want an error")
				}
				if d.ctx.Prefix != tt.prefix || d.ctx.Memory != 0 {
					t.Fatalf("rejected Commit moved the context to %d+%d", d.ctx.Prefix, d.ctx.Memory)
				}
			}
		})
	}
}

func TestDeviceDNeoResetDropsStaged(t *testing.T) {
	d := hostDNeo()
	d.staged, d.stagedPos = 2, 0
	d.Reset()
	if err := d.Commit(1, 1); err == nil {
		t.Fatal("Commit after Reset = nil, want an error")
	}
}

// TestModuleShapeBeforeSlice checks that entry points which slice their
// arguments report a shape error for short arguments instead of panicking.
// None of them reaches a launch, so a zero Module suffices.
func TestModuleShapeBeforeSlice(t *testing.T) {
	var (
		m     Module
		empty cuda.Slice[float32]
	)
	tests := []struct {
		name string
		f    func() error
	}{
		{"gemm short x", func() error { return m.gemm(nil, cuda.Slice[uint16]{}, empty, empty, 1, 8, 8) }},
		{"gemm zero width", func() error { return m.gemm(nil, cuda.Slice[uint16]{}, empty, empty, 1, 0, 8) }},
		{"mofa bf16 empty", func() error { return m.MoFABF16(nil, cuda.Slice[uint16]{}, empty, empty, 1, 2, 4) }},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if err := tt.f(); !errors.Is(err, errShape) {
				t.Fatalf("got %v, want a shape error", err)
			}
		})
	}
}
