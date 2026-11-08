package cudaprofile

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudahostemu"
)

// twoPhase records phase 1 (via cudaprofile_end) and phase 2 (via
// cudaprofile_record) from every warp of every block.
const twoPhase = `
#include "cudaprofile.cuh"
__global__ void two_phase(unsigned char* prof, float* out) {
    unsigned long long t = cudaprofile_begin();
    float x = threadIdx.x;
    for (int i = 0; i < 1000; i++) x = x * 0.999f + 1.0f;
    cudaprofile_end(prof, 1, t);
    t = cudaprofile_now();
    out[blockIdx.x * blockDim.x + threadIdx.x] = x;
    unsigned long long t1 = cudaprofile_now();
    cudaprofile_record(prof, 2, t, t1);
}`

// runHostEmu runs twoPhase on blocks blocks of 64 threads under
// cudahostemu with a buffer for c, and decodes the result.
func runHostEmu(t *testing.T, c Config, blocks int, flags ...string) (*Trace, error) {
	t.Helper()
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "cudaprofile.cuh"), []byte(Header), 0o644); err != nil {
		t.Fatal(err)
	}
	buf, err := NewBuffer(c)
	if err != nil {
		t.Fatal(err)
	}
	out, err := cudahostemu.Run(context.Background(), dir, cudahostemu.Program{
		Source: twoPhase,
		Flags:  append([]string{"-I", dir}, flags...),
		Launch: fmt.Sprintf("eg_emu_launch(dim3(%d), dim3(64), 0, two_phase, prof, out)", blocks),
		Buffers: []cudahostemu.Buffer{
			{Name: "prof", CType: "unsigned char", Data: buf},
			{Name: "out", CType: "float", Data: make([]byte, blocks*64*4)},
		},
	})
	if errors.Is(err, cudahostemu.ErrNoCompiler) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	return Decode(out["prof"])
}

// TestHostEmu runs the header's own recording code on the host and
// decodes what it wrote: one event per warp per phase, all on SM 0.
func TestHostEmu(t *testing.T) {
	const blocks = 3
	tr, err := runHostEmu(t, Config{Rings: 2, Capacity: 64}, blocks)
	if err != nil {
		t.Fatal(err)
	}
	if got, want := len(tr.Events), blocks*2*2; got != want {
		t.Fatalf("%d events, want %d (blocks x warps x phases)", got, want)
	}
	seen := map[Event]bool{}
	for _, e := range tr.Events {
		if e.SM != 0 || e.Block >= blocks || e.Warp > 1 || e.ID < 1 || e.ID > 2 || e.End < e.Start {
			t.Errorf("bad event %+v", e)
		}
		seen[Event{Block: e.Block, Warp: e.Warp, ID: e.ID}] = true
	}
	if len(seen) != blocks*2*2 {
		t.Errorf("%d distinct (block, warp, id), want %d", len(seen), blocks*2*2)
	}
}

func TestHostEmuDrops(t *testing.T) {
	tr, err := runHostEmu(t, Config{Rings: 1, Capacity: 5}, 3)
	var de *DropError
	if !errors.As(err, &de) || de.Dropped != 12-5 || len(tr.Events) != 5 {
		t.Fatalf("Decode = %d events, %v; want 5 events and 7 dropped", len(tr.Events), err)
	}
}

// TestHostEmuDisabled checks that CUDAPROFILE_DISABLE records nothing.
func TestHostEmuDisabled(t *testing.T) {
	_, err := runHostEmu(t, Config{Rings: 1, Capacity: 64}, 3, "-DCUDAPROFILE_DISABLE")
	if !errors.Is(err, ErrNoEvents) {
		t.Fatalf("Decode error = %v, want ErrNoEvents", err)
	}
}

const iketKernelSource = `
#include "cudaprofile.cuh"
__global__ void iket_kernel(unsigned char* prof, float* out) {
    void* p = cudaprofile_block_filter(prof, 1, 0, 0);
    cudaprofile_mark(p, 10);

    cudaprofile_token tok = cudaprofile_sentinel_token(20);
    float acc = float(threadIdx.x);
    for (int iter = 0; iter < 3; iter++) {
        cudaprofile_range_end(p, tok);
        tok = cudaprofile_range_start(20);
        for (int k = 0; k < 200; k++) acc = acc * 0.999f + 1.0f;
    }
    cudaprofile_range_end(p, tok);

    cudaprofile_stack st;
    cudaprofile_stack_init(&st);
    cudaprofile_range_push(&st, 30);
    cudaprofile_range_push(&st, 31);
    for (int k = 0; k < 200; k++) acc = acc * 0.999f + 0.5f;
    cudaprofile_range_pop(p, &st);
    cudaprofile_range_pop(p, &st);

    out[blockIdx.x * blockDim.x + threadIdx.x] = acc;
}`

// TestHostEmuIKET verifies cudaprofile_block_filter, cudaprofile_mark,
// cudaprofile_sentinel_token, cudaprofile_range_start/end, and
// cudaprofile_range_push/pop under host emulation.
func TestHostEmuIKET(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "cudaprofile.cuh"), []byte(Header), 0o644); err != nil {
		t.Fatal(err)
	}
	buf, err := NewBuffer(Config{Rings: 2, Capacity: 64})
	if err != nil {
		t.Fatal(err)
	}
	const blocks = 3
	out, err := cudahostemu.Run(context.Background(), dir, cudahostemu.Program{
		Source: iketKernelSource,
		Flags:  []string{"-I", dir},
		Launch: fmt.Sprintf("eg_emu_launch(dim3(%d), dim3(64), 0, iket_kernel, prof, out)", blocks),
		Buffers: []cudahostemu.Buffer{
			{Name: "prof", CType: "unsigned char", Data: buf},
			{Name: "out", CType: "float", Data: make([]byte, blocks*64*4)},
		},
	})
	if errors.Is(err, cudahostemu.ErrNoCompiler) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	tr, err := Decode(out["prof"])
	if err != nil {
		t.Fatal(err)
	}
	// Only block 1 is enabled by cudaprofile_block_filter(prof, 1, 0, 0).
	// Block 1 has 2 warps (64 threads); each warp records:
	// - 1 marker (id 10)
	// - 3 token ranges (id 20; sentinel on iter 0 is a no-op)
	// - 2 stack ranges (id 31 inner, id 30 outer)
	// Total = 2 warps * 6 events = 12 events.
	if len(tr.Events) != 12 {
		t.Fatalf("len(Events) = %d, want 12", len(tr.Events))
	}
	counts := map[uint16]int{}
	markers := 0
	for _, ev := range tr.Events {
		if ev.Block != 1 {
			t.Errorf("recorded event from block %d, want only block 1", ev.Block)
		}
		counts[ev.ID]++
		if ev.IsMarker() {
			markers++
		}
	}
	if counts[10] != 2 || counts[20] != 6 || counts[30] != 2 || counts[31] != 2 || markers != 2 {
		t.Errorf("counts=%v markers=%d, want {10:2, 20:6, 30:2, 31:2} and 2 markers", counts, markers)
	}
}
