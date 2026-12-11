package shapesweepcmd

import (
	"context"
	"encoding/binary"
	"math"
	"os"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudatool"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/host/timing"
	"github.com/tmc/lib/nvidia/x/ir/rank"
)

// nativeEnv opens TestSweepNative. Run it under gpu-lock.
const nativeEnv = "SHAPESWEEP_NATIVE"

// hashSource hashes every element of x into y. Each block covers
// BLOCK*ITEMS consecutive elements. Every shape computes each element
// with the same integer expression, so the outputs are bit-identical
// across the space and equal to hashWord on the host.
//
// plant flips one bit of the last element. spin runs a loop whose result
// is multiplied by zero, which the test always passes as 0: the output
// does not depend on spin, but the compiler cannot know that and keeps
// the loop. Both are launch arguments, so every value of them runs the
// same compiled code.
const hashSource = `#define BLOCK 128
#define ITEMS 1

extern "C" ` + nvrtc.KernelAttr + ` void __launch_bounds__(BLOCK)
knob_hash(const unsigned *__restrict__ x, unsigned *__restrict__ y, int n, unsigned plant, unsigned spin, unsigned zero) {
	long base = (long)blockIdx.x * BLOCK * ITEMS;
	for (int it = 0; it < ITEMS; ++it) {
		long i = base + (long)it * BLOCK + threadIdx.x;
		if (i >= n)
			return;
		unsigned v = x[i];
		v ^= v >> 16;
		v *= 0x7feb352du;
		v ^= v >> 15;
		v *= 0x846ca68bu;
		v ^= v >> 16;
		if (plant && i == n - 1)
			v ^= 1u;
		unsigned acc = v;
		for (unsigned s = 0; s < spin; ++s)
			acc = acc * 1664525u + 1013904223u;
		y[i] = v + acc * zero;
	}
}
`

// hashWord is hashSource's expression for one element.
func hashWord(v uint32) uint32 {
	v ^= v >> 16
	v *= 0x7feb352d
	v ^= v >> 15
	v *= 0x846ca68b
	v ^= v >> 16
	return v
}

// hashSpin is the spin count of the slow shapes: enough extra work per
// element that the launch is several times slower than the default's.
const hashSpin = "256"

func hashFixture() *fixture {
	const n = 1 << 20
	x, y := make([]byte, 4*n), make([]byte, 4*n)
	for i := range n {
		v := uint32(i)*2654435761 + 12345
		binary.LittleEndian.PutUint32(x[4*i:], v)
		binary.LittleEndian.PutUint32(y[4*i:], hashWord(v))
	}
	n32, zero := int32(n), uint32(0)
	return &fixture{
		spec: spec{
			Source: "hash.cu",
			Entry:  "knob_hash",
			Knobs: []knobSpec{
				{Name: "block", Define: "BLOCK", Default: "128", Values: []string{"128", "256"}},
				{Name: "items", Define: "ITEMS", Default: "1", Values: []string{"1", "2"}},
				{Name: "plant", Default: "0", Values: []string{"0", "1"}},
				{Name: "spin", Default: "0", Values: []string{"0", hashSpin}},
			},
			Launch: launchSpec{Block: "block", Grid: gridSpec{Elements: n, PerBlock: []string{"block", "items"}}},
			Args: []argSpec{
				{Buffer: "x"},
				{Output: "y"},
				{Int32: &n32},
				{Knob: "plant", Type: "uint32"},
				{Knob: "spin", Type: "uint32"},
				{Uint32: &zero},
			},
			Buffers: map[string]bufferSpec{"x": {File: "x.bin"}},
			Outputs: map[string]outputSpec{"y": {Bytes: 4 * n, Reference: "y.ref.bin"}},
		},
		files: map[string][]byte{"hash.cu": []byte(hashSource), "x.bin": x, "y.ref.bin": y},
	}
}

// TestHashFixture checks the native fixture's spec on any host: its
// anchors hold and its space is the one TestSweepNative expects.
func TestHashFixture(t *testing.T) {
	fx := hashFixture()
	s := fx.read(t)
	space, _, def, err := s.space()
	if err != nil {
		t.Fatal(err)
	}
	configs, err := space.Configs(64)
	if err != nil || len(configs) != 16 {
		t.Fatalf("Configs = %d configurations, %v; want 16", len(configs), err)
	}
	if got, want := def.Key(), "block=128,items=1,plant=0,spin=0"; got != want {
		t.Errorf("default %s, want %s", got, want)
	}
	block, grid, err := s.shape(rank.Config{"block": "256", "items": "2", "plant": "0", "spin": "0"})
	if err != nil || block != 256 || grid != 1<<11 {
		t.Errorf("shape = %d, %d, %v; want 256, %d", block, grid, err, 1<<11)
	}
}

// TestSweepNative sweeps the hash kernel on the GPU. It asserts that the
// machinery ran: the default reproduces the host reference, a shape with
// a flipped bit is refused before it is timed, a slow shape is timed and
// does not win, and any winner is a Faster verdict beyond the A/A floor.
// It asserts nothing about which shape wins; that is a fact about the
// device.
func TestSweepNative(t *testing.T) {
	if os.Getenv(nativeEnv) != "1" {
		t.Skip(nativeEnv + "=1 not set")
	}
	h, err := lock.Ensure(t.Context(), lock.WithLabel(t.Name()))
	if err != nil {
		t.Fatalf("acquire gpu lock: %v", err)
	}
	t.Cleanup(func() {
		if err := h.Close(); err != nil {
			t.Errorf("release gpu lock: %v", err)
		}
	})
	nvcc, err := cudatool.LookTool("nvcc", os.Getenv("NVCC"))
	if err != nil {
		t.Fatal(err)
	}
	s := hashFixture().read(t)
	eval, err := newCUDAEval(s, 0, nvcc, 5)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := eval.Close(); err != nil {
			t.Error(err)
		}
	})
	s.Arch = eval.arch

	rep, err := sweep(context.Background(), s, eval, options{})
	if err != nil {
		t.Fatalf("sweep: %v", err) // includes a default that misses the host reference
	}
	var text strings.Builder
	if err := rep.writeText(&text); err != nil {
		t.Fatal(err)
	}
	t.Logf("report:\n%s", text.String())

	if len(rep.Shapes) != 15 {
		t.Errorf("%d shapes reported, want 15", len(rep.Shapes))
	}
	slowTimed := 0
	for _, sh := range rep.Shapes {
		c, err := rank.ParseConfig(sh.Shape)
		if err != nil {
			t.Fatal(err)
		}
		switch {
		case c["plant"] == "1":
			if sh.Stage != rank.StageOutput {
				t.Errorf("%s: a shape with a flipped bit reached stage %s (%s)", sh.Shape, sh.Stage, sh.Error)
			}
		case c["spin"] != "0":
			if sh.Shape == rep.Winner {
				t.Errorf("%s: the slow shape won", sh.Shape)
			}
			if sh.Stage == rank.StageScreen || sh.Confirm != nil && sh.Confirm.Outcome == timing.Slower {
				slowTimed++
			}
		}
		if sh.Shape != rep.Winner {
			continue
		}
		if sh.Confirm == nil || sh.Confirm.Outcome != timing.Faster || !(math.Abs(sh.Confirm.Delta) > sh.Confirm.Floor) {
			t.Errorf("%s won with confirmation %+v", sh.Shape, sh.Confirm)
		}
	}
	if slowTimed == 0 {
		t.Error("no slow shape was timed: the slow control did not run")
	}
}
