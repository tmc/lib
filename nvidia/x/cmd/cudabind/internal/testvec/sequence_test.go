package testvec

import (
	"os"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
)

// Check a dependent pair of launches across a block boundary. Leave a guard
// element beyond the output and vary the scale to check that the comparison
// observes the second launch.
func TestCopyThenScale(t *testing.T) {
	if os.Getenv("CUDABIND_NATIVE") != "1" {
		t.Skip("set CUDABIND_NATIVE=1 under gpu-lock")
	}
	cudatest.EnsureLock(t)
	dev := cudatest.Require(t)
	t.Cleanup(func() {
		if err := dev.Close(); err != nil {
			t.Error(err)
		}
	})
	m, err := loadVecModule(dev)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := m.Close(); err != nil {
			t.Error(err)
		}
	})

	const n = 33
	const guard = -101
	reference := func(scale float32) []float32 {
		out := make([]float32, n+1)
		for i := range n {
			out[i] = float32(i) * scale
		}
		out[n] = guard
		return out
	}
	run := func(scale float32) []float32 {
		t.Helper()
		x, err := cuda.Alloc[float32](dev, n+1)
		if err != nil {
			t.Fatal(err)
		}
		defer func() {
			if err := x.Close(); err != nil {
				t.Error(err)
			}
		}()
		out := make([]float32, n+1)
		for i := range out {
			out[i] = guard
		}
		if err := x.CopyFromHost(out); err != nil {
			t.Fatal(err)
		}
		if err := m.setScale(scale); err != nil {
			t.Fatal(err)
		}
		stream := dev.DefaultStream()
		grid, block := [3]uint32{2, 1, 1}, [3]uint32{32, 1, 1}
		if err := m.boundedCopy(stream, grid, block, x, n); err != nil {
			t.Fatal(err)
		}
		if err := m.scaleAll(stream, grid, block, x, n); err != nil {
			t.Fatal(err)
		}
		if err := stream.Synchronize(t.Context()); err != nil {
			t.Fatal(err)
		}
		if err := x.CopyToHost(out); err != nil {
			t.Fatal(err)
		}
		return out
	}
	want := reference(3)
	if got := run(3); !slices.Equal(got, want) {
		t.Fatalf("copy then scale: got %v, want %v", got, want)
	}
	mutant := run(-2)
	if slices.Equal(mutant, want) {
		t.Fatal("changing scale did not change the output")
	}
	if want := reference(-2); !slices.Equal(mutant, want) {
		t.Fatalf("changed scale: got %v, want %v", mutant, want)
	}
}
