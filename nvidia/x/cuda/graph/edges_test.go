package graph_test

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/cuda/graph"
)

// TestCaptureProgrammaticEdges checks that a stream capture records a
// programmatic edge exactly where a kernel launched with programmatic stream
// serialization follows another kernel, and an ordinary edge otherwise.
func TestCaptureProgrammaticEdges(t *testing.T) {
	dev := cudatest.Require(t)
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatal(err)
	}
	if major < 9 {
		t.Skipf("programmatic dependent launch needs compute capability 9.0; device is %d.%d", major, minor)
	}
	compiled, err := nvrtc.Compile(incrementKernel, nvrtc.WithDeviceArch(dev), nvrtc.WithNoCache())
	if err != nil {
		t.Fatal(err)
	}
	mod, err := compiled.Load(dev)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.WithContext(mod.Close)
	fn, err := mod.Function("increment")
	if err != nil {
		t.Fatal(err)
	}
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	defer dev.WithContext(stream.Close)
	const n = 128
	buf, err := cuda.Alloc[uint32](dev, n)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.WithContext(buf.Close)

	for _, tt := range []struct {
		name string
		pdl  []bool // per launch, in stream order
		want int
	}{
		{"none", []bool{false, false, false}, 0},
		{"first only", []bool{true, false, false}, 0},
		{"second", []bool{false, true, false}, 1},
		{"all", []bool{true, true, true}, 2},
	} {
		t.Run(tt.name, func(t *testing.T) {
			var launchErr error
			g, err := graph.Capture(stream, func() {
				for _, pdl := range tt.pdl {
					if launchErr != nil {
						return
					}
					launchErr = cuda.RawKernel(fn).Grid(1, 1, 1).Block(n, 1, 1).
						WithProgrammaticStreamSerialization(pdl).On(stream).Launch(buf, int32(n))
				}
			})
			if g != nil {
				defer g.Close()
			}
			if err != nil || launchErr != nil {
				t.Fatalf("capture: %v, %v", err, launchErr)
			}
			got, err := g.ProgrammaticEdges()
			if err != nil {
				t.Fatal(err)
			}
			if got != tt.want {
				t.Errorf("ProgrammaticEdges = %d, want %d", got, tt.want)
			}
		})
	}
}
