package cudagraph_test

import (
	"context"
	"runtime"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudagraph"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudatest"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

// whileSource is an iteration of a device-side loop: produce records the
// iteration in trace and lets its dependent start; bump waits for it,
// counts the iteration and keeps the loop going while the count is below
// limit. NVRTC includes no device runtime header, so the source declares
// cudaGraphSetConditional unless CUDAGRAPH_DECLARED says the compiler
// does.
const whileSource = `
#ifndef CUDAGRAPH_DECLARED
extern "C" __device__ void cudaGraphSetConditional(unsigned long long handle, unsigned int value);
#endif
extern "C" __global__ void produce(int* trace, const int* n) {
    if (threadIdx.x == 0) trace[*n] = *n + 1;
    asm volatile("griddepcontrol.launch_dependents;");
}
extern "C" __global__ void bump(unsigned long long h, int* n, int limit) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if (threadIdx.x == 0) {
        int v = ++*n;
        cudaGraphSetConditional(h, v < limit ? 1u : 0u);
    }
}
`

// loadWhile compiles whileSource, with the declaration if the compiler
// takes it and else without, and returns its kernels.
func loadWhile(t *testing.T, dev *cuda.Device) (produce, bump *cuda.Kernel) {
	t.Helper()
	var compiled *nvrtcx.CompiledModule
	var err error
	for _, defines := range [][]string{nil, {"CUDAGRAPH_DECLARED"}} {
		compiled, err = nvrtcx.Compile(whileSource, nvrtcx.WithDeviceArch(dev), nvrtcx.WithNoCache(), nvrtcx.WithDefines(defines...))
		if err == nil {
			t.Logf("cudaGraphSetConditional compiled with defines %v", defines)
			break
		}
		t.Logf("compile with defines %v: %v", defines, err)
	}
	if err != nil {
		t.Fatal(err)
	}
	raw, err := compiled.Load(dev)
	if err != nil {
		t.Fatal(err)
	}
	mod, err := cuda.OwnModule(dev, raw)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { mod.Close() })
	if produce, err = mod.Function("produce"); err != nil {
		t.Fatal(err)
	}
	if bump, err = mod.Function("bump"); err != nil {
		t.Fatal(err)
	}
	return produce, bump
}

// TestWhileCounter runs a WHILE node whose body counts its runs, and
// checks that each launch of the graph runs it limit times: the handle's
// default, 1, is assigned at each launch.
func TestWhileCounter(t *testing.T) {
	testWhile(t, false)
}

// TestWhileProgrammaticBody is TestWhileCounter with the body's second
// kernel a programmatic dependent of its first. It reports whether the
// capture into the body kept the programmatic edge, and checks that the
// loop runs in order: each iteration's produce sees the count bump left.
func TestWhileProgrammaticBody(t *testing.T) {
	testWhile(t, true)
}

func testWhile(t *testing.T, programmatic bool) {
	dev := cudatest.Require(t, cudatest.MinCompute(9, 0))
	produce, bump := loadWhile(t, dev)
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	defer dev.WithContext(stream.Close)

	const limit = 37
	n, err := cudamem.Alloc[int32](dev, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.WithContext(n.Free)
	trace, err := cudamem.Alloc[int32](dev, limit+1)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.WithContext(trace.Free)

	g, err := cudagraph.New(dev)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Destroy()
	h, err := g.ConditionalHandle(1, true)
	if err != nil {
		t.Fatal(err)
	}
	_, body, err := g.AddWhile(h)
	if err != nil {
		t.Fatal(err)
	}
	produceArgs, err := cudalaunch.PackArgs(trace.Ptr(), n.Ptr())
	if err != nil {
		t.Fatal(err)
	}
	bumpArgs, err := cudalaunch.PackArgs(uint64(h), n.Ptr(), int32(limit))
	if err != nil {
		t.Fatal(err)
	}
	var launchErr error
	err = cudagraph.CaptureTo(stream, body, driver.StreamCaptureModeThreadLocal, func() {
		launchErr = stream.WithHandle(func(s driver.Stream) error {
			one := [3]uint32{1, 1, 1}
			if err := produce.Launch(one, [3]uint32{32, 1, 1}, 0, s, produceArgs); err != nil {
				return err
			}
			if !programmatic {
				return bump.Launch(one, [3]uint32{32, 1, 1}, 0, s, bumpArgs)
			}
			attrs := []driver.LaunchAttribute{cudalaunch.ProgrammaticStreamSerializationAttr(true)}
			var pin runtime.Pinner
			pin.Pin(&attrs[0])
			defer pin.Unpin()
			return bump.LaunchEx(&driver.LaunchConfig{
				GridDim: driver.Dim3{X: 1, Y: 1, Z: 1}, BlockDim: driver.Dim3{X: 32, Y: 1, Z: 1},
				HStream: s, Attrs: attrs,
			}, bumpArgs)
		})
	})
	if err != nil {
		t.Fatal(err)
	}
	if launchErr != nil {
		t.Fatal(launchErr)
	}
	edges, err := body.ProgrammaticEdges()
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("the body has %d programmatic edges", edges)
	if programmatic && edges == 0 {
		t.Log("the capture into a conditional body dropped the programmatic edge")
	}
	exec, err := g.Instantiate()
	if err != nil {
		t.Fatalf("instantiate (programmatic body %v): %v", programmatic, err)
	}
	defer exec.Destroy()

	for launch := range 2 {
		if err := n.MemsetAsync(0, stream); err != nil {
			t.Fatal(err)
		}
		if err := trace.MemsetAsync(0, stream); err != nil {
			t.Fatal(err)
		}
		if err := exec.Launch(stream); err != nil {
			t.Fatal(err)
		}
		if err := stream.Synchronize(context.Background()); err != nil {
			t.Fatal(err)
		}
		got := make([]int32, 1)
		if err := n.CopyToHost(got); err != nil {
			t.Fatal(err)
		}
		if got[0] != limit {
			t.Fatalf("launch %d: the body ran %d times, want %d", launch, got[0], limit)
		}
		seen := make([]int32, limit+1)
		if err := trace.CopyToHost(seen); err != nil {
			t.Fatal(err)
		}
		for i := range limit {
			if seen[i] != int32(i+1) {
				t.Fatalf("launch %d: iteration %d recorded %d, want %d", launch, i, seen[i], i+1)
			}
		}
		if seen[limit] != 0 {
			t.Fatalf("launch %d: an iteration ran past the limit", launch)
		}
	}
}
