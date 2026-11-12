package cudasteprun_test

import (
	"bytes"
	"encoding/binary"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudasteprun"
	"github.com/tmc/lib/nvidia/x/cudatest"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

const physicalSource = `
extern "C" __global__ void add(unsigned int* buf, int n, unsigned int off) {
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n) buf[i] += off;
}
extern "C" __global__ void mul(unsigned int* buf, int n, unsigned int k) {
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n) buf[i] = buf[i] * k + 1;
}
extern "C" __global__ void inv(unsigned int* buf, int n, unsigned int unused) {
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n) buf[i] = ~buf[i];
}
`

// TestPhysicalStep runs a step of twelve small kernels on whatever CUDA device
// is present and logs the measurement and the repeatability verdicts. It is
// the package's hardware evidence; without a device it skips, which verifies
// nothing.
func TestPhysicalStep(t *testing.T) {
	dev := cudatest.Require(t)
	name, _ := dev.Name()
	major, minor, _ := dev.ComputeCapability()
	t.Logf("device: %s (compute capability %d.%d)", name, major, minor)

	compiled, err := nvrtcx.Compile(physicalSource, nvrtcx.WithDeviceArch(dev), nvrtcx.WithNoCache())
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
	defer mod.Close()
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	defer dev.WithContext(stream.Close)

	// One allocation: n elements of output followed by a tail no launch of
	// the step should write. An overrun stays inside the allocation.
	const (
		n     = 4096
		tail  = 64
		block = 256
	)
	mem, err := cudamem.Alloc[uint32](dev, n+tail)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.WithContext(mem.Free)
	seed := make([]uint32, n+tail)
	for i := range seed {
		seed[i] = uint32(i)*2654435761 + 12345
	}
	if err := mem.CopyFromHost(seed); err != nil {
		t.Fatal(err)
	}
	out := cudasteprun.Buffer{Name: "out", Ptr: mem.Ptr(), Bytes: n * 4}
	guard := cudasteprun.Buffer{Name: "tail", Ptr: mem.Ptr() + driver.DevicePtr(n*4), Bytes: tail * 4}

	launch := func(kernel string, elems int, arg uint32) cudasteprun.Launch {
		k, err := mod.Function(kernel)
		if err != nil {
			t.Fatal(err)
		}
		grid := uint32((elems + block - 1) / block)
		return cudasteprun.Launch{
			Class:    kernel,
			Launcher: cudalaunch.OwnedKernel(k).Grid(grid, 1, 1).Block(block, 1, 1),
			Args:     []any{mem.Ptr(), int32(elems), arg},
		}
	}
	build := func() cudasteprun.Step {
		step := cudasteprun.Step{Output: out}
		for i := 0; i < 12; i++ {
			if i%3 == 2 {
				step.Launches = append(step.Launches, launch("mul", n, uint32(2*i+3)))
			} else {
				step.Launches = append(step.Launches, launch("add", n, uint32(i+5)))
			}
		}
		return step
	}

	d, err := cudasteprun.NewDevice(dev, stream)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Close()
	plan, err := cudasteprun.NewPlan(d, build())
	if err != nil {
		t.Fatal(err)
	}
	defer plan.Close()

	// once restores the seed, runs the step one time in mode m and returns
	// the whole allocation.
	once := func(p *cudasteprun.Plan, m cudasteprun.Mode) []uint32 {
		t.Helper()
		if err := mem.CopyFromHost(seed); err != nil {
			t.Fatal(err)
		}
		if _, err := p.Measure(cudasteprun.Config{Modes: []cudasteprun.Mode{m}, Rounds: 1, Warmup: -1}); err != nil {
			t.Fatal(err)
		}
		got := make([]uint32, n+tail)
		if err := mem.CopyToHost(got); err != nil {
			t.Fatal(err)
		}
		return got
	}
	equal := func(a, b []uint32) bool {
		for i := range a {
			if a[i] != b[i] {
				return false
			}
		}
		return true
	}

	// Every mode must compute the same thing, or their times are not
	// times of the same work.
	want := once(plan, cudasteprun.Queued)
	if equal(want, seed) {
		t.Fatal("the step left the buffer unchanged")
	}
	for _, m := range []cudasteprun.Mode{cudasteprun.Read, cudasteprun.Graph, cudasteprun.GraphRead, cudasteprun.Events} {
		if got := once(plan, m); !equal(got, want) {
			t.Errorf("mode %v leaves different bytes than queued", m)
		}
	}

	// The supported way to vary an argument reaches the built graph.
	if err := plan.SetArgs(0, mem.Ptr(), int32(n), uint32(1000)); err != nil {
		t.Fatal(err)
	}
	updated := once(plan, cudasteprun.Queued)
	if equal(updated, want) {
		t.Error("SetArgs did not change the directly launched result")
	}
	if got := once(plan, cudasteprun.Graph); !equal(got, updated) {
		t.Error("after SetArgs the graph and the direct launches disagree: the graph replays stale arguments")
	} else {
		t.Logf("SetArgs on launch 0: graph replay and direct launch agree on the new result, which differs from the old")
	}

	if err := mem.CopyFromHost(seed); err != nil {
		t.Fatal(err)
	}
	rep, err := plan.Measure(cudasteprun.Config{Steps: 8, Rounds: 10})
	if err != nil {
		t.Fatal(err)
	}
	var b strings.Builder
	if err := rep.WriteText(&b); err != nil {
		t.Fatal(err)
	}
	t.Logf("measured on %s:\n%s", name, b.String())
	for _, m := range rep.Modes {
		if m.Samples != 20 || m.Device.Median <= 0 || m.Wall.Median <= 0 {
			t.Errorf("mode %v: %d samples, device median %v, wall median %v", m.Mode, m.Samples, m.Device.Median, m.Wall.Median)
		}
	}
	if p := rep.Mode(cudasteprun.Events).Partition; p == nil || p.Sum() != p.Span || len(p.Classes) != 2 {
		t.Errorf("events partition = %+v", p)
	}

	if err := mem.CopyFromHost(seed); err != nil {
		t.Fatal(err)
	}
	check := cudasteprun.Check{Outputs: []cudasteprun.Buffer{out}, Guards: []cudasteprun.Buffer{guard}, Steps: 2, Trials: 3}
	v, err := plan.Repeatable(check)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("repeatability of the step on %s: %v", name, v)
	if !v.Repeatable {
		t.Errorf("a step of deterministic kernels is not repeatable: %v", v)
	}
	got := make([]byte, out.Bytes)
	if err := d.Read(out, got); err != nil {
		t.Fatal(err)
	}
	want8 := make([]byte, 0, out.Bytes)
	for _, x := range seed[:n] {
		want8 = binary.LittleEndian.AppendUint32(want8, x)
	}
	if !bytes.Equal(got, want8) {
		t.Error("the check did not restore the output to its initial bytes")
	}

	// The same step with launch 7 running past the end of the output.
	bad := build()
	bad.Launches[7] = launch("inv", n+tail, 0)
	badPlan, err := cudasteprun.NewPlan(d, bad)
	if err != nil {
		t.Fatal(err)
	}
	defer badPlan.Close()
	check.Steps = 1
	v, err = badPlan.Repeatable(check)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("with launch 7 overrunning by %d bytes on %s: %v", tail*4, name, v)
	if v.Repeatable || v.Kind != cudasteprun.KindGuard || v.Index != 7 || v.Class != "inv" || v.Buffer != "tail" || v.Offset != 0 || v.Length != tail*4 {
		t.Errorf("overrun verdict = %v", v)
	}
	check.Guards = nil
	v, err = badPlan.Repeatable(check)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("the same overrun with no guard declared on %s: %v", name, v)
}
