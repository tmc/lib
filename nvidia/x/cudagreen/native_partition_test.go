package cudagreen

import (
	"errors"
	"runtime"
	"testing"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
)

// TestNativePartitionVerify checks, from the %smid the probe records, that
// work launched on a k-SM green context runs on at most k SMs. The negative
// control comes first: the same probe in the primary context, judged against
// the smallest partition, must be reported as escaped, or the probe cannot
// see an escape and every pass after it is vacuous. It runs only with
// CUDA_GREEN_NATIVE=1 and an inherited GPU lock.
func TestNativePartitionVerify(t *testing.T) {
	dev, arch, total, g := nativeDevice(t)
	plan, err := ComputePlan(arch, total, g, []Spec{
		{Role: RoleCompute, Fraction: 0.75},
		{Role: RoleDecode, Fraction: 0.25},
	})
	if err != nil {
		t.Fatal(err)
	}
	smallest := plan.Partitions[1].SMs

	t.Run("unbound", func(t *testing.T) {
		ctx, err := dev.PrimaryCtxRetain()
		if err != nil {
			t.Fatal(err)
		}
		defer dev.PrimaryCtxRelease()
		probe, err := NewSMProbe(ctx, probeGridPerSM*total)
		if err != nil {
			t.Fatal(err)
		}
		defer probe.Close()
		if err := probe.Launch(0); err != nil {
			t.Fatal(err)
		}
		smids, err := probe.Read()
		if err != nil {
			t.Fatal(err)
		}
		s, err := CheckSMSpread(smids, smallest)
		t.Logf("unbound: %d blocks on %d of %d SMs", s.Blocks, len(s.SMs), total)
		if !errors.Is(err, ErrPartitionEscaped) {
			t.Fatalf("negative control: unbound launch judged against %d SMs passed (%v); the probe cannot detect an escape", smallest, err)
		}
	})

	p, err := Open(dev, plan)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { p.Close() })
	for i, q := range plan.Partitions {
		t.Run("stream/"+q.Spec.Role.String(), func(t *testing.T) {
			s, err := p.Verify(i)
			t.Logf("%v: %d blocks on SMs %v, partition holds %d", q.Spec.Role, s.Blocks, s.SMs, q.SMs)
			if err != nil {
				t.Fatal(err)
			}
		})
	}

	// The paper's case: a graph whose kernel node was given a green context.
	// Each variant reports an escape as a failure; a failure here is a
	// finding about the driver, not about this test.
	ctx, err := driver.CtxFromGreenCtx(p.GreenCtx(1))
	if err != nil {
		t.Fatal(err)
	}
	primary, err := dev.PrimaryCtxRetain()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { dev.PrimaryCtxRelease() })
	t.Run("graph/captured", func(t *testing.T) {
		probe := newProbe(t, ctx, probeGridPerSM*total)
		s := p.Stream(1)
		if err := probe.Reset(); err != nil {
			t.Fatal(err)
		}
		if err := s.BeginCapture(driver.StreamCaptureModeRelaxed); err != nil {
			t.Fatal(err)
		}
		launchErr := probe.launch(s)
		graph, err := s.EndCapture()
		if launchErr != nil {
			t.Fatal(launchErr)
		}
		if err != nil {
			t.Fatal(err)
		}
		runGraph(t, probe, graph, ctx, s, smallest)
	})
	t.Run("graph/node-func", func(t *testing.T) {
		probe := newProbe(t, ctx, probeGridPerSM*total)
		graph := kernelNodeGraph(t, probe, driver.KernelNodeParams{Func: probe.Function()})
		runGraph(t, probe, graph, primary, 0, smallest)
	})
	t.Run("graph/node-ctx", func(t *testing.T) {
		probe := newProbe(t, ctx, probeGridPerSM*total)
		lib, err := driver.LibraryLoadData([]byte(SMProbePTX), nil, nil, 0, nil, nil, 0)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { lib.Close() })
		kern, err := lib.Kernel("smid_probe")
		if err != nil {
			t.Fatal(err)
		}
		graph := kernelNodeGraph(t, probe, driver.KernelNodeParams{Kern: kern, Ctx: ctx})
		runGraph(t, probe, graph, primary, 0, smallest)
	})
}

func newProbe(t *testing.T, ctx driver.Context, grid int) *SMProbe {
	t.Helper()
	probe, err := NewSMProbe(ctx, grid)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { probe.Close() })
	return probe
}

// kernelNodeGraph returns a graph of one probe kernel node with params'
// function, kernel and context.
func kernelNodeGraph(t *testing.T, probe *SMProbe, params driver.KernelNodeParams) driver.Graph {
	t.Helper()
	graph, err := driver.NewGraph(0)
	if err != nil {
		t.Fatal(err)
	}
	out, spin := probe.Out(), probe.SpinNs()
	args := []unsafe.Pointer{unsafe.Pointer(&out), unsafe.Pointer(&spin)}
	var pin runtime.Pinner
	pin.Pin(&out)
	pin.Pin(&spin)
	pin.Pin(&args[0])
	defer pin.Unpin()
	params.GridDim = driver.Dim3{X: uint32(probe.Grid()), Y: 1, Z: 1}
	params.BlockDim = driver.Dim3{X: uint32(probe.Block()), Y: 1, Z: 1}
	params.KernelParams = uintptr(unsafe.Pointer(&args[0]))
	if _, err := graph.AddKernelNode(nil, 0, &params); err != nil {
		graph.Destroy()
		t.Fatal(err)
	}
	return graph
}

// runGraph instantiates graph and launches it on s with launchCtx current,
// and checks that the probe it holds ran on at most limit SMs. The node
// variants launch from the primary context, so that only the node's own
// function or context can confine it.
func runGraph(t *testing.T, probe *SMProbe, graph driver.Graph, launchCtx driver.Context, s driver.Stream, limit int) {
	t.Helper()
	defer graph.Destroy()
	if err := probe.Reset(); err != nil {
		t.Fatal(err)
	}
	if err := launchCtx.SetCurrent(); err != nil {
		t.Fatal(err)
	}
	exec, err := graph.Instantiate(0)
	if err != nil {
		t.Fatal(err)
	}
	defer exec.Close()
	if err := exec.Launch(s); err != nil {
		t.Fatal(err)
	}
	if err := driver.CtxSynchronize(); err != nil {
		t.Fatal(err)
	}
	smids, err := probe.Read()
	if err != nil {
		t.Fatal(err)
	}
	spread, err := CheckSMSpread(smids, limit)
	t.Logf("%d blocks on SMs %v, partition holds %d", spread.Blocks, spread.SMs, limit)
	if err != nil {
		t.Errorf("graph node escaped its green context: %v", err)
	}
}
