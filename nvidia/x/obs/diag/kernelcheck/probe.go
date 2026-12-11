package kernelcheck

import (
	"context"
	"fmt"
	"math"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	cudalock "github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/host/receipt"
)

// Probe guard values, as the shape-assumptions digest records them.
const (
	guardInputBits = receipt.ProbeInputGuardBits
	nanBits        = receipt.ProbeOutputGuardBits
)

// probeTimeout bounds one probe; a kernel that has not finished by then
// fails that probe.
const probeTimeout = 2 * time.Minute

type probeInput struct {
	Cubin  []byte                 `json:"cubin"`
	Kernel string                 `json:"kernel"`
	Launch receipt.LaunchContract `json:"launch"`
	N      int64                  `json:"n"`
	Seed   uint64                 `json:"seed"`
}

type probeOutput struct {
	Fail   bool   `json:"fail"`
	Detail string `json:"detail,omitempty"`
}

// guardElems is the length of the guard tails for a launch: at least one
// program's worth of elements, so a kernel that ignores the bound inside its
// last program reads guards and writes into the out tail.
func guardElems(lc receipt.LaunchContract) int {
	return max(receipt.ProbeGuardMinElems, lc.Grid.ElemsPerProgram)
}

// CheckProbes runs bit-exact device parity of cubin at every n in probes,
// each in its own child process under the inherited gpu-lock lease, and
// returns the probes it failed, in order. A probe fails when an output
// element differs from the reference, when the kernel writes past out[n-1],
// or when the launch faults or times out. Inputs are generated from seed as
// for [CheckDeviceParity].
//
// The caller's executable must call [RunChild] at startup.
func CheckProbes(ctx context.Context, cubin []byte, kernel string, launch receipt.LaunchContract, probes []int64, seed uint64) ([]int64, error) {
	failing := []int64{}
	for _, n := range probes {
		pctx, cancel := context.WithTimeout(ctx, probeTimeout)
		resp, err := callChild(pctx, childRequest{Op: "probe", Probe: &probeInput{
			Cubin: cubin, Kernel: kernel, Launch: launch, N: n, Seed: seed,
		}})
		timedOut := pctx.Err() != nil && ctx.Err() == nil
		cancel()
		switch {
		case timedOut:
			failing = append(failing, n)
		case err != nil:
			return nil, fmt.Errorf("probe n=%d: %w", n, err)
		case resp.Probe == nil:
			return nil, fmt.Errorf("probe n=%d: no result", n)
		case resp.Probe.Fail:
			failing = append(failing, n)
		}
	}
	return failing, nil
}

// runProbe is the child side of [CheckProbes]: one launch at in.N with
// guarded buffers. A setup failure is an error; a wrong, out-of-bounds or
// faulting kernel is a failed probe.
func runProbe(ctx context.Context, in probeInput) (*probeOutput, error) {
	if in.N <= 0 {
		return nil, fmt.Errorf("probe n=%d must be positive", in.N)
	}
	if err := in.Launch.Validate(); err != nil {
		return nil, fmt.Errorf("launch contract: %w", err)
	}
	if in.Launch.ParamOffset%4 != 0 {
		return nil, fmt.Errorf("param_offset %d is not a multiple of 4B", in.Launch.ParamOffset)
	}
	grid, err := in.Launch.Grid.GridDims(in.N)
	if err != nil {
		return nil, err
	}
	params, err := readKernelParamABI(in.Cubin, in.Kernel)
	if err != nil {
		return nil, err
	}
	dev, _, closeDev, err := openLockedDevice(ctx, cudalock.WithLabel("kernelcheck-probe"))
	if err != nil {
		return nil, err
	}
	defer closeDev()

	n, g := int(in.N), guardElems(in.Launch)
	off := in.Launch.ParamOffset / 4
	hostA, hostB := GenerateVectorAddInputs(in.N, in.Seed)
	guard := math.Float32frombits(guardInputBits)
	a := make([]float32, off+n+g)
	copy(a[off:], hostA)
	b := make([]float32, n+g)
	copy(b, hostB)
	for i := range g {
		a[off+n+i], b[n+i] = guard, guard
	}
	nanFill := make([]float32, n+g)
	for i := range nanFill {
		nanFill[i] = math.Float32frombits(nanBits)
	}

	da, err := cuda.Alloc[float32](dev, len(a))
	defer func() { _ = da.Close() }()
	if err != nil {
		return nil, err
	}
	db, err := cuda.Alloc[float32](dev, len(b))
	defer func() { _ = db.Close() }()
	if err != nil {
		return nil, err
	}
	dout, err := cuda.Alloc[float32](dev, len(nanFill))
	defer func() { _ = dout.Close() }()
	if err != nil {
		return nil, err
	}
	scratch, err := allocScratch(dev)
	defer func() { _ = scratch.Close() }()
	if err != nil {
		return nil, err
	}
	for _, c := range []struct {
		d cuda.Slice[float32]
		h []float32
	}{{da, a}, {db, b}, {dout, nanFill}} {
		if err := c.d.CopyFromHost(c.h); err != nil {
			return nil, err
		}
	}
	mod, err := cuda.LoadModule(dev, in.Cubin)
	if err != nil {
		return nil, err
	}
	defer func() { _ = mod.Close() }()
	fn, err := mod.Function(in.Kernel)
	if err != nil {
		return nil, err
	}
	stream, err := dev.NewStream()
	if err != nil {
		return nil, err
	}
	defer func() { _ = stream.Close() }()

	aPtr := driver.DevicePtr(uintptr(da.Ptr()) + uintptr(in.Launch.ParamOffset))
	args, err := buildVectorAddArgs(params, aPtr, db, dout, in.N, scratch)
	if err != nil {
		return nil, err
	}
	if err := dev.WithContext(func() error {
		return cuda.RawKernel(fn.Raw()).
			Grid(grid[0], grid[1], grid[2]).
			Block(in.Launch.Block[0], in.Launch.Block[1], in.Launch.Block[2]).
			SharedMem(in.Launch.SharedMemBytes).
			On(stream).
			Launch(args...)
	}); err != nil {
		return &probeOutput{Fail: true, Detail: fmt.Sprintf("launch: %v", err)}, nil
	}
	if err := stream.Synchronize(ctx); err != nil {
		return &probeOutput{Fail: true, Detail: fmt.Sprintf("kernel: %v", err)}, nil
	}
	got := make([]float32, len(nanFill))
	if err := dout.CopyToHost(got); err != nil {
		return &probeOutput{Fail: true, Detail: fmt.Sprintf("read out: %v", err)}, nil
	}
	if m, _, _, detail := compareFloat32Sums(got[:n], hostA, hostB); m > 0 {
		return &probeOutput{Fail: true, Detail: detail}, nil
	}
	for i, v := range got[n:] {
		if math.Float32bits(v) != nanBits {
			return &probeOutput{Fail: true, Detail: fmt.Sprintf("wrote out[%d] past n=%d", n+i, n)}, nil
		}
	}
	return &probeOutput{}, nil
}
