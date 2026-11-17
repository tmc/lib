package obsprobe_test

import (
	"context"
	"encoding/binary"
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprobe"
	"io"
	"os"
	"time"
)

func ExampleTargets() {
	for _, target := range obsprobe.Targets() {
		fmt.Println(target.Library, target.Symbol)
	}
	// Output:
	// libcuda.so.1 cuLaunchKernel
	// libcuda.so.1 cuMemAlloc_v2
	// libcuda.so.1 cuMemFree_v2
	// libcudart.so cudaLaunchKernel
	// libcudart.so cudaMalloc
	// libcudart.so cudaFree
	// libcuda.so.1 cuMemcpyHtoD_v2
	// libcuda.so.1 cuMemcpyDtoH_v2
	// libcuda.so.1 cuMemcpyDtoD_v2
	// libcuda.so.1 cuMemcpyHtoDAsync_v2
	// libcuda.so.1 cuMemcpyDtoHAsync_v2
	// libcuda.so.1 cuMemcpyDtoDAsync_v2
	// libcuda.so.1 cuCtxSynchronize
	// libcuda.so.1 cuStreamSynchronize
	// libcuda.so.1 cuGraphLaunch
	// libcudart.so cudaMemcpy
	// libcudart.so cudaMemcpyAsync
	// libcudart.so cudaDeviceSynchronize
	// libcudart.so cudaStreamSynchronize
	// libcudart.so cudaGraphLaunch
	// libcuda.so.1 cuMemAllocAsync
	// libcuda.so.1 cuMemFreeAsync
	// libcuda.so.1 cuCtxCreate_v2
	// libcuda.so.1 cuCtxGetCurrent
	// libcuda.so.1 cuCtxSetCurrent
	// libcuda.so.1 cuCtxDestroy_v2
	// libcuda.so.1 cuStreamCreate
	// libcuda.so.1 cuStreamDestroy_v2
	// libcudart.so cudaMallocAsync
	// libcudart.so cudaFreeAsync
	// libcudart.so cudaStreamCreate
	// libcudart.so cudaStreamDestroy
}

type exampleResolver struct{}

func (exampleResolver) Resolve(_ context.Context, target obsprobe.Target) (obsprobe.Resolution, error) {
	// A real collector resolves the ELF symbol; this is a synthetic receipt.
	return obsprobe.Resolution{Target: target, BuildID: "synthetic", Offset: 64, FileSize: 128, Function: true}, nil
}

func ExampleResolve() {
	r, err := obsprobe.Resolve(context.Background(), exampleResolver{}, obsprobe.Target{Library: "fixture.so", Symbol: "cuLaunchKernel"})
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(r.Target.Symbol, r.BuildID, r.Offset)
	// Output: cuLaunchKernel synthetic 64
}

func ExampleDemangler_Batch() {
	// This deliberately unavailable tool illustrates the offline fallback.
	d, err := obsprobe.NewDemangler(os.DevNull+"/cu++filt", 4)
	if err != nil {
		fmt.Println(err)
		return
	}
	names, receipt, err := d.Batch(context.Background(), []string{"_Z1fv"})
	fmt.Println(names[0].Display, names[0].Demangled, receipt.Failure != "", err != nil)
	// Output: _Z1fv false true true
}

func ExampleEvent_Record() {
	e := obsprobe.Event{Identity: obsprobe.ProbeIdentity{Provenance: "synthetic", Symbol: "cuLaunchKernel"}, Timestamp: 123}
	r, err := e.Record(time.Unix(1, 0))
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(r.TimestampNs, r.Labels["probe.timestamp_ns"], r.Labels["duration_status"])
	// Output: 1000000000 123 unavailable
}

func ExampleCompareCounts() {
	p := obsprobe.Process{PID: 42, Generation: 123}
	a := obsprobe.Count{Process: p, Interval: "fixture-1", Source: "uprobe", Value: 4}
	b := obsprobe.Count{Process: p, Interval: "fixture-1", Source: "application", Value: 5}
	c, err := obsprobe.CompareCounts(a, b)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(c.Probe.Value, c.Independent.Value, c.Missing)
	// Output: 4 5 1
}

// exampleSource stands in for a collector replaying a completed capture.
type exampleSource struct{ records []obsprobe.ProbeCapture }

func (s *exampleSource) Next(ctx context.Context) (obsprobe.ProbeCapture, error) {
	if err := ctx.Err(); err != nil {
		return obsprobe.ProbeCapture{}, err
	}
	if len(s.records) == 0 {
		return obsprobe.ProbeCapture{}, io.EOF
	}
	c := s.records[0]
	s.records = s.records[1:]
	return c, nil
}

func ExampleTrack() {
	c := obsprobe.ProbeCapture{Identity: obsprobe.ProbeIdentity{
		Process: obsprobe.Process{PID: 42, Generation: 123}, AddressSpace: 1,
		Library: "fixture.so", BuildID: "synthetic", Version: "fixture-v1",
		Symbol: "cudaMalloc", ABI: "linux-amd64-sysv-v1",
	}}
	binary.LittleEndian.PutUint16(c.Data[:], 1)
	binary.LittleEndian.PutUint16(c.Data[2:], 7)
	binary.LittleEndian.PutUint64(c.Data[8:], 1)
	binary.LittleEndian.PutUint64(c.Data[40:], 64)
	binary.LittleEndian.PutUint64(c.Data[120:], 0x8000)
	t, err := obsprobe.NewTracker(c.Identity.Process, 100)
	if err != nil {
		fmt.Println(err)
		return
	}
	if err := obsprobe.Track(context.Background(), &exampleSource{[]obsprobe.ProbeCapture{c}}, t); err != nil {
		fmt.Println(err)
		return
	}
	unmatched, incomplete := t.Report()
	fmt.Println("unmatched at exit:", len(unmatched), "incomplete:", incomplete)
	// Output: unmatched at exit: 1 incomplete: false
}

func ExampleTracker_Observe() {
	p := obsprobe.Process{PID: 42, Generation: 123}
	t, err := obsprobe.NewTracker(p, 100)
	if err != nil {
		fmt.Println(err)
		return
	}
	e := obsprobe.Event{
		Identity: obsprobe.ProbeIdentity{Process: p, AddressSpace: 1, Symbol: "cudaMalloc"},
		Sequence: 1, Decoded: true, ReturnKnown: true, Address: 0x8000, Bytes: 64,
	}
	if err := t.Observe(e); err != nil {
		fmt.Println(err)
		return
	}
	a, incomplete := t.Report()
	fmt.Println(a[0].Bytes, incomplete)
	// Output: 64 false
}

func ExampleDecodeProbe() {
	c := obsprobe.ProbeCapture{Identity: obsprobe.ProbeIdentity{
		Process: obsprobe.Process{PID: 42, Generation: 123},
		Library: "fixture.so", BuildID: "synthetic", Version: "fixture-v1",
		Symbol: "cuLaunchKernel", ABI: "linux-amd64-sysv-v1",
	}}
	binary.LittleEndian.PutUint16(c.Data[:], 1)
	binary.LittleEndian.PutUint16(c.Data[2:], 1)
	binary.LittleEndian.PutUint64(c.Data[8:], 1)
	for i, arg := range []uint64{0x100, 2, 3, 4, 32, 1, 1} {
		binary.LittleEndian.PutUint64(c.Data[32+8*i:], arg)
	}
	e, err := obsprobe.DecodeProbe(c)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(e.Launch.Grid, e.Launch.Block, e.ReturnKnown)
	// Output: [2 3 4] [32 1 1] false
}

func ExampleNewTracker() {
	t, err := obsprobe.NewTracker(obsprobe.Process{PID: 42, Generation: 123}, 100)
	if err != nil {
		fmt.Println(err)
		return
	}
	t.Gap()
	t.Exit()
	unmatched, incomplete := t.Report()
	fmt.Println(len(unmatched), incomplete)
	// Output: 0 true
}
