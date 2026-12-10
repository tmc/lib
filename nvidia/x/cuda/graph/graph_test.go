package graph_test

import (
	"errors"
	"reflect"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/cuda/graph"
)

const incrementKernel = `
extern "C" __global__ void increment(unsigned int *p, int n) {
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n) p[i]++;
}
`

func TestGraphCapture(t *testing.T) {
	dev := cudatest.Require(t)
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatalf("NewStream failed: %v", err)
	}
	defer stream.Close()

	g, err := graph.Capture(stream, func() {
		// Captured operations on stream
	})
	if err != nil {
		t.Fatalf("Capture failed: %v", err)
	}
	defer g.Close()

	exec, err := g.Instantiate()
	if err != nil {
		t.Fatalf("Instantiate failed: %v", err)
	}
	defer exec.Close()

	if err := exec.Launch(stream); err != nil {
		t.Fatalf("Launch failed: %v", err)
	}

	if err := stream.Synchronize(nil); err != nil {
		t.Fatalf("Synchronize failed: %v", err)
	}
}

func TestGraphReplayOutputAndLifetime(t *testing.T) {
	dev := cudatest.Require(t)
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

	const n = 257
	direct, err := cuda.Alloc[uint32](dev, n)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.WithContext(direct.Close)
	replayed, err := cuda.Alloc[uint32](dev, n)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.WithContext(replayed.Close)
	zero := make([]uint32, n)
	if err := direct.CopyFromHost(zero); err != nil {
		t.Fatal(err)
	}
	if err := replayed.CopyFromHost(zero); err != nil {
		t.Fatal(err)
	}

	launch := func(dst cuda.Slice[uint32]) error {
		return cuda.RawKernel(fn).Grid((n+127)/128, 1, 1).Block(128, 1, 1).On(stream).Launch(dst, int32(n))
	}
	var captureErr error
	graph, err := graph.Capture(stream, func() { captureErr = launch(replayed) })
	if err != nil {
		t.Fatal(err)
	}
	if captureErr != nil {
		graph.Close()
		t.Fatalf("captured launch: %v", captureErr)
	}
	exec, err := graph.Instantiate()
	if err != nil {
		graph.Close()
		t.Fatal(err)
	}
	// An instantiated graph owns its executable topology independently of the
	// source graph. Destroy it before replay to exercise that lifetime.
	if err := graph.Close(); err != nil {
		exec.Close()
		t.Fatal(err)
	}
	defer exec.Close()

	for range 3 {
		if err := launch(direct); err != nil {
			t.Fatal(err)
		}
		if err := exec.Launch(stream); err != nil {
			t.Fatal(err)
		}
	}
	if err := stream.Synchronize(t.Context()); err != nil {
		t.Fatal(err)
	}
	want := make([]uint32, n)
	for i := range want {
		want[i] = 3
	}
	gotDirect := make([]uint32, n)
	gotReplay := make([]uint32, n)
	if err := dev.WithContext(func() error {
		if err := direct.CopyToHost(gotDirect); err != nil {
			return err
		}
		return replayed.CopyToHost(gotReplay)
	}); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(gotDirect, want) || !reflect.DeepEqual(gotReplay, gotDirect) {
		t.Fatalf("output mismatch: direct=%v replay=%v want=%v", gotDirect[:8], gotReplay[:8], want[:8])
	}
}

func TestBucketManager(t *testing.T) {
	bm := graph.NewBucketManager([]int{128, 256, 512, 1024}, func(s *cuda.Stream, dim int) (*graph.Graph, error) {
		return graph.New()
	})
	defer bm.Close()

	if bm == nil {
		t.Fatal("expected non-nil bucket manager")
	}
}

func TestBucketManagerRejectsInvalidConfiguration(t *testing.T) {
	tests := []struct {
		name    string
		manager *graph.BucketManager
		dim     int
		want    string
	}{
		{"nil manager", nil, 1, "nil bucket manager"},
		{"no buckets", graph.NewBucketManager(nil, func(*cuda.Stream, int) (*graph.Graph, error) { return nil, nil }), 1, "no buckets configured"},
		{"nil builder", graph.NewBucketManager([]int{1}, nil), 1, "nil bucket builder"},
		{"zero bucket", graph.NewBucketManager([]int{0}, func(*cuda.Stream, int) (*graph.Graph, error) { return nil, nil }), 1, "invalid bucket 0"},
		{"duplicate bucket", graph.NewBucketManager([]int{2, 1, 2}, func(*cuda.Stream, int) (*graph.Graph, error) { return nil, nil }), 1, "duplicate bucket 2"},
		{"zero dimension", graph.NewBucketManager([]int{1}, func(*cuda.Stream, int) (*graph.Graph, error) { return nil, nil }), 0, "invalid dimension 0"},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			_, _, err := test.manager.GetExec(nil, test.dim)
			if err == nil || !strings.Contains(err.Error(), test.want) {
				t.Fatalf("GetExec error = %v, want text %q", err, test.want)
			}
			if err := test.manager.Close(); err != nil {
				t.Fatalf("Close: %v", err)
			}
		})
	}
}

func TestClosedHandlesRejectOperations(t *testing.T) {
	var g *graph.Graph
	if g.Raw() != 0 {
		t.Fatal("nil graph has nonzero raw handle")
	}
	if err := g.Close(); err != nil {
		t.Fatalf("nil Graph.Close: %v", err)
	}
	if _, err := g.Instantiate(); err == nil || !strings.Contains(err.Error(), "graph is closed") {
		t.Fatalf("nil Graph.Instantiate error = %v", err)
	}

	var exec *graph.Exec
	if err := exec.Close(); err != nil {
		t.Fatalf("nil Exec.Close: %v", err)
	}
	if err := exec.Launch(nil); err == nil || !strings.Contains(err.Error(), "executable graph is closed") {
		t.Fatalf("nil Exec.Launch error = %v", err)
	}
	if err := exec.Update(nil); err == nil || !strings.Contains(err.Error(), "executable graph is closed") {
		t.Fatalf("nil Exec.Update error = %v", err)
	}
}

func TestBucketManagerBuildDoesNotHoldManagerLock(t *testing.T) {
	started := make(chan struct{})
	release := make(chan struct{})
	bm := graph.NewBucketManager([]int{1}, func(*cuda.Stream, int) (*graph.Graph, error) {
		close(started)
		<-release
		return nil, errors.New("stopped")
	})
	result := make(chan error, 1)
	go func() {
		_, _, err := bm.GetExec(nil, 1)
		result <- err
	}()
	<-started
	closed := make(chan error, 1)
	go func() { closed <- bm.Close() }()
	select {
	case <-closed:
		t.Fatal("Close returned before the active build stopped")
	case <-time.After(20 * time.Millisecond):
	}
	close(release)
	if err := <-closed; err != nil {
		t.Fatalf("Close: %v", err)
	}
	if err := <-result; err == nil || !strings.Contains(err.Error(), "stopped") {
		t.Fatalf("GetExec error = %v, want stopped", err)
	}
}

func TestBucketManagerDeduplicatesConcurrentBuild(t *testing.T) {
	started := make(chan struct{})
	release := make(chan struct{})
	var calls atomic.Int32
	bm := graph.NewBucketManager([]int{1}, func(*cuda.Stream, int) (*graph.Graph, error) {
		if calls.Add(1) == 1 {
			close(started)
		}
		<-release
		return nil, errors.New("build failed")
	})
	const callers = 8
	errs := make(chan error, callers)
	var ready sync.WaitGroup
	ready.Add(callers)
	start := make(chan struct{})
	for range callers {
		go func() {
			ready.Done()
			<-start
			_, _, err := bm.GetExec(nil, 1)
			errs <- err
		}()
	}
	ready.Wait()
	close(start)
	<-started
	time.Sleep(20 * time.Millisecond)
	close(release)
	for range callers {
		if err := <-errs; err == nil || !strings.Contains(err.Error(), "build failed") {
			t.Fatalf("GetExec error = %v, want build failed", err)
		}
	}
	if got := calls.Load(); got != 1 {
		t.Fatalf("builder calls = %d, want 1", got)
	}
	if err := bm.Close(); err != nil {
		t.Fatal(err)
	}
}

func TestGraphCaptureWithPDL(t *testing.T) {
	dev := cudatest.Require(t)
	major, _, err := dev.ComputeCapability()
	if err != nil {
		t.Fatal(err)
	}
	if major < 9 {
		t.Skip("PDL requires compute capability 9.0 or newer")
	}
	const incrementPDLKernel = `
extern "C" __global__ void increment_pdl(unsigned int *p, int n) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i]++;
}
`
	compiled, err := nvrtc.Compile(incrementPDLKernel, nvrtc.WithDeviceArch(dev), nvrtc.WithNoCache())
	if err != nil {
		t.Fatal(err)
	}
	mod, err := compiled.Load(dev)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.WithContext(mod.Close)
	fn, err := mod.Function("increment_pdl")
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

	// Launch with Programmatic Stream Serialization (PDL) inside Stream Capture
	var captureErr error
	graph, err := graph.Capture(stream, func() {
		captureErr = cuda.RawKernel(fn).
			Grid(1, 1, 1).
			Block(128, 1, 1).
			WithProgrammaticStreamSerialization(true).
			On(stream).
			Launch(buf, int32(n))
	})
	if err != nil {
		t.Fatalf("Capture failed: %v", err)
	}
	if captureErr != nil {
		graph.Close()
		t.Fatalf("captured PDL launch failed: %v", captureErr)
	}
	defer graph.Close()

	exec, err := graph.Instantiate()
	if err != nil {
		t.Fatalf("Instantiate PDL graph failed: %v", err)
	}
	defer exec.Close()

	if err := exec.Launch(stream); err != nil {
		t.Fatalf("Launch PDL graph failed: %v", err)
	}
	if err := stream.Synchronize(t.Context()); err != nil {
		t.Fatalf("Synchronize failed: %v", err)
	}
}

func TestBucketManagerBuilderPanic(t *testing.T) {
	var calls atomic.Int32
	bm := graph.NewBucketManager([]int{4}, func(*cuda.Stream, int) (*graph.Graph, error) {
		if calls.Add(1) == 1 {
			panic("builder panic")
		}
		return nil, nil
	})
	func() {
		defer func() {
			if recover() == nil {
				t.Error("builder panic was swallowed")
			}
		}()
		bm.GetExec(nil, 3)
	}()

	done := make(chan error, 1)
	go func() {
		_, _, err := bm.GetExec(nil, 3)
		if err == nil {
			done <- errors.New("second GetExec succeeded, want error")
			return
		}
		done <- bm.Close()
	}()
	select {
	case err := <-done:
		if err != nil {
			t.Fatal(err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("GetExec or Close deadlocked after builder panic")
	}
	if calls.Load() != 2 {
		t.Fatalf("builder calls = %d, want 2 (failed bucket must be retried)", calls.Load())
	}
}
