package cupticallback_test

import (
	"bytes"
	"errors"
	"os"
	"os/exec"
	"runtime"
	"slices"
	"sync"
	"testing"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cupticallback"
)

// emptyKernelPTX is JIT-compiled by the driver, so the test needs no cubin.
const emptyKernelPTX = `
.version 6.0
.target sm_52
.address_size 64

.visible .entry empty()
{
	ret;
}
` + "\x00"

// launchRecorder records the cuLaunchKernel callbacks one subscriber sees.
type launchRecorder struct {
	mu    sync.Mutex
	sites []cupti.ApiCallbackSite
	corr  []uint32
}

func (r *launchRecorder) HandleCallback(e *cupticallback.Event) {
	if e.Domain != cupti.CbDomainDriverApi || e.ID != uint32(cupti.DriverCBIDCuLaunchKernel) || e.Api == nil {
		return
	}
	r.mu.Lock()
	r.sites = append(r.sites, e.Api.CallbackSite)
	r.corr = append(r.corr, e.Api.CorrelationId)
	r.mu.Unlock()
}

func (r *launchRecorder) snapshot() ([]cupti.ApiCallbackSite, []uint32) {
	r.mu.Lock()
	defer r.mu.Unlock()
	return slices.Clone(r.sites), slices.Clone(r.corr)
}

// nativeMultiSubscriber prepares a native test: a current CUDA context
// and a CUPTI that can admit multiple subscribers.
//
// Native tests run only with CUPTICALLBACK_NATIVE_TEST=1. With
// CUPTICALLBACK_REQUIRE_V2=1 a CUPTI without multi-subscriber support
// (before 13.2) fails the test instead of skipping it.
func nativeMultiSubscriber(t *testing.T) {
	t.Helper()
	if os.Getenv("CUPTICALLBACK_NATIVE_TEST") != "1" {
		t.Skip("skipping: set CUPTICALLBACK_NATIVE_TEST=1 to run against a CUDA device and libcupti")
	}
	runtime.LockOSThread()
	t.Cleanup(runtime.UnlockOSThread)

	if err := driver.Init(0); err != nil {
		t.Skipf("skipping: CUDA driver unavailable: %v", err)
	}
	dev, err := driver.DeviceGet(0)
	if err != nil {
		t.Skipf("skipping: no CUDA device: %v", err)
	}
	ctx, err := dev.PrimaryCtxRetain()
	if err != nil {
		t.Fatalf("retain primary context: %v", err)
	}
	t.Cleanup(func() { dev.PrimaryCtxRelease() })
	if err := ctx.SetCurrent(); err != nil {
		t.Fatalf("set current context: %v", err)
	}

	if err := cupticallback.CheckVersion(); err != nil {
		t.Skipf("skipping: %v", err)
	}
	v, err := cupti.GetVersion()
	if err != nil {
		t.Fatal(err)
	}
	if !cupti.HasSubscribeV2() || v < 130200 {
		msg := "CUPTI %d (cuptiSubscribe_v2 present: %v) cannot admit multiple subscribers; that needs CUPTI 13.2 (130200) or later"
		if os.Getenv("CUPTICALLBACK_REQUIRE_V2") == "1" {
			t.Fatalf(msg, v, cupti.HasSubscribeV2())
		}
		t.Skipf("skipping: "+msg, v, cupti.HasSubscribeV2())
	}
	t.Logf("CUPTI version %d", v)
}

// emptyKernel loads emptyKernelPTX and returns a function that launches it
// n times and waits for the launches to finish.
func emptyKernel(t *testing.T) func(n int) {
	t.Helper()
	mod, err := driver.ModuleLoadData([]byte(emptyKernelPTX))
	if err != nil {
		t.Fatalf("load module: %v", err)
	}
	t.Cleanup(func() { mod.Close() })
	fn, err := mod.Function("empty")
	if err != nil {
		t.Fatalf("get function: %v", err)
	}
	one := driver.Dim3{X: 1, Y: 1, Z: 1}
	return func(n int) {
		t.Helper()
		for range n {
			if err := fn.LaunchKernel(one, one, 0, 0, nil); err != nil {
				t.Fatalf("launch: %v", err)
			}
		}
		if err := driver.CtxSynchronize(); err != nil {
			t.Fatalf("synchronize: %v", err)
		}
	}
}

// TestNativeMux checks that two Mux readers sharing one subscription both
// receive every cuLaunchKernel callback, and that closing one leaves the
// other receiving.
func TestNativeMux(t *testing.T) {
	nativeMultiSubscriber(t)
	launch := emptyKernel(t)

	m := cupticallback.NewMux(cupticallback.Options{AllowMultiple: true, Name: "cupticallback-mux"})
	if err := m.EnableCallback(cupti.CbDomainDriverApi, uint32(cupti.DriverCBIDCuLaunchKernel)); err != nil {
		t.Fatal(err)
	}
	a, err := m.Subscribe(64)
	if err != nil {
		t.Fatal(err)
	}
	defer a.Close()
	b, err := m.Subscribe(64)
	if err != nil {
		t.Fatal(err)
	}
	defer b.Close()

	count := func(r *cupticallback.Reader) int {
		n := 0
		for {
			select {
			case e := <-r.Events():
				if e.ID == uint32(cupti.DriverCBIDCuLaunchKernel) {
					n++
				}
			default:
				return n
			}
		}
	}
	launch(2)
	if na, nb := count(a), count(b); na != 4 || nb != 4 {
		t.Errorf("readers saw %d and %d cuLaunchKernel callbacks, want 4 each", na, nb)
	}
	if err := a.Close(); err != nil {
		t.Fatal(err)
	}
	launch(1)
	if nb := count(b); nb != 2 || b.Dropped() != 0 {
		t.Errorf("after closing a, b saw %d callbacks (%d dropped), want 2 (0)", nb, b.Dropped())
	}
}

// TestNativeConflictNamesHolder holds CUPTI with a single-subscriber
// cuptiSubscribe and checks that CUPTI itself refuses a multi-subscriber
// request and names the holder.
//
// CUPTI 13.2 keeps the first subscriber's multiple-subscriber mode for the
// life of the process, so a single subscriber here would make later
// multi-subscriber tests fail. The test runs in a child process.
func TestNativeConflictNamesHolder(t *testing.T) {
	if os.Getenv("CUPTICALLBACK_NATIVE_CHILD") != "1" {
		if os.Getenv("CUPTICALLBACK_NATIVE_TEST") != "1" {
			t.Skip("skipping: set CUPTICALLBACK_NATIVE_TEST=1 to run against a CUDA device and libcupti")
		}
		cmd := exec.Command(os.Args[0], "-test.run=^TestNativeConflictNamesHolder$", "-test.v", "-test.count=1")
		cmd.Env = append(os.Environ(), "CUPTICALLBACK_NATIVE_CHILD=1")
		out, err := cmd.CombinedOutput()
		t.Logf("child process:\n%s", out)
		if err != nil {
			t.Fatalf("child process: %v", err)
		}
		if bytes.Contains(out, []byte("--- SKIP")) {
			t.Skip("skipping: child process skipped")
		}
		return
	}
	nativeMultiSubscriber(t)
	var rec launchRecorder
	first, err := cupticallback.Subscribe(cupticallback.Options{}, &rec)
	if err != nil {
		t.Fatalf("single subscriber: %v", err)
	}
	defer first.Unsubscribe()
	second, err := cupticallback.Subscribe(cupticallback.Options{AllowMultiple: true, Name: "cupticallback-test"}, &rec)
	if err == nil {
		second.Unsubscribe()
		t.Fatal("CUPTI admitted a second subscriber while a single subscriber held it")
	}
	var ce *cupticallback.ConflictError
	if !errors.As(err, &ce) || !errors.Is(err, cupti.ErrMultipleSubscribersNotSupported) {
		t.Fatalf("second Subscribe error = %v, want *ConflictError wrapping ErrMultipleSubscribersNotSupported", err)
	}
	t.Logf("CUPTI refused: existing subscriber %q", ce.Existing)
}

// TestNativeTwoSubscribers subscribes twice through cuptiSubscribe_v2 and
// checks that both subscribers see the same cuLaunchKernel callbacks, and
// that unsubscribing one leaves the other receiving.
func TestNativeTwoSubscribers(t *testing.T) {
	nativeMultiSubscriber(t)
	launch := emptyKernel(t)

	var recA, recB launchRecorder
	subscribe := func(name string, rec *launchRecorder) *cupticallback.Subscription {
		t.Helper()
		s, err := cupticallback.Subscribe(cupticallback.Options{AllowMultiple: true, Name: name}, rec)
		var ce *cupticallback.ConflictError
		if errors.As(err, &ce) {
			t.Fatalf("subscribe %s: CUPTI refused, held by %q: %v", name, ce.Existing, err)
		}
		if err != nil {
			t.Fatalf("subscribe %s: %v", name, err)
		}
		if err := s.EnableCallback(cupti.CbDomainDriverApi, uint32(cupti.DriverCBIDCuLaunchKernel), true); err != nil {
			t.Fatalf("enable %s: %v", name, err)
		}
		return s
	}
	a := subscribe("cupticallback-test-a", &recA)
	defer a.Unsubscribe()
	b := subscribe("cupticallback-test-b", &recB)
	defer b.Unsubscribe()

	const n = 3
	launch(n)
	sitesA, corrA := recA.snapshot()
	sitesB, corrB := recB.snapshot()
	t.Logf("A sites %v corr %v; B sites %v corr %v", sitesA, corrA, sitesB, corrB)
	if len(sitesA) != 2*n {
		t.Errorf("subscriber A saw %d cuLaunchKernel callbacks, want %d", len(sitesA), 2*n)
	}
	if !slices.Equal(sitesA, sitesB) {
		t.Errorf("callback sites differ: A %v, B %v", sitesA, sitesB)
	}
	if !slices.Equal(corrA, corrB) {
		t.Errorf("correlation IDs differ: A %v, B %v", corrA, corrB)
	}

	if err := a.Unsubscribe(); err != nil {
		t.Fatalf("unsubscribe A: %v", err)
	}
	launch(1)
	if sites, _ := recA.snapshot(); len(sites) != 2*n {
		t.Errorf("A saw %d callbacks after unsubscribing, want %d", len(sites), 2*n)
	}
	if sites, _ := recB.snapshot(); len(sites) != 2*(n+1) {
		t.Errorf("B saw %d callbacks after A unsubscribed, want %d", len(sites), 2*(n+1))
	}
}
