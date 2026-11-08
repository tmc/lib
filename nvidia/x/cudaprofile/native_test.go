package cudaprofile_test

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"strings"
	"testing"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudaliveness"
	"github.com/tmc/lib/nvidia/x/cudalock"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudaprofile"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

func openNativeGate(t *testing.T) (*cuda.Device, *cuda.Stream) {
	t.Helper()
	if os.Getenv("CUDAPROFILE_NATIVE_TEST") != "1" {
		t.Skip("set CUDAPROFILE_NATIVE_TEST=1 to run native GPU cudaprofile tests")
	}
	if _, err := cudalock.Inherited(os.Getenv); err != nil {
		t.Fatalf("native gate open without inherited gpu lock: %v", err)
	}
	if err := driver.Load(""); err != nil {
		t.Fatalf("driver.Load: %v", err)
	}
	if err := nvrtc.Load(""); err != nil {
		t.Fatalf("nvrtc.Load: %v", err)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatalf("cuda.NewDevice(0): %v", err)
	}
	t.Cleanup(func() { _ = dev.Close() })
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatalf("dev.NewStream: %v", err)
	}
	t.Cleanup(func() { _ = stream.Close() })
	return dev, stream
}

func compileNativeModule(t *testing.T, ctx context.Context, dev *cuda.Device, name, src string) *nvrtcx.CompiledModule {
	t.Helper()
	var tryTargets []string
	if target := os.Getenv("CUDAPROFILE_NATIVE_ARCH"); target != "" {
		tryTargets = append(tryTargets, target)
		if strings.HasSuffix(target, "a") {
			tryTargets = append(tryTargets, strings.TrimSuffix(target, "a"))
		}
	} else if maj, min, err := dev.ComputeCapability(); err == nil {
		tryTargets = append(tryTargets, fmt.Sprintf("sm_%d%da", maj, min), fmt.Sprintf("sm_%d%d", maj, min))
	} else {
		tryTargets = []string{"sm_121a", "sm_121", "sm_89"}
	}

	var cm *nvrtcx.CompiledModule
	var lastErr error
	for _, arch := range tryTargets {
		var err error
		cm, err = nvrtcx.Compile(
			src,
			nvrtcx.WithContext(ctx),
			nvrtcx.WithName(name),
			nvrtcx.WithPhysicalArchTarget(arch),
			nvrtcx.WithStandard("c++17"),
		)
		if err == nil {
			break
		}
		var pending io.Closer
		if errors.As(err, &pending) {
			err = errors.Join(err, pending.Close())
		}
		lastErr = err
	}
	if cm == nil {
		t.Fatalf("compile %s (targets %v): %v", name, tryTargets, lastErr)
	}
	return cm
}

func TestNativeCaptureAndDrops(t *testing.T) {
	if os.Getenv("CUDAPROFILE_NATIVE_TEST") != "1" {
		t.Skip("set CUDAPROFILE_NATIVE_TEST=1 to run native GPU cudaprofile tests")
	}
	if os.Getenv("GPU_LOCK_HELD") == "" {
		t.Fatal("CUDAPROFILE_NATIVE_TEST=1 requires GPU_LOCK_HELD=1")
	}
	if err := driver.Load(""); err != nil {
		t.Fatalf("driver.Load: %v", err)
	}
	if err := nvrtc.Load(""); err != nil {
		t.Fatalf("nvrtc.Load: %v", err)
	}

	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatalf("cuda.NewDevice(0): %v", err)
	}
	defer func() { _ = dev.Close() }()

	stream, err := dev.NewStream()
	if err != nil {
		t.Fatalf("dev.NewStream: %v", err)
	}
	defer func() { _ = stream.Close() }()

	src := cudaprofile.Header + `
extern "C" __global__ void profile_spin_kernel(unsigned char* prof, unsigned long long min_cycles, int iters) {
	for (int i = 0; i < iters; i++) {
		unsigned long long t0 = cudaprofile_begin();
		unsigned long long c0 = clock64();
		while (clock64() - c0 < min_cycles) {
		}
		if ((i & 1) == 0) {
			cudaprofile_end(prof, 1, t0);
		} else {
			unsigned long long t1 = cudaprofile_now();
			cudaprofile_record(prof, 1, t0, t1);
		}
	}
}
`
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	cm := compileNativeModule(t, ctx, dev, "cudaprofile_native.cu", src)
	mod, err := cm.LoadModule(dev)
	if err != nil {
		t.Fatalf("LoadModule: %v", err)
	}
	defer func() { _ = mod.Close() }()

	fn, err := mod.Function("profile_spin_kernel")
	if err != nil {
		t.Fatalf("Function: %v", err)
	}

	// 1. Positive control: 4 blocks x 1 warp, 100_000 clock64() cycles per span
	// (>= 25 µs on up to a 4 GHz SM clock, avoiding __nanosleep's [0, 2t] early-wake behavior).
	cfg := cudaprofile.Config{Rings: 48, Capacity: 16}
	hostBuf, err := cudaprofile.NewBuffer(cfg)
	if err != nil {
		t.Fatal(err)
	}
	dBuf, err := cudamem.Alloc[byte](dev, len(hostBuf))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = dBuf.Free() }()
	if err := dBuf.CopyFromHost(hostBuf); err != nil {
		t.Fatal(err)
	}

	pBuf := uint64(dBuf.Ptr())
	minCycles := uint64(100_000)
	iters := int32(2)
	args := []unsafe.Pointer{
		unsafe.Pointer(&pBuf),
		unsafe.Pointer(&minCycles),
		unsafe.Pointer(&iters),
	}
	if err := stream.WithHandle(func(raw driver.Stream) error {
		return fn.Launch([3]uint32{4, 1, 1}, [3]uint32{32, 1, 1}, 0, raw, args)
	}); err != nil {
		t.Fatalf("Launch: %v", err)
	}
	if err := stream.Synchronize(ctx); err != nil {
		t.Fatalf("Synchronize: %v", err)
	}
	if err := dBuf.CopyToHost(hostBuf); err != nil {
		t.Fatal(err)
	}

	tr, err := cudaprofile.Decode(hostBuf)
	if err != nil {
		t.Fatalf("Decode: %v", err)
	}
	if len(tr.Events) != 8 {
		t.Fatalf("len(Events) = %d, want 8", len(tr.Events))
	}
	for i, ev := range tr.Events {
		if ev.Duration() < 10*time.Microsecond {
			t.Errorf("event[%d] duration = %v, want >= 10µs for %d clock64 cycles", i, ev.Duration(), minCycles)
		}
	}
	var traceOut bytes.Buffer
	if err := tr.WriteChromeTrace(&traceOut, map[uint16]string{1: "clock64_spin_100k"}); err != nil {
		t.Fatalf("WriteChromeTrace: %v", err)
	}

	// 2. Drop control: 1 ring with capacity 2, 1 block x 1 warp x 6 iterations -> 4 dropped.
	dropCfg := cudaprofile.Config{Rings: 1, Capacity: 2}
	dropHost, err := cudaprofile.NewBuffer(dropCfg)
	if err != nil {
		t.Fatal(err)
	}
	dDrop, err := cudamem.Alloc[byte](dev, len(dropHost))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = dDrop.Free() }()
	if err := dDrop.CopyFromHost(dropHost); err != nil {
		t.Fatal(err)
	}
	pDrop := uint64(dDrop.Ptr())
	shortCycles := uint64(1_000)
	itersDrop := int32(6)
	argsDrop := []unsafe.Pointer{
		unsafe.Pointer(&pDrop),
		unsafe.Pointer(&shortCycles),
		unsafe.Pointer(&itersDrop),
	}
	if err := stream.WithHandle(func(raw driver.Stream) error {
		return fn.Launch([3]uint32{1, 1, 1}, [3]uint32{32, 1, 1}, 0, raw, argsDrop)
	}); err != nil {
		t.Fatalf("Launch drop test: %v", err)
	}
	if err := stream.Synchronize(ctx); err != nil {
		t.Fatalf("Synchronize drop test: %v", err)
	}
	if err := dDrop.CopyToHost(dropHost); err != nil {
		t.Fatal(err)
	}
	dropTr, err := cudaprofile.Decode(dropHost)
	var de *cudaprofile.DropError
	if !errors.As(err, &de) || de.Dropped != 4 || len(dropTr.Events) != 2 {
		t.Fatalf("Decode drop control = (%d events, err=%v), want 2 events and DropError{4}", len(dropTr.Events), err)
	}
	t.Logf("Native cudaprofile verified: %d events, first span=%v, drop control=%d dropped",
		len(tr.Events), tr.Events[0].Duration(), de.Dropped)
}

func TestNativeCudaprofileITSReconvergence(t *testing.T) {
	dev, stream := openNativeGate(t)

	src := cudaprofile.Header + `
extern "C" __global__ void cudaprofile_its_divergent_kernel(unsigned char* prof, unsigned int mask, volatile int* state) {
	__shared__ cudaprofile_smem_ring smem;
	if (threadIdx.x == 0u) {
		cudaprofile_smem_init(&smem);
	}
	__syncthreads();

	const unsigned int lane = threadIdx.x & 31u;
	if (((mask >> lane) & 1u) != 0u) {
		unsigned long long t0 = cudaprofile_begin();
		if (*state == 0) goto L_loop_end;
	L_after_end:
		cudaprofile_end(prof, 2, t0);
		if (*state == 888) goto L_loop_end;
		goto L_next_record;
	L_loop_end:
		cudaprofile_end(prof, 1, t0);
		goto L_after_end;

	L_next_record:
		if (*state == 0) goto L_loop_rec;
	L_after_rec:
		cudaprofile_record(prof, 4, t0, t0 + 1024ull);
		if (*state == 777) goto L_loop_rec;
		goto L_next_smem;
	L_loop_rec:
		cudaprofile_record(prof, 3, t0, t0 + 1024ull);
		goto L_after_rec;

	L_next_smem:
		if (*state == 0) goto L_loop_smem;
	L_after_smem:
		cudaprofile_smem_record(&smem, 6, t0, t0 + 1024ull);
		if (*state == 666) goto L_loop_smem;
		goto L_done;
	L_loop_smem:
		cudaprofile_smem_record(&smem, 5, t0, t0 + 1024ull);
		goto L_after_smem;
	L_done:
		;
	}
	__syncthreads();
	cudaprofile_smem_flush(prof, &smem, 0);
}
`
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	cm := compileNativeModule(t, ctx, dev, "cudaprofile_its_divergent_kernel.cu", src)
	mod, err := cm.LoadModule(dev)
	if err != nil {
		t.Fatalf("LoadModule: %v", err)
	}
	defer func() { _ = mod.Close() }()

	fn, err := mod.Function("cudaprofile_its_divergent_kernel")
	if err != nil {
		t.Fatalf("Function: %v", err)
	}

	cfg := cudaprofile.Config{Rings: 64, Capacity: 64}
	hostBuf, err := cudaprofile.NewBuffer(cfg)
	if err != nil {
		t.Fatal(err)
	}
	dBuf, err := cudamem.Alloc[byte](dev, len(hostBuf))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = dBuf.Free() }()
	if err := dBuf.CopyFromHost(hostBuf); err != nil {
		t.Fatal(err)
	}

	dState, err := cudamem.Alloc[int32](dev, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = dState.Free() }()
	if err := dState.CopyFromHost([]int32{0}); err != nil {
		t.Fatal(err)
	}

	pBuf := uint64(dBuf.Ptr())
	maskArg := uint32(0xF0F0F0F0)
	pState := uint64(dState.Ptr())
	args := []unsafe.Pointer{
		unsafe.Pointer(&pBuf),
		unsafe.Pointer(&maskArg),
		unsafe.Pointer(&pState),
	}
	if err := stream.WithHandle(func(raw driver.Stream) error {
		return fn.Launch([3]uint32{1, 1, 1}, [3]uint32{32, 1, 1}, 0, raw, args)
	}); err != nil {
		t.Fatalf("Launch: %v", err)
	}
	if err := stream.Synchronize(ctx); err != nil {
		t.Fatalf("Synchronize: %v", err)
	}
	if err := dBuf.CopyToHost(hostBuf); err != nil {
		t.Fatal(err)
	}

	tr, err := cudaprofile.Decode(hostBuf)
	if err != nil {
		t.Fatalf("Decode: %v", err)
	}

	counts := make(map[uint16]int)
	for _, ev := range tr.Events {
		counts[ev.ID]++
	}
	t.Logf("cudaprofile_its_divergent_kernel recorded total=%d events, counts=%v", len(tr.Events), counts)
	for id := uint16(1); id <= 6; id++ {
		if counts[id] != 1 {
			t.Errorf("event id=%d recorded %d times by 1 divergent warp, want 1 (counts=%v)", id, counts[id], counts)
		}
	}
	if len(tr.Events) != 6 {
		t.Fatalf("len(Events) = %d, want 6 (counts=%v)", len(tr.Events), counts)
	}

	_, refusedErr := cudaprofile.NewBuffer(cudaprofile.Config{Rings: 0, Capacity: 8})
	plantedBuf := append([]byte(nil), hostBuf...)
	plantedBuf[0] = 0
	_, plantedErr := cudaprofile.Decode(plantedBuf)
	if err := cudaliveness.Assert(
		cudaliveness.Refused{Site: "NewBuffer zero rings", Rejected: refusedErr != nil, Ran: true},
		cudaliveness.Planted{Site: "Decode corrupted magic", Reported: btoi(plantedErr != nil), Ran: true},
	); err != nil {
		t.Fatal(err)
	}
}

func btoi(b bool) int {
	if b {
		return 1
	}
	return 0
}
