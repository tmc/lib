package nvrtc_test

import (
	"context"
	"crypto/sha256"
	"errors"
	"math"
	"os"
	"testing"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	rawnvrtc "github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
)

// The partition/load/mma/store syntax follows NVIDIA's CUDA 13.3 example:
// https://docs.nvidia.com/cuda/nvrtc/index.html#example-tile-compilation-cuda-13-3
// One output tile and two reduction tiles exercise accumulation without padding.
const tileMatrixSource = `#include "cuda_tile.h"
using namespace cuda::tiles;
template<int M, int N, int K, int TM, int TN, int TK>
__tile_global__ void matrix(float* A, float* B, float* C) {
 auto a = partition_view{tensor_span{assume_aligned<16>(A), extents{M, K}}, shape<TM, TK>{}};
 auto b = partition_view{tensor_span{assume_aligned<16>(B), extents{K, N}}, shape<TK, TN>{}};
 auto c = partition_view{tensor_span{assume_aligned<16>(C), extents{M, N}}, shape<TM, TN>{}};
 auto sum = full<tile<float, shape<TM, TN>>>(0.0f);
 for (auto k : irange(0, K / TK)) {
  sum = mma(a.load(0, k), b.load(k, 0), sum);
 }
 c.store(sum, 0, 0);
}
extern "C" __global__ void transform(float* C) {
 unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
 if (i >= 256) return;
 C[i] = 2.0f * C[i] + 1.0f;
}`

const tileMatrixName = "matrix<16,16,32,16,16,16>"

// Keep the standalone numerical gate independent of template name retrieval.
// TestTileOnlyTemplateLoweredName covers that capability without a fallback.
const tileMatrixStandaloneSource = `#include "cuda_tile.h"
using namespace cuda::tiles;
extern "C" __tile_global__ void matrix(float* A, float* B, float* C) {
 constexpr int M = 16, N = 16, K = 32, TM = 16, TN = 16, TK = 16;
 auto a = partition_view{tensor_span{assume_aligned<16>(A), extents{M, K}}, shape<TM, TK>{}};
 auto b = partition_view{tensor_span{assume_aligned<16>(B), extents{K, N}}, shape<TK, TN>{}};
 auto c = partition_view{tensor_span{assume_aligned<16>(C), extents{M, N}}, shape<TM, TN>{}};
 auto sum = full<tile<float, shape<TM, TN>>>(0.0f);
 for (auto k : irange(0, K / TK)) {
  sum = mma(a.load(0, k), b.load(k, 0), sum);
 }
 c.store(sum, 0, 0);
}`

func compileTileMatrix(t *testing.T, major, minor int, mixed bool) *nvrtc.CompiledModule {
	return compileTileMatrixWithOwners(t, major, minor, mixed, nil)
}

func compileTileMatrixWithOwners(t *testing.T, major, minor int, mixed bool, owners *matrixOwners) *nvrtc.CompiledModule {
	t.Helper()
	output := nvrtc.OutputTileIR
	source := tileMatrixStandaloneSource
	expression := ""
	if mixed {
		output = nvrtc.OutputPTXTileIR
		source = tileMatrixSource
		expression = tileMatrixName
	}
	t.Logf("source=%s\narch=compute_%d%d std=c++20 output=%v expression=%q cache=disabled", source, major, minor, output, expression)
	opts := []nvrtc.Option{nvrtc.WithArch(major, minor),
		nvrtc.WithFlag("--std=c++20"), nvrtc.WithOutput(output),
		nvrtc.WithNoCache()}
	if mixed {
		opts = append(opts, nvrtc.WithNameExpressions(expression))
	}
	cm, err := nvrtc.Compile(source, opts...)
	if owners != nil {
		owners.addError(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	if len(cm.TileIR()) == 0 || (mixed && cm.PTX() == "") {
		t.Fatal("missing requested matrix artifact")
	}
	if mixed {
		if name, ok := cm.LoweredName(tileMatrixName); !ok || name == "" {
			t.Fatal("missing lowered matrix name")
		} else {
			t.Logf("lowered name=%s", name)
		}
	}
	t.Logf("compiler log=%q TileIR bytes=%d sha256=%x PTX bytes=%d sha256=%x", cm.Log(), len(cm.TileIR()), sha256.Sum256(cm.TileIR()), len(cm.PTX()), sha256.Sum256([]byte(cm.PTX())))
	return cm
}

// requireTile skips t unless CUDA_TILE_TEST=1 and the loaded NVRTC can
// compile Tile code, which arrived in NVRTC 13.3.
func requireTile(t *testing.T) {
	t.Helper()
	if os.Getenv("CUDA_TILE_TEST") != "1" {
		t.Skip("CUDA_TILE_TEST is not 1: Tile tests need NVRTC 13.3 and a TileIR-capable driver")
	}
	if err := rawnvrtc.Load(""); err != nil {
		t.Skipf("NVRTC unavailable: %v", err)
	}
	major, minor, err := rawnvrtc.Version()
	if err != nil {
		t.Fatal(err)
	}
	if major < 13 || major == 13 && minor < 3 {
		t.Skipf("Tile compilation requires NVRTC 13.3; NVRTC is %d.%d", major, minor)
	}
}

// This gate compiles the numerical fixture without requiring a CUDA context.
// It does not establish that either artifact loads or executes.
func TestTileMatrixCompilation(t *testing.T) {
	requireTile(t)
	t.Run("standalone", func(t *testing.T) { compileTileMatrix(t, 12, 1, false) })
	t.Run("mixed", func(t *testing.T) { compileTileMatrix(t, 12, 1, true) })
}

// TestTileOnlyTemplateLoweredName requires the lowered name of a template
// compiled with --tile-only. NVRTC 13.3 and 13.4 compile it to TileIR but
// return error 9 (no lowered names) for it, and name the same source when
// tile is merely enabled. The test skips on exactly that error, which nvrtcx
// can return only after a successful compile; any other failure fails, and
// an NVRTC that names it passes. Neither mixed compilation nor an extern-C
// entry substitutes for this check.
func TestTileOnlyTemplateLoweredName(t *testing.T) {
	requireTile(t)
	t.Logf("source=%s\narch=compute_121 std=c++20 output=TileIR expression=%s cache=disabled", tileMatrixSource, tileMatrixName)
	cm, err := nvrtc.Compile(tileMatrixSource, nvrtc.WithArch(12, 1),
		nvrtc.WithFlag("--std=c++20"), nvrtc.WithOutput(nvrtc.OutputTileIR),
		nvrtc.WithNameExpressions(tileMatrixName), nvrtc.WithNoCache())
	if errors.Is(err, rawnvrtc.ErrNoLoweredNamesBeforeCompilation) {
		t.Skipf("installed NVRTC returns no lowered names for a tile-only program: %v", err)
	}
	if err != nil {
		t.Fatal(err)
	}
	name, ok := cm.LoweredName(tileMatrixName)
	if !ok || name == "" || len(cm.TileIR()) == 0 {
		t.Fatal("missing TileIR or lowered template name")
	}
	t.Logf("lowered name=%s compiler log=%q TileIR bytes=%d sha256=%x", name, cm.Log(), len(cm.TileIR()), sha256.Sum256(cm.TileIR()))
}

func runTileMatrix(t *testing.T, mixed bool) {
	t.Helper()
	if os.Getenv("CUDA_TILE_TEST") != "1" {
		t.Skip("CUDA_TILE_TEST is not 1: Tile tests need NVRTC 13.3 and a TileIR-capable driver")
	}
	owners := newMatrixOwners(t)
	check := func(err error) {
		t.Helper()
		owners.addError(err)
		if err != nil {
			t.Fatal(err)
		}
	}
	err := setupMatrixLease(owners,
		func() error { _, err := lock.Inherited(os.Getenv); return err },
		func() (func() error, error) {
			ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
			defer cancel()
			lease, err := lock.Acquire(ctx, lock.WithLabel(t.Name()))
			if err != nil {
				return nil, err
			}
			return lease.Release, nil
		},
	)
	if err != nil {
		t.Fatal(err)
	}
	requireTile(t)
	dev, err := cuda.NewDevice(0)
	if dev != nil {
		owners.add(matrixDevice, dev.Close)
	}
	check(err)
	major, minor, err := dev.ComputeCapability()
	check(err)
	name, err := dev.Name()
	check(err)
	driverVersion, err := driver.DriverGetVersion()
	check(err)
	compilerMajor, compilerMinor, err := rawnvrtc.Version()
	check(err)
	t.Logf("GPU=%s compute=%d.%d driver=%d NVRTC=%d.%d path=%s", name, major, minor, driverVersion, compilerMajor, compilerMinor, rawnvrtc.Path())
	cm := compileTileMatrixWithOwners(t, int(major), int(minor), mixed, owners)
	mod, log, err := cm.LoadOwnedOutput(dev, nvrtc.OutputTileIR)
	t.Logf("TileIR JIT info=%q error=%q load=%v", log.Info, log.Error, err)
	if mod != nil {
		owners.add(matrixModule, mod.Close)
	}
	check(err)
	lowered := "matrix"
	if mixed {
		lowered, _ = cm.LoweredName(tileMatrixName)
	}
	kernel, err := mod.Function(lowered)
	check(err)
	var transform *cuda.Kernel
	if mixed {
		ptxMod, log, err := cm.LoadOwnedOutput(dev, nvrtc.OutputPTX)
		t.Logf("PTX JIT info=%q error=%q load=%v", log.Info, log.Error, err)
		if ptxMod != nil {
			owners.add(matrixModule, ptxMod.Close)
		}
		check(err)
		transform, err = ptxMod.Function("transform")
		check(err)
	}
	stream, err := dev.NewStream()
	if stream != nil {
		owners.ownStream(stream)
	}
	check(err)
	var a, b [16 * 32]float32
	var c [16 * 16]float32
	for i := range a {
		a[i] = float32((i*3+i/32)%17-8) / 4
		b[i] = float32((i*5+i/16)%19-9) / 4
	}
	for i := range c {
		c[i] = float32(math.NaN())
	}
	alloc := func(data []float32) driver.DevicePtr {
		t.Helper()
		var p driver.DevicePtr
		err := dev.WithContext(func() error {
			var err error
			p, err = driver.MemAllocBytes(uint(len(data) * 4))
			return err
		})
		if p != 0 {
			owners.add(matrixBuffer, matrixAllocationClose(dev.WithContext, p.Free))
		}
		check(err)
		check(dev.WithContext(func() error { return p.CopyFromHostPtr(unsafe.Pointer(&data[0]), uint(len(data)*4)) }))
		return p
	}
	pa, pb, pc := alloc(a[:]), alloc(b[:]), alloc(c[:])
	// The owner drains stream before releasing buffers or modules, including on failure.
	check(kernel.LaunchRaw([3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, 0, stream.Raw(), []unsafe.Pointer{unsafe.Pointer(&pa), unsafe.Pointer(&pb), unsafe.Pointer(&pc)}))
	if mixed {
		// Both modules use the same allocation and stream. No host barrier
		// intervenes between the producer and consumer launches.
		check(transform.LaunchRaw([3]uint32{1, 1, 1}, [3]uint32{256, 1, 1}, 0, stream.Raw(), []unsafe.Pointer{unsafe.Pointer(&pc)}))
	}
	check(stream.Synchronize(context.Background()))
	check(dev.WithContext(func() error { return pc.CopyToHostPtr(unsafe.Pointer(&c[0]), uint(len(c)*4)) }))
	// Inputs are exact binary fractions; use a float64 oracle and a fixed
	// tolerance chosen before execution, with explicit nonfinite rejection.
	const absTol, relTol = 1e-5, 1e-5
	var maxError float64
	for i, v := range c {
		var want float64
		for k := 0; k < 32; k++ {
			want += float64(a[(i/16)*32+k]) * float64(b[k*16+i%16])
		}
		if mixed {
			want = 2*want + 1
		}
		got := float64(v)
		diff := math.Abs(got - want)
		if math.IsNaN(got) || math.IsInf(got, 0) || diff > absTol+relTol*math.Abs(want) {
			t.Fatalf("matrix[%d,%d]=%g want %g abs error=%g tolerance=%g", i/16, i%16, got, want, diff, absTol+relTol*math.Abs(want))
		}
		maxError = max(maxError, diff)
	}
	t.Logf("verified 256 matrix outputs mixed=%v max absolute error=%g absTol=%g relTol=%g", mixed, maxError, absTol, relTol)
}
