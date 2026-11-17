package nvrtc_test

import (
	"crypto/sha256"
	"os"
	"testing"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
)

func TestTileIRExecution(t *testing.T) {
	requireTile(t)
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	dev, err := cuda.NewDevice(0)
	check(err)
	defer func() { check(dev.Close()) }()
	major, minor, err := dev.ComputeCapability()
	check(err)
	cm, err := nvrtc.Compile(`#include "cuda_tile.h"
extern "C" __tile_global__ void fill(int* out) {
 auto i = cuda::tiles::bid().x;
 out[i] = i + 7;
}`, nvrtc.WithArch(int(major), int(minor)), nvrtc.WithFlag("--std=c++20"), nvrtc.WithOutput(nvrtc.OutputTileIR), nvrtc.WithNoCache())
	check(err)
	ir := cm.TileIR()
	if len(ir) == 0 {
		t.Fatal("empty TileIR")
	}
	t.Logf("TileIR bytes=%d sha256=%x", len(ir), sha256.Sum256(ir))
	if path := os.Getenv("CUDA_TILE_ARTIFACT"); path != "" {
		check(os.WriteFile(path, ir, 0600))
	}
	mod, log, err := cm.LoadOwnedOutput(dev, nvrtc.OutputTileIR)
	t.Logf("TileIR driver info=%q error=%q load=%v", log.Info, log.Error, err)
	check(err)
	defer func() { check(mod.Close()) }()
	fn, err := mod.Function("fill")
	check(err)
	var p driver.DevicePtr
	check(dev.WithContext(func() error { var err error; p, err = driver.MemAllocBytes(64 * 4); return err }))
	defer func() { check(dev.WithContext(p.Free)) }()
	check(fn.LaunchRaw([3]uint32{64, 1, 1}, [3]uint32{1, 1, 1}, 0, 0, []unsafe.Pointer{unsafe.Pointer(&p)}))
	var got [64]int32
	check(dev.WithContext(func() error {
		if err := driver.CtxSynchronize(); err != nil {
			return err
		}
		return p.CopyToHostPtr(unsafe.Pointer(&got[0]), 256)
	}))
	for i, v := range got {
		if v != int32(i+7) {
			t.Fatalf("output[%d]=%d want %d", i, v, i+7)
		}
	}
	t.Log("verified 64 TileIR kernel outputs")
}

func TestTileIRMatrixExecution(t *testing.T) {
	runTileMatrix(t, false)
}
