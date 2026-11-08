package main

import (
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cudamem"
)

// TestAFMoEMMASharedMemory checks that the tensor-core blocks fit GB10's
// 99 KiB of shared memory per block, with the at most 256 bytes of static
// shared memory afmoe_mma_tile adds.
func TestAFMoEMMASharedMemory(t *testing.T) {
	const limit = 99*1024 - 256
	for _, n := range []int{afmoeMMASmem64, afmoeMMASmem128} {
		if n > limit {
			t.Errorf("block uses %d bytes of dynamic shared memory, more than %d", n, limit)
		}
	}
	if afmoeMMATok > 64 || afmoeMMATok%8 != 0 || afmoeMMABK%16 != 0 {
		t.Errorf("unsupported tiling: %d tokens, %d columns", afmoeMMATok, afmoeMMABK)
	}
}

func TestAFMoEMMAFits(t *testing.T) {
	for _, tt := range []struct {
		cols int
		ptrs []driver.DevicePtr
		want bool
	}{
		{2048, []driver.DevicePtr{0x1000, 0x2000}, true},
		{8, []driver.DevicePtr{0x10}, true},
		{2052, []driver.DevicePtr{0x1000}, false},
		{4, []driver.DevicePtr{0x1000}, false},
		{2048, []driver.DevicePtr{0x1000, 0x2008}, false},
		{2048, []driver.DevicePtr{0}, false},
	} {
		if got := afmoeMMAFits(tt.cols, tt.ptrs...); got != tt.want {
			t.Errorf("afmoeMMAFits(%d, %#x) = %v, want %v", tt.cols, tt.ptrs, got, tt.want)
		}
	}
}

// TestAFMoEMMAUnavailable checks that a missing module emits nothing and
// that prefill uses the tensor-core module unless exactPrefill is set.
func TestAFMoEMMAUnavailable(t *testing.T) {
	var m *afmoeMMAModule
	var zero cudamem.Slice[float32]
	if m.emitLinearTokens(deviceWeight{}, zero, zero, 1, 8, 1, true, nil) == nil {
		t.Error("nil module emitted a linear projection")
	}
	if err := m.Close(); err != nil {
		t.Errorf("closing a nil module: %v", err)
	}
	mma := &afmoeMMAModule{}
	d := &afmoeDecoder{mma: mma}
	if d.prefillMMA() != mma {
		t.Error("prefill does not use the tensor-core module by default")
	}
	d.exactPrefill = true
	if d.prefillMMA() != nil {
		t.Error("exact prefill uses the tensor-core module")
	}
}
