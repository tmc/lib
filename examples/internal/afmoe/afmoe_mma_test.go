package afmoe

import (
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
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
	var zero cuda.Slice[float32]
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

// TestAFMoEMMAKZero checks that every launcher of afmoe_mma_tile rejects
// K = 0 before it emits a launch. It needs no GPU.
func TestAFMoEMMAKZero(t *testing.T) {
	m := &afmoeMMAModule{mod: 1, linear4: 1}
	emit := func(*cuda.Launcher, ...any) error {
		t.Error("emitted a launch")
		return nil
	}
	var (
		w     deviceWeight
		f32   cuda.Slice[float32]
		u16   cuda.Slice[uint16]
		b     afmoeMoETokenBuffers
		table afmoeExpertTables
	)
	linear := func(k int) error { return m.emitLinearTokens(w, f32, f32, 64, k, 1, true, emit) }
	linear4 := func(k int) error {
		return m.emitLinear4Tokens([4]deviceWeight{}, f32, [4]cuda.Slice[float32]{}, [4]int{64, 64, 64, 64}, k, 1, emit)
	}
	gateUp := func(k int) error { return m.emitGateUpTokens(u16, u16, f32, f32, k, 64, 1, emit) }
	sharedGateUp := func(k int) error { _, err := m.sharedLaunches(u16, u16, u16, &b, k, 64, 1); return err }
	sharedDown := func(k int) error { _, err := m.sharedLaunches(u16, u16, u16, &b, 64, k, 1); return err }
	routedGateUp := func(k int) error { _, err := m.routedLaunches(&table, &b, k, 64, 8, 1); return err }
	routedDown := func(k int) error { _, err := m.routedLaunches(&table, &b, 64, k, 8, 1); return err }
	for _, tt := range []struct {
		name   string
		launch func(k int) error
	}{
		{"linear", linear},
		{"linear4", linear4},
		{"gate/up", gateUp},
		{"shared gate/up", sharedGateUp},
		{"shared down", sharedDown},
		{"routed gate/up", routedGateUp},
		{"routed down", routedDown},
	} {
		for _, k := range []int{0, -8} {
			if err := tt.launch(k); !errors.Is(err, errAFMoEMMANoColumns) {
				t.Errorf("%s with K = %d: got %v, want %v", tt.name, k, err, errAFMoEMMANoColumns)
			}
		}
		// The other arguments are invalid for the launchers that check
		// buffers, so K = 8 may fail, but not for want of columns.
		if err := tt.launch(8); errors.Is(err, errAFMoEMMANoColumns) {
			t.Errorf("%s with K = 8: %v", tt.name, err)
		}
	}
}

// TestAFMoEMMAKZeroPTXHazard checks that no afmoe_mma kernel has a
// shared-memory race. With K = 0 the K loop runs no barrier, so the
// outRow stores of afmoe_mma_tile need the barrier after the loop.
func TestAFMoEMMAKZeroPTXHazard(t *testing.T) {
	ptx := compileHazardPTX(t, afmoeMMACUDA, "sm_80",
		fmt.Sprintf("-DAFMOE_MMA_BK=%d", afmoeMMABK), fmt.Sprintf("-DAFMOE_MMA_STAGES=%d", afmoeMMAStages), fmt.Sprintf("-DAFMOE_MMA_TOK=%d", afmoeMMATok))
	for _, entry := range []string{"AFMoEMMALinear64", "AFMoEMMALinear128", "AFMoEMMALinear4", "AFMoEMMAGateUp", "AFMoEMMARoutedGateUp", "AFMoEMMARoutedDown"} {
		if !strings.Contains(ptx, ".entry "+entry+"(") {
			t.Errorf("missing PTX entry %s", entry)
		}
	}
	for _, f := range checkPTXHazards(t, ptx) {
		if f.Rule == "smem-race" {
			t.Errorf("%s: PTX line %d: smem-race", f.Function, f.Line)
		}
	}
}
