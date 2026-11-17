package cuda_test

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/host/shape"
)

func TestKernelFluentBuilderClosedModule(t *testing.T) {
	var k cuda.Kernel
	var c cuda.Counter
	err := k.Grid(4, 1, 1).
		Block(64, 1, 1).
		SharedMem(128).
		On(nil).
		WithCooperative(false).
		WithProgrammaticStreamSerialization(false).
		WithDeviceUpdatable(false).
		Count(&c).
		Launch(uint32(1))
	if err == nil || !strings.Contains(err.Error(), "kernel does not belong to a device") {
		t.Fatalf("Kernel.Grid(...).Launch() = %v, want unowned kernel error", err)
	}
	if c.Value() != 0 {
		t.Fatalf("Counter = %d, want 0", c.Value())
	}

	if err := (*cuda.Kernel)(nil).Config(cuda.Config{
		Grid:  shape.Grid3D{X: 1, Y: 1, Z: 1},
		Block: driver.Dims(32, 1, 1),
	}).Launch(); err == nil {
		t.Fatal("nil Kernel.Config(...).Launch() succeeded, want error")
	}
}
