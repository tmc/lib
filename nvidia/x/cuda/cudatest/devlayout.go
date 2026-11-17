package cudatest

import (
	"context"
	"errors"
	"fmt"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/kernel"
)

// VerifyDeviceLayout compiles header — normally [kernel.LayoutSpec.Header] or
// the constant [kernel.LayoutSpec.GoSource] writes — for dev with a kernel that
// measures every value of [kernel.LayoutSpec.Checks], runs it, and compares the
// result with spec as [kernel.LayoutSpec.Compare] does.
func VerifyDeviceLayout(dev *cuda.Device, spec *kernel.LayoutSpec, header string) (err error) {
	if spec == nil {
		return errors.New("devlayout: nil layout spec")
	}
	cm, err := nvrtc.Compile(spec.CheckSource(),
		nvrtc.WithName("devlayout_check.cu"),
		nvrtc.WithDeviceArch(dev),
		nvrtc.WithHeader(kernel.CheckHeader, header))
	if err != nil {
		return fmt.Errorf("devlayout: compile %s check: %w", spec.Name, err)
	}
	mod, err := cm.LoadModule(dev)
	if err != nil {
		return fmt.Errorf("devlayout: load %s check: %w", spec.Name, err)
	}
	defer func() { err = errors.Join(err, mod.Close()) }()
	k, err := mod.Function(kernel.CheckKernel)
	if err != nil {
		return fmt.Errorf("devlayout: %w", err)
	}
	n := len(spec.Checks())
	a := cuda.NewArena(dev)
	defer func() { err = errors.Join(err, a.Close()) }()
	out := cuda.AllocIn[int64](a, "devlayout values", n)
	if err := a.Err(); err != nil {
		return fmt.Errorf("devlayout: %w", err)
	}
	// Poison the output so a value the kernel did not store cannot match.
	poison := make([]int64, n)
	for i := range poison {
		poison[i] = -1
	}
	if err := out.CopyFromHost(poison); err != nil {
		return fmt.Errorf("devlayout: %w", err)
	}
	ptr := out.Ptr()
	stream := dev.DefaultStream()
	err = stream.WithHandle(func(h driver.Stream) error {
		return k.LaunchRaw([3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, 0, h, []unsafe.Pointer{unsafe.Pointer(&ptr)})
	})
	if err != nil {
		return fmt.Errorf("devlayout: launch %s check: %w", spec.Name, err)
	}
	if err := stream.Synchronize(context.Background()); err != nil {
		return fmt.Errorf("devlayout: run %s check: %w", spec.Name, err)
	}
	got := make([]int64, n)
	if err := out.CopyToHost(got); err != nil {
		return fmt.Errorf("devlayout: %w", err)
	}
	return spec.Compare(got)
}
