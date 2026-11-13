package devlayout

import (
	"context"
	"errors"
	"fmt"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

// VerifyDevice compiles header, normally [Spec.Header] or the constant
// [Spec.GoSource] writes, for dev with a kernel that measures every value
// of [Spec.Checks], runs it, and compares the result with the spec as
// [Spec.Compare] does.
func (s *Spec) VerifyDevice(dev *cuda.Device, header string) (err error) {
	cm, err := nvrtcx.Compile(s.checkSource(),
		nvrtcx.WithName(checkKernel+".cu"),
		nvrtcx.WithDeviceArch(dev),
		nvrtcx.WithHeader(checkHeader, header))
	if err != nil {
		return fmt.Errorf("devlayout: compile %s check: %w", s.Name, err)
	}
	mod, err := cm.LoadModule(dev)
	if err != nil {
		return fmt.Errorf("devlayout: load %s check: %w", s.Name, err)
	}
	defer func() { err = errors.Join(err, mod.Close()) }()
	k, err := mod.Function(checkKernel)
	if err != nil {
		return fmt.Errorf("devlayout: %w", err)
	}
	n := len(s.Checks())
	a := cudamem.NewArena(dev)
	defer func() { err = errors.Join(err, a.Free()) }()
	out := cudamem.AllocIn[int64](a, "devlayout values", n)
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
		return k.Launch([3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, 0, h, []unsafe.Pointer{unsafe.Pointer(&ptr)})
	})
	if err != nil {
		return fmt.Errorf("devlayout: launch %s check: %w", s.Name, err)
	}
	if err := stream.Synchronize(context.Background()); err != nil {
		return fmt.Errorf("devlayout: run %s check: %w", s.Name, err)
	}
	got := make([]int64, n)
	if err := out.CopyToHost(got); err != nil {
		return fmt.Errorf("devlayout: %w", err)
	}
	return s.Compare(got)
}
