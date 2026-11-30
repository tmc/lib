package cuda

import (
	"fmt"
	"strings"
	"testing"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
)

func TestClosedModule(t *testing.T) {
	m := new(Module)
	if err := m.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := m.Function("kernel"); err == nil {
		t.Fatal("lookup on closed module")
	}
	k := &Kernel{module: m}
	if err := k.LaunchRaw([3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, 0, 0, nil); err == nil {
		t.Fatal("launch on closed module")
	}
}

// TestLaunchRefusesLaunchRawArgs checks that Kernel.Launch, which takes
// kernel arguments only, refuses the positional call LaunchRaw takes. The
// Dim3 form packs without error, so before the check it reached the driver
// with the launch shape as the kernel's parameters.
func TestLaunchRefusesLaunchRawArgs(t *testing.T) {
	var p uint64
	ptrs := []unsafe.Pointer{unsafe.Pointer(&p)}
	tests := []struct {
		name string
		args []any
		want string // in the error; "" for none of the launch-shape errors
	}{
		{"launchraw", []any{[3]uint32{1, 1, 1}, [3]uint32{32, 1, 1}, uint32(0), driver.Stream(0), ptrs}, "grid and block"},
		{"dim3", []any{driver.Dims(1, 1, 1), driver.Dims(32, 1, 1), uint32(0), &Stream{}, uint64(7)}, "grid and block"},
		{"dim3ptr", []any{&[3]uint32{1, 1, 1}, &driver.Dim3{X: 32, Y: 1, Z: 1}, uint64(7)}, "grid and block"},
		{"stream", []any{uint64(7), &Stream{}}, "argument 1 is a stream"},
		{"rawstream", []any{driver.Stream(0)}, "argument 0 is a stream"},
		{"kernelargs", []any{driver.Dims(1, 1, 1), uint64(7)}, ""},
		{"none", nil, ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var k Kernel
			err := k.Launch(tt.args...)
			if err == nil {
				t.Fatal("launch of a zero Kernel succeeded")
			}
			if tt.want == "" {
				if !strings.Contains(err.Error(), "closed module") {
					t.Fatalf("Launch(%v) = %v, want the closed-module error", tt.args, err)
				}
				return
			}
			if !strings.Contains(err.Error(), tt.want) || !strings.Contains(err.Error(), "LaunchRaw") {
				t.Fatalf("Launch(%v) = %v, want an error naming %q and LaunchRaw", tt.args, err, tt.want)
			}
		})
	}
}

func ExampleOwnModule() {
	_, err := OwnModule(nil, 0)
	fmt.Println(err)
	// Output: cuda: nil device or module
}

func ExampleModule_Close() {
	var m Module
	fmt.Println(m.Close())
	// Output: <nil>
}

func ExampleModule_Function() {
	var m Module
	_, err := m.Function("kernel")
	fmt.Println(err)
	// Output: cuda: closed module
}

func ExampleKernel_Launch() {
	var k Kernel
	fmt.Println(k.Grid(1, 1, 1).Block(32, 1, 1).Launch())
	// Output: cudalaunch: launch kernel: cuda: closed module
}

func ExampleKernel_LaunchRaw() {
	var k Kernel
	fmt.Println(k.LaunchRaw([3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, 0, 0, nil))
	// Output: cuda: closed module
}

func TestWithGlobalClosed(t *testing.T) {
	for _, m := range []*Module{nil, {}} {
		called := false
		err := m.WithGlobal("value", func(driver.DevicePtr, uint) error { called = true; return nil })
		if err == nil || called {
			t.Fatalf("WithGlobal = %v, called %v", err, called)
		}
	}
	m := new(Module)
	if err := m.WithGlobal("", func(driver.DevicePtr, uint) error { return nil }); err == nil {
		t.Fatal("empty name accepted")
	}
	if err := m.WithGlobal("value", nil); err == nil {
		t.Fatal("nil callback accepted")
	}
}

func ExampleModule_WithGlobal() {
	var m Module
	err := m.WithGlobal("scale", func(ptr driver.DevicePtr, size uint) error {
		fmt.Println(size)
		return nil
	})
	fmt.Println(err)
	// Output: cuda: closed module
}
