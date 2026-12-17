package cuda

import (
	"errors"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
)

func TestResolveArgsOwnsResult(t *testing.T) {
	args := []any{int32(1), int32(2)}
	got, err := RawKernel(1).ResolveArgs(args...)
	if err != nil {
		t.Fatal(err)
	}
	got[0] = int32(3)
	args[1] = int32(4)
	if args[0] != int32(1) || got[1] != int32(2) {
		t.Errorf("ResolveArgs shared storage with caller: args %v, result %v", args, got)
	}
}

func TestLaunchCheckOwnsArgs(t *testing.T) {
	args := []any{int32(1), int32(2)}
	stop := errors.New("stop")
	var checked []any
	l := RawKernel(1).WithCheck(func(a []any) error {
		a[0] = int32(3)
		checked = a
		return stop
	})
	if err := l.Launch(args...); err != stop {
		t.Fatalf("Launch error = %v, want %v", err, stop)
	}
	args[1] = int32(4)
	if args[0] != int32(1) || checked[1] != int32(2) {
		t.Errorf("check shared storage with caller: args %v, check %v", args, checked)
	}
}

func TestLaunchPacksCheckedArgs(t *testing.T) {
	// The last argument always stops the call before dispatch.
	args := []any{int32(1), nil}
	l := RawKernel(1).WithCheck(func(a []any) error {
		a[0] = nil
		return nil
	})
	if err := l.Launch(args...); err == nil || !strings.Contains(err.Error(), "arg 0 is nil") {
		t.Fatalf("Launch error = %v, want nil argument 0", err)
	}
	if args[0] != int32(1) {
		t.Errorf("check modified caller's slice: %v", args)
	}
}

// The device addresses, extents and scale of a resident SAXPY launch.
func saxpyArgs() []any {
	return []any{
		driver.DevicePtr(1), int64(1024), float32(2),
		driver.DevicePtr(2), int64(1024),
		driver.DevicePtr(3), int64(1024),
	}
}

func TestLaunchArgsAllocs(t *testing.T) {
	l := RawKernel(1)
	args := saxpyArgs()
	n := testing.AllocsPerRun(1000, func() {
		got, err := l.launchArgs(args)
		if err != nil || len(got) != len(args) {
			t.Fatalf("launchArgs = %v, %v", got, err)
		}
	})
	if n != 0 {
		t.Errorf("launchArgs allocated %g times, want 0", n)
	}
}

func BenchmarkLaunchArgs(b *testing.B) {
	l := RawKernel(1)
	args := saxpyArgs()
	b.ReportAllocs()
	for b.Loop() {
		if _, err := l.launchArgs(args); err != nil {
			b.Fatal(err)
		}
	}
}
