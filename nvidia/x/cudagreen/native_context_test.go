package cudagreen

import (
	"runtime"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
)

// TestNativeProbeRestoresContext checks that [Partitions.Verify] and
// [GroupSMs] leave the thread's current context as they found it. Each
// runs the probe in a green context that is destroyed before it returns;
// left current, that context makes the next cuCtxSetCurrent, such as the
// one [cuda.Device.WithContext] makes on its way out, fault. It runs only
// with CUDA_GREEN_NATIVE=1 and an inherited GPU lock.
func TestNativeProbeRestoresContext(t *testing.T) {
	dev, _, _, g := nativeDevice(t)
	primary, err := dev.PrimaryCtxRetain()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { dev.PrimaryCtxRelease() })
	cdev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { cdev.Close() })

	check := func(t *testing.T, fn func() error) {
		t.Helper()
		// A subtest runs on its own goroutine; keep this check on one thread.
		runtime.LockOSThread()
		defer runtime.UnlockOSThread()
		if err := primary.SetCurrent(); err != nil {
			t.Fatal(err)
		}
		if err := fn(); err != nil {
			t.Fatal(err)
		}
		cur, err := driver.CtxGetCurrent()
		if err != nil {
			t.Fatal(err)
		}
		if cur != primary {
			t.Fatalf("current context %#x after probe, want primary %#x", cur, primary)
		}
		if err := cdev.WithContext(func() error { return nil }); err != nil {
			t.Fatalf("WithContext after probe: %v", err)
		}
	}
	t.Run("Verify", func(t *testing.T) {
		check(t, func() error {
			p, err := OpenGroups(dev, g, [][]int{{0}})
			if err != nil {
				return err
			}
			_, err = p.Verify(0)
			if cerr := p.Close(); err == nil {
				err = cerr
			}
			return err
		})
	})
	t.Run("GroupSMs", func(t *testing.T) {
		check(t, func() error {
			_, err := GroupSMs(dev, g)
			return err
		})
	})
}
