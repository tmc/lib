// SPDX-License-Identifier: Apache-2.0

package quant

import (
	"context"
	"errors"
	"fmt"
	"os"
	"slices"
	"strconv"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	rawnvrtc "github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/kernel"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
)

// A nativeRig is a leased device and stream for a native test. Resources
// registered with onCleanup are released in reverse order after the stream
// drains.
type nativeRig struct {
	t      *testing.T
	dev    *cuda.Device
	stream *cuda.Stream
	target string
	state  string // device, driver, NVRTC and lease, for the log
	frees  []func() error
}

// newNativeRig skips t unless CUDAQUANT_NATIVE=1 and gate=1, then leases
// the device CUDAQUANT_DEVICE, which must match CUDAQUANT_TARGET. The skip
// message says what did not run: a skip is not a pass.
func newNativeRig(t *testing.T, gate, what string) *nativeRig {
	t.Helper()
	if os.Getenv("CUDAQUANT_NATIVE") != "1" || os.Getenv(gate) != "1" {
		t.Skipf("%s NOT RUN: needs CUDAQUANT_NATIVE=1 %s=1 CUDAQUANT_TARGET CUDAQUANT_DEVICE on a GPU host; this skip is not a pass", what, gate)
	}
	target := os.Getenv("CUDAQUANT_TARGET")
	if _, _, ok := normNativeCapability(target); !ok {
		t.Fatal("CUDAQUANT_TARGET must name sm_90, sm_90a, sm_100a or sm_121a")
	}
	ordinal, err := strconv.Atoi(os.Getenv("CUDAQUANT_DEVICE"))
	if err != nil || ordinal < 0 {
		t.Fatal("CUDAQUANT_DEVICE must name an explicit ordinal")
	}
	lockCtx, cancel := context.WithTimeout(context.Background(), time.Minute)
	defer cancel()
	lease, err := lock.Acquire(lockCtx, lock.WithLabel(t.Name()))
	if err != nil {
		t.Fatal(err)
	}
	r := &nativeRig{t: t, target: target}
	t.Cleanup(func() {
		if r.stream != nil {
			ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
			defer cancel()
			if err := r.stream.Synchronize(ctx); err != nil {
				t.Errorf("retain native resources after wait failure: %v", err)
				return
			}
		}
		var err error
		for _, free := range slices.Backward(r.frees) {
			err = errors.Join(err, free())
		}
		if r.stream != nil {
			err = errors.Join(err, r.stream.Close())
		}
		if r.dev != nil {
			err = errors.Join(err, r.dev.Close())
		}
		if err := errors.Join(err, lease.Release()); err != nil {
			t.Error(err)
		}
	})
	if r.dev, err = cuda.NewDevice(ordinal); err != nil {
		t.Fatal(err)
	}
	major, minor, err := r.dev.ComputeCapability()
	if err != nil {
		t.Fatal(err)
	}
	if !normNativeDeviceMatches(target, major, minor) {
		t.Fatalf("device SM%d%d differs from %s", major, minor, target)
	}
	if r.stream, err = r.dev.NewStream(); err != nil {
		t.Fatal(err)
	}
	version, err := driver.DriverGetVersion()
	if err != nil {
		t.Fatal(err)
	}
	rtcMajor, rtcMinor, err := rawnvrtc.Version()
	if err != nil {
		t.Fatal(err)
	}
	uuid, err := r.dev.Raw().Uuid()
	if err != nil {
		t.Fatal(err)
	}
	r.state = fmt.Sprintf("device=%d uuid=%v target=%s driver=%d nvrtc=%d.%d", ordinal, uuid, target, version, rtcMajor, rtcMinor)
	t.Logf("%s lease=%+v", r.state, lease.Owner())
	return r
}

// onCleanup registers free to run at cleanup, after the stream drains.
func (r *nativeRig) onCleanup(free func() error) { r.frees = append(r.frees, free) }

// kernel compiles src for the rig's target and returns entry and the PTX
// NVRTC produced alongside the CUBIN.
func (r *nativeRig) kernel(src, entry string, schema kernel.Schema) (*cuda.Kernel, string) {
	r.t.Helper()
	cm, err := nvrtc.Compile(src,
		nvrtc.WithPhysicalArchTarget(r.target),
		nvrtc.WithStandard("c++17"),
		nvrtc.WithOutput(nvrtc.OutputCUBIN),
	)
	if err != nil {
		r.t.Fatalf("compile %s: %v", entry, err)
	}
	art, err := cm.ToArtifact(entry, schema, r.target)
	if err != nil {
		r.t.Fatalf("%s artifact: %v", entry, err)
	}
	raw, err := art.Load(r.dev)
	if err != nil {
		r.t.Fatalf("load %s: %v", entry, err)
	}
	mod, err := cuda.OwnModule(r.dev, raw)
	if err != nil {
		_ = r.dev.WithContext(func() error { return raw.Close() })
		r.t.Fatalf("own %s module: %v", entry, err)
	}
	r.onCleanup(mod.Close)
	fn, err := mod.Function(entry)
	if err != nil {
		r.t.Fatalf("resolve %s: %v", entry, err)
	}
	return fn, cm.PTX()
}
