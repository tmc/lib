// SPDX-License-Identifier: Apache-2.0

package nvrtc_test

import (
	"context"
	"errors"
	"fmt"
	"os"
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

func TestVerifyLoadedArtifactClosedGateControl(t *testing.T) {
	ctx := context.Background()
	cache, err := nvrtc.New(nvrtc.Config{RootDir: t.TempDir()})
	if err != nil {
		t.Fatalf("New: %v", err)
	}

	jit := kernel.JITOptions{
		ThreadsPerBlock: 128,
		MaxRegisters:    64,
	}
	primary := newLoadedVerifyTestArtifact(t, "vec_add_primary", "sm_90a", jit)
	fallback := newLoadedVerifyTestArtifact(t, "vec_add_fallback", "sm_90a", kernel.JITOptions{
		ThreadsPerBlock: 128,
		MaxRegisters:    32,
	})

	const key = "vec_add_native_control"
	if err := cache.PutArtifact(ctx, key, primary); err != nil {
		t.Fatalf("PutArtifact: %v", err)
	}

	summary := nvrtc.LoadedModuleSummary{
		Kind:       kernel.KindPTX,
		RawImage:   primary.Bytes(),
		EntryPoint: "vec_add_primary",
		Target:     "sm_90a",
		Launch: nvrtc.LaunchContract{
			BlockThreads: [3]uint32{128, 1, 1},
			MaxRegisters: 64,
		},
	}

	rep, err := cache.GetAndVerifyLoaded(ctx, key, summary, fallback)
	if err != nil {
		t.Fatalf("GetAndVerifyLoaded valid: %v", err)
	}
	if !rep.Verified || rep.UsedFallback {
		t.Fatalf("GetAndVerifyLoaded valid report = %+v, want Verified=true UsedFallback=false", rep)
	}
	if rep.ActiveArtifact == nil || rep.ActiveArtifact.Digest() != primary.Digest() {
		t.Fatalf("ActiveArtifact = %v, want digest %s", rep.ActiveArtifact, primary.Digest())
	}

	corrupted := summary
	corruptedRaw := primary.Bytes()
	corruptedRaw[len(corruptedRaw)-1] ^= 0xff
	corrupted.RawImage = corruptedRaw

	rep, err = cache.GetAndVerifyLoaded(ctx, key, corrupted, fallback)
	if !errors.Is(err, nvrtc.ErrCorruptArtifact) {
		t.Fatalf("GetAndVerifyLoaded corrupted err = %v, want ErrCorruptArtifact", err)
	}
	if rep.Verified {
		t.Fatalf("Verified = true on corrupted image")
	}
	if !rep.UsedFallback || rep.ActiveArtifact != fallback {
		t.Fatalf("corrupted fallback report = %+v, want UsedFallback=true and ActiveArtifact=fallback", rep)
	}
}

func TestNativeVerifyLoadedArtifact(t *testing.T) {
	if os.Getenv("CUDACACHE_NATIVE_VERIFY") != "1" {
		t.Skip("native qualification pending: CUDACACHE_NATIVE_VERIFY=1 required")
	}
	ordinal := 0
	if rawOrd := os.Getenv("CUDACACHE_DEVICE"); rawOrd != "" {
		parsed, err := strconv.Atoi(rawOrd)
		if err != nil || parsed < 0 {
			t.Fatalf("invalid CUDACACHE_DEVICE %q", rawOrd)
		}
		ordinal = parsed
	}

	lockCtx, cancelLock := context.WithTimeout(context.Background(), time.Minute)
	defer cancelLock()
	lease, err := lock.Acquire(lockCtx, lock.WithLabel(t.Name()))
	if err != nil {
		t.Fatal(err)
	}

	var dev *cuda.Device
	var rawMod driver.Module
	var mod *cuda.Module
	t.Cleanup(func() {
		if mod != nil {
			if err := mod.Close(); err != nil {
				t.Error(err)
				return
			}
		}
		if rawMod != 0 && dev != nil {
			if err := dev.WithContext(func() error {
				if err := rawMod.Close(); err != nil {
					return err
				}
				rawMod = 0
				return nil
			}); err != nil {
				t.Error(err)
				return
			}
		}
		if dev != nil {
			if err := dev.Close(); err != nil {
				t.Error(err)
				return
			}
		}
		if err := lease.Release(); err != nil {
			t.Error(err)
		}
	})

	dev, err = cuda.NewDevice(ordinal)
	if err != nil {
		t.Fatal(err)
	}
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatal(err)
	}
	target := os.Getenv("CUDACACHE_TARGET")
	if target == "" {
		target = fmt.Sprintf("sm_%d%d", major, minor)
		if (major == 9 && minor == 0) || (major == 10 && minor == 0) || (major == 12 && minor == 1) {
			target += "a"
		}
	}

	const vecAddSource = `
extern "C" __global__ void cudacache_vec_add(const float* a, const float* b, float* out, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = a[i] + b[i];
    }
}
extern "C" __global__ void cudacache_vec_add_fallback(const float* a, const float* b, float* out, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = a[i] + b[i];
    }
}
`
	cm, err := nvrtc.Compile(
		vecAddSource,
		nvrtc.WithPhysicalArchTarget(target),
		nvrtc.WithStandard("c++17"),
		nvrtc.WithOutput(nvrtc.OutputCUBIN),
	)
	if err != nil {
		t.Fatalf("nvrtcx.Compile: %v", err)
	}
	schema, err := kernel.NewSchema(
		kernel.Param{Name: "a", Type: "ptr", IsPointer: true},
		kernel.Param{Name: "b", Type: "ptr", IsPointer: true},
		kernel.Param{Name: "out", Type: "ptr", IsPointer: true},
		kernel.Param{Name: "n", Type: "u32"},
	)
	if err != nil {
		t.Fatalf("NewSchema: %v", err)
	}
	primary, err := cm.ToArtifact("cudacache_vec_add", schema, target)
	if err != nil {
		t.Fatalf("ToArtifact primary: %v", err)
	}
	fallback, err := cm.ToArtifact("cudacache_vec_add_fallback", schema, target)
	if err != nil {
		t.Fatalf("ToArtifact fallback: %v", err)
	}

	cache, err := nvrtc.New(nvrtc.Config{RootDir: t.TempDir()})
	if err != nil {
		t.Fatalf("cudacache.New: %v", err)
	}
	ctx := context.Background()
	const cacheKey = "cudacache_vec_add_native"
	if err := cache.PutArtifact(ctx, cacheKey, primary); err != nil {
		t.Fatalf("PutArtifact: %v", err)
	}

	rawMod, err = primary.Load(dev)
	if err != nil {
		t.Fatalf("primary.Load: %v", err)
	}
	mod, err = cuda.OwnModule(dev, rawMod)
	if err != nil {
		t.Fatalf("OwnModule: %v", err)
	}
	rawMod = 0
	if _, err := mod.Function(primary.EntryPoint()); err != nil {
		t.Fatalf("mod.Function(%q): %v", primary.EntryPoint(), err)
	}

	drvVer, err := driver.DriverGetVersion()
	if err != nil {
		t.Fatalf("DriverGetVersion: %v", err)
	}
	rtcMaj, rtcMin, err := rawnvrtc.Version()
	if err != nil {
		t.Fatalf("nvrtc.Version: %v", err)
	}
	t.Logf("device=%d target=%s driver=%d nvrtc=%d.%d digest=%s lease=%+v",
		ordinal, target, drvVer, rtcMaj, rtcMin, primary.Digest(), lease.Owner())

	loaded := nvrtc.LoadedModuleSummary{
		Kind:       primary.Kind(),
		RawImage:   primary.Bytes(),
		EntryPoint: primary.EntryPoint(),
		Target:     target,
		Launch: nvrtc.LaunchContract{
			BlockThreads: [3]uint32{128, 1, 1},
		},
	}

	// 1. Positive match succeeds with UsedFallback == false.
	rep, err := cache.GetAndVerifyLoaded(ctx, cacheKey, loaded, fallback)
	if err != nil {
		t.Fatalf("GetAndVerifyLoaded positive match: %v", err)
	}
	if !rep.Verified || rep.UsedFallback {
		t.Fatalf("GetAndVerifyLoaded positive report = %+v, want Verified=true UsedFallback=false", rep)
	}
	if rep.ActiveArtifact == nil || rep.ActiveArtifact.Digest() != primary.Digest() {
		t.Fatalf("ActiveArtifact = %v, want digest %s", rep.ActiveArtifact, primary.Digest())
	}

	// 2. Corrupted raw image with fallback returns ErrCorruptArtifact and UsedFallback == true.
	corrupted := loaded
	corruptedImage := primary.Bytes()
	corruptedImage[len(corruptedImage)-1] ^= 0xff
	corrupted.RawImage = corruptedImage

	rep, err = cache.GetAndVerifyLoaded(ctx, cacheKey, corrupted, fallback)
	if !errors.Is(err, nvrtc.ErrCorruptArtifact) {
		t.Fatalf("GetAndVerifyLoaded corrupted err = %v, want ErrCorruptArtifact", err)
	}
	if rep.Verified {
		t.Fatalf("Verified = true on corrupted image")
	}
	if !rep.UsedFallback || rep.ActiveArtifact != fallback {
		t.Fatalf("corrupted fallback report = %+v, want UsedFallback=true and ActiveArtifact=fallback", rep)
	}
}
