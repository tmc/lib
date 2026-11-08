//go:build linux

package cuptiactivity_test

import (
	"errors"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudalock"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cuptiactivity"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

func TestNativeDriverAPIFirewall(t *testing.T) {
	if os.Getenv("CUPTI_ACTIVITY_TEST") != "1" && os.Getenv("CUDA_FIREWALL_NATIVE") != "1" {
		t.Skip("CUPTI_ACTIVITY_TEST=1 or CUDA_FIREWALL_NATIVE=1 required")
	}
	if _, err := cudalock.Inherited(os.Getenv); err != nil {
		t.Fatalf("gpu-lock required: %v", err)
	}
	version, err := cupti.GetVersion()
	if err != nil {
		t.Fatal(err)
	}
	if version < 130000 {
		t.Skipf("activity record decoding requires CUPTI 13.x; loaded version is %d", version)
	}

	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := dev.Close(); err != nil {
			t.Error(err)
		}
	}()

	cm, err := nvrtcx.Compile(`extern "C" __global__ void fw_kernel(unsigned* out) { out[0] = out[0] + 1; }`, nvrtcx.WithDeviceArch(dev), nvrtcx.WithNoCache())
	if err != nil {
		t.Fatal(err)
	}
	module, err := cm.Load(dev)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := dev.WithContext(module.Close); err != nil {
			t.Error(err)
		}
	}()
	var fn driver.Function
	if err := dev.WithContext(func() error {
		var err error
		fn, err = module.Function("fw_kernel")
		return err
	}); err != nil {
		t.Fatal(err)
	}

	mem, err := cudamem.Alloc[uint32](dev, 256)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := mem.Free(); err != nil {
			t.Error(err)
		}
	}()
	hostIn := make([]uint32, 256)
	hostOut := make([]uint32, 256)
	for i := range hostIn {
		hostIn[i] = uint32(i + 1)
	}

	runWorkload := func(getterLoops int, launches int) error {
		if err := mem.CopyFromHost(hostIn); err != nil {
			return err
		}
		if err := dev.WithContext(func() error {
			for range getterLoops {
				ctx, err := driver.CtxGetCurrent()
				if err != nil {
					return err
				}
				if _, err := driver.Device(0).Attribute(driver.DevAttrWarpSize); err != nil {
					return err
				}
				if _, err := driver.Stream(0).IsCapturing(); err != nil {
					return err
				}
				if err := ctx.SetCurrent(); err != nil {
					return err
				}
				if err := driver.CtxSetCacheConfig(driver.FuncCachePreferNone); err != nil {
					return err
				}
			}
			for range launches {
				if err := cudalaunch.Kernel(fn).Launch(mem); err != nil {
					return err
				}
			}
			return nil
		}); err != nil {
			return err
		}
		if err := mem.CopyToHost(hostOut); err != nil {
			return err
		}
		return dev.WithContext(driver.CtxSynchronize)
	}

	kinds := []cupti.ActivityKind{
		cupti.ActivityKindDriver,
		cupti.ActivityKindConcurrentKernel,
		cupti.ActivityKindMemcpy,
	}

	t.Run("default_firewall_drops_getters_setters_retains_launches_and_memcpy", func(t *testing.T) {
		sess, err := cuptiactivity.Start(cuptiactivity.Config{
			Kinds:       kinds,
			BufferBytes: 1 << 20,
			MaxBuffers:  16,
			MaxRecords:  100000,
		})
		if sess != nil {
			defer sess.Close()
		}
		if err != nil {
			t.Fatal(err)
		}
		if err := runWorkload(50, 4); err != nil {
			t.Fatal(err)
		}
		if err := sess.Close(); err != nil {
			t.Fatalf("Close() = %v", err)
		}
		r := sess.Result()
		if err := r.CheckFirewall(); err != nil {
			t.Fatalf("CheckFirewall() = %v", err)
		}
		if r.DroppedDriverAPIs == 0 {
			t.Fatalf("expected DroppedDriverAPIs > 0 with default firewall, got %+v", r)
		}
		if r.TotalDriverAPIs != r.KeptDriverAPIs+r.DroppedDriverAPIs {
			t.Fatalf("total=%d != kept=%d + dropped=%d", r.TotalDriverAPIs, r.KeptDriverAPIs, r.DroppedDriverAPIs)
		}

		keptDriverNames := make(map[string]int)
		kernelRecords := 0
		memcpyRecords := 0
		for _, rec := range r.Records {
			switch rec.Kind {
			case cupti.ActivityKindDriver:
				name := rec.Name
				if name == "" {
					name, _ = cupti.GetCallbackName(cupti.CbDomainDriverApi, rec.CallbackID)
				}
				keptDriverNames[name]++
			case cupti.ActivityKindConcurrentKernel:
				kernelRecords++
			case cupti.ActivityKindMemcpy:
				memcpyRecords++
			}
		}
		if kernelRecords < 4 || memcpyRecords < 2 {
			t.Fatalf("device records: kernels=%d memcpys=%d", kernelRecords, memcpyRecords)
		}
		launchAPIs := 0
		htodAPIs := 0
		dtohAPIs := 0
		for name, count := range keptDriverNames {
			if strings.HasPrefix(name, "cuLaunchKernel") {
				launchAPIs += count
			}
			if strings.HasPrefix(name, "cuMemcpyHtoD") {
				htodAPIs += count
			}
			if strings.HasPrefix(name, "cuMemcpyDtoH") {
				dtohAPIs += count
			}
			if strings.HasPrefix(name, "cuCtxGetCurrent") || strings.HasPrefix(name, "cuDeviceGetAttribute") ||
				strings.HasPrefix(name, "cuStreamIsCapturing") || strings.HasPrefix(name, "cuCtxSetCurrent") ||
				strings.HasPrefix(name, "cuCtxSetCacheConfig") {
				t.Errorf("getter/setter %s was not dropped (count=%d)", name, count)
			}
		}
		if launchAPIs < 4 || htodAPIs < 1 || dtohAPIs < 1 {
			t.Fatalf("launch/memcpy retention incomplete: launches=%d htod=%d dtoh=%d (names=%v)", launchAPIs, htodAPIs, dtohAPIs, keptDriverNames)
		}
		t.Logf("default firewall: total=%d kept=%d dropped=%d launches=%d htod=%d dtoh=%d",
			r.TotalDriverAPIs, r.KeptDriverAPIs, r.DroppedDriverAPIs, launchAPIs, htodAPIs, dtohAPIs)
	})

	t.Run("ordered_override_rule", func(t *testing.T) {
		fw := &cuptiactivity.DriverAPIFirewall{
			Rules: []cuptiactivity.FirewallRule{
				{
					Op:         cuptiactivity.FirewallExclude,
					Categories: []cuptiactivity.DriverAPICategory{cuptiactivity.CategoryGetters, cuptiactivity.CategorySetters},
				},
				{
					Op:    cuptiactivity.FirewallInclude,
					Names: []string{"cuStreamIsCapturing*"},
				},
			},
		}
		sess, err := cuptiactivity.Start(cuptiactivity.Config{
			Kinds:       kinds,
			BufferBytes: 1 << 20,
			MaxBuffers:  16,
			MaxRecords:  100000,
			Firewall:    fw,
		})
		if sess != nil {
			defer sess.Close()
		}
		if err != nil {
			t.Fatal(err)
		}
		if err := runWorkload(20, 2); err != nil {
			t.Fatal(err)
		}
		if err := sess.Close(); err != nil {
			t.Fatal(err)
		}
		r := sess.Result()
		kept := make(map[string]int)
		for _, rec := range r.Records {
			if rec.Kind == cupti.ActivityKindDriver {
				kept[rec.Name]++
			}
		}
		hasCapturing := false
		for name, count := range kept {
			if strings.HasPrefix(name, "cuStreamIsCapturing") && count >= 20 {
				hasCapturing = true
			}
			if strings.HasPrefix(name, "cuCtxGetCurrent") {
				t.Errorf("cuCtxGetCurrent should remain excluded, got %d", count)
			}
		}
		if !hasCapturing {
			t.Fatalf("expected cuStreamIsCapturing to be re-included by ordered rule, got %v", kept)
		}
	})

	t.Run("blind_firewall_control", func(t *testing.T) {
		blind := &cuptiactivity.DriverAPIFirewall{
			Rules: []cuptiactivity.FirewallRule{
				{Op: cuptiactivity.FirewallExclude},
			},
		}
		sess, err := cuptiactivity.Start(cuptiactivity.Config{
			Kinds:       kinds,
			BufferBytes: 1 << 20,
			MaxBuffers:  16,
			MaxRecords:  100000,
			Firewall:    blind,
		})
		if sess != nil {
			defer sess.Close()
		}
		if err != nil {
			t.Fatal(err)
		}
		if err := runWorkload(10, 2); err != nil {
			t.Fatal(err)
		}
		closeErr := sess.Close()
		if !errors.Is(closeErr, cuptiactivity.ErrBlindAPIFirewall) {
			t.Fatalf("Close() = %v, want %v", closeErr, cuptiactivity.ErrBlindAPIFirewall)
		}
		r := sess.Result()
		if !errors.Is(r.FirstError, cuptiactivity.ErrBlindAPIFirewall) {
			t.Fatalf("Result().FirstError = %v, want %v", r.FirstError, cuptiactivity.ErrBlindAPIFirewall)
		}
		if err := r.CheckFirewall(); !errors.Is(err, cuptiactivity.ErrBlindAPIFirewall) {
			t.Fatalf("Result().CheckFirewall() = %v, want %v", err, cuptiactivity.ErrBlindAPIFirewall)
		}
		if r.KeptDriverAPIs != 0 || r.DroppedDriverAPIs == 0 {
			t.Fatalf("blind result stats: total=%d kept=%d dropped=%d", r.TotalDriverAPIs, r.KeptDriverAPIs, r.DroppedDriverAPIs)
		}
		t.Logf("blind firewall control passed: total=%d kept=%d dropped=%d err=%v",
			r.TotalDriverAPIs, r.KeptDriverAPIs, r.DroppedDriverAPIs, closeErr)
	})

	t.Run("abba_and_aa_overhead", func(t *testing.T) {
		const (
			pairs       = 20
			getterLoops = 200
			launches    = 4
		)
		type sample struct {
			wallNs     uint64
			callbackNs uint64
			totalAPI   uint64
			keptAPI    uint64
			droppedAPI uint64
			records    int
		}
		measureTrial := func(unfiltered bool) sample {
			sess, err := cuptiactivity.Start(cuptiactivity.Config{
				Kinds:                kinds,
				BufferBytes:          1 << 20,
				MaxBuffers:           16,
				MaxRecords:           100000,
				UnfilteredDriverAPIs: unfiltered,
			})
			if err != nil {
				t.Fatal(err)
			}
			t0 := time.Now()
			if err := runWorkload(getterLoops, launches); err != nil {
				sess.Close()
				t.Fatal(err)
			}
			if err := sess.Close(); err != nil {
				t.Fatal(err)
			}
			wall := uint64(time.Since(t0).Nanoseconds())
			r := sess.Result()
			return sample{
				wallNs:     wall,
				callbackNs: r.CallbackNanos,
				totalAPI:   r.TotalDriverAPIs,
				keptAPI:    r.KeptDriverAPIs,
				droppedAPI: r.DroppedDriverAPIs,
				records:    len(r.Records),
			}
		}

		// Warmup
		_ = measureTrial(true)
		_ = measureTrial(false)

		// ABBA (N = 20): A = unfiltered ("before"), B = default firewall ("after")
		var abbaUnfiltered, abbaFiltered []sample
		for i := range pairs {
			if i%2 == 0 {
				abbaUnfiltered = append(abbaUnfiltered, measureTrial(true))
				abbaFiltered = append(abbaFiltered, measureTrial(false))
			} else {
				abbaFiltered = append(abbaFiltered, measureTrial(false))
				abbaUnfiltered = append(abbaUnfiltered, measureTrial(true))
			}
		}

		// A/A (N = 20): both arms use default firewall
		var aaArm1, aaArm2 []sample
		for i := range pairs {
			if i%2 == 0 {
				aaArm1 = append(aaArm1, measureTrial(false))
				aaArm2 = append(aaArm2, measureTrial(false))
			} else {
				aaArm2 = append(aaArm2, measureTrial(false))
				aaArm1 = append(aaArm1, measureTrial(false))
			}
		}

		medianNs := func(samples []sample, sel func(sample) uint64) uint64 {
			vals := make([]uint64, len(samples))
			for i, s := range samples {
				vals[i] = sel(s)
			}
			slices.Sort(vals)
			return vals[len(vals)/2]
		}

		beforeCb := medianNs(abbaUnfiltered, func(s sample) uint64 { return s.callbackNs })
		afterCb := medianNs(abbaFiltered, func(s sample) uint64 { return s.callbackNs })
		beforeWall := medianNs(abbaUnfiltered, func(s sample) uint64 { return s.wallNs })
		afterWall := medianNs(abbaFiltered, func(s sample) uint64 { return s.wallNs })

		aa1Cb := medianNs(aaArm1, func(s sample) uint64 { return s.callbackNs })
		aa2Cb := medianNs(aaArm2, func(s sample) uint64 { return s.callbackNs })
		aa1Wall := medianNs(aaArm1, func(s sample) uint64 { return s.wallNs })
		aa2Wall := medianNs(aaArm2, func(s sample) uint64 { return s.wallNs })

		b0 := abbaUnfiltered[0]
		a0 := abbaFiltered[0]
		cbDeltaPct := 100.0 * (float64(afterCb) - float64(beforeCb)) / float64(beforeCb)
		wallDeltaPct := 100.0 * (float64(afterWall) - float64(beforeWall)) / float64(beforeWall)
		aaCbDeltaPct := 100.0 * (float64(aa2Cb) - float64(aa1Cb)) / float64(aa1Cb)
		aaWallDeltaPct := 100.0 * (float64(aa2Wall) - float64(aa1Wall)) / float64(aa1Wall)

		t.Logf("BEFORE (unfiltered): total_apis=%d kept_apis=%d dropped_apis=%d total_records=%d median_callback_ns=%d median_wall_ns=%d",
			b0.totalAPI, b0.keptAPI, b0.droppedAPI, b0.records, beforeCb, beforeWall)
		t.Logf("AFTER (default firewall): total_apis=%d kept_apis=%d dropped_apis=%d total_records=%d median_callback_ns=%d median_wall_ns=%d",
			a0.totalAPI, a0.keptAPI, a0.droppedAPI, a0.records, afterCb, afterWall)
		t.Logf("ABBA (N=%d): callback_delta=%+d ns (%.2f%%) wall_delta=%+d ns (%.2f%%)",
			pairs, int64(afterCb)-int64(beforeCb), cbDeltaPct, int64(afterWall)-int64(beforeWall), wallDeltaPct)
		t.Logf("A/A  (N=%d): arm1_cb_ns=%d arm2_cb_ns=%d cb_delta=%.2f%% arm1_wall_ns=%d arm2_wall_ns=%d wall_delta=%.2f%%",
			pairs, aa1Cb, aa2Cb, aaCbDeltaPct, aa1Wall, aa2Wall, aaWallDeltaPct)
	})
}
