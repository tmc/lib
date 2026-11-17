package nvrtc_test

import (
	"encoding/json"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda/kernel"
)

func TestJITPublicZeroProducer(t *testing.T) {
	flags, jit := nvrtc.StripOfflineFlags([]string{"-O0"})
	if len(flags) != 0 || jit.OptLevel != 0 || !jit.OptLevelSet {
		t.Fatal(flags, jit)
	}
	// Explicit descriptor bytes are a storage fixture, not compiler output.
	art, err := kernel.NewArtifact(kernel.KindPTX, []byte("fixture ptx"), "k", kernel.Schema{}, "compute_80", kernel.WithJIT(jit))
	if err != nil {
		t.Fatal(err)
	}
	data, err := json.Marshal(art)
	if err != nil {
		t.Fatal(err)
	}
	var got kernel.Artifact
	if err := json.Unmarshal(data, &got); err != nil {
		t.Fatal(err)
	}
	opts, vals := got.JITOptions().DriverOptions()
	if !reflect.DeepEqual(opts, []driver.JITOption{driver.JITOptimizationLevel}) || !reflect.DeepEqual(vals, []uintptr{0}) {
		t.Fatal(opts, vals)
	}
	_, unset := nvrtc.StripOfflineFlags(nil)
	if opts, _ := unset.DriverOptions(); len(opts) != 0 {
		t.Fatal("unset emits an optimization option")
	}
}

func TestJITActualResolutionAndKey(t *testing.T) {
	tests := []struct {
		name    string
		opts    []nvrtc.Option
		level   uint32
		present bool
	}{
		{"unset", nil, 0, false},
		{"zero", []nvrtc.Option{nvrtc.WithJITOptions(kernel.JITOptions{OptLevelSet: true})}, 0, true},
		{"legacy4", []nvrtc.Option{nvrtc.WithJITOptions(kernel.JITOptions{OptLevel: 4})}, 4, true},
		{"marked4", []nvrtc.Option{nvrtc.WithJITOptions(kernel.JITOptions{OptLevel: 4, OptLevelSet: true})}, 4, true},
		{"offline0", []nvrtc.Option{nvrtc.WithFlag("-O0")}, 0, true},
		{"explicit0 overrides3", []nvrtc.Option{nvrtc.WithFlag("-O3"), nvrtc.WithJITOptions(kernel.JITOptions{OptLevelSet: true})}, 0, true},
		{"last offline wins", []nvrtc.Option{nvrtc.WithFlag("-O3"), nvrtc.WithFlag("-O0")}, 0, true},
	}
	keys := map[string]string{}
	for _, tc := range tests {
		jit, key, err := nvrtc.ExportJITRequest(tc.opts...)
		if err != nil || jit.OptLevel != tc.level || (jit.OptLevelSet || jit.OptLevel > 0) != tc.present {
			t.Fatal(tc.name, jit, err)
		}
		keys[tc.name] = key
	}
	if keys["unset"] == keys["zero"] || keys["zero"] == keys["legacy4"] || keys["legacy4"] != keys["marked4"] || keys["zero"] != keys["offline0"] || keys["zero"] != keys["explicit0 overrides3"] {
		t.Fatal(keys)
	}
	_, _, err := nvrtc.ExportJITRequest(nvrtc.WithJITOptions(kernel.JITOptions{OptLevel: 5}))
	if err == nil {
		t.Fatal("invalid JIT admitted")
	}
	// This public Compile call must refuse before compiler probing or caching.
	if _, err := nvrtc.Compile("fixture", nvrtc.WithNoToolkitIncludes(), nvrtc.WithJITOptions(kernel.JITOptions{OptLevel: 5})); err == nil {
		t.Fatal("invalid Compile request admitted")
	}
}

func TestJITCacheDoesNotShareMutableDescriptor(t *testing.T) {
	cm := nvrtc.ExportNewCompiledModule(nvrtc.OutputPTX, "fixture ptx", nil)
	zero := kernel.JITOptions{OptLevelSet: true}
	cm.SetJITOptions(zero)
	// The key is opaque here; this test exercises actual cache ownership.
	key := filepath.Base(t.TempDir())
	if err := nvrtc.ExportStoreCache(key, cm); err != nil {
		t.Fatal(err)
	}
	cm.SetJITOptions(kernel.JITOptions{OptLevel: 4})
	got, ok := nvrtc.ExportLookupCache(key)
	if !ok || got.JITOptions() != zero {
		t.Fatal("producer changed retained entry", got, ok)
	}
	got.SetJITOptions(kernel.JITOptions{})
	again, ok := nvrtc.ExportLookupCache(key)
	if !ok || again.JITOptions() != zero || again == got {
		t.Fatal("reader changed retained entry", again, ok)
	}
}

func TestJITActualLoadAdmission(t *testing.T) {
	cm := nvrtc.ExportNewCompiledModule(nvrtc.OutputPTX, "fixture ptx", nil)
	cm.SetJITOptions(kernel.JITOptions{OptLevel: 5})
	// These public entrypoints must refuse invalid JIT metadata before the
	// nil-device gate. No driver call can be reached by these fixtures.
	_, load := cm.Load(nil)
	_, selected := cm.LoadOutput(nil, nvrtc.OutputPTX)
	_, _, logged := cm.LoadOutputWithLog(nil, nvrtc.OutputPTX)
	for _, err := range []error{load, selected, logged} {
		if err == nil || !strings.Contains(err.Error(), "optimization level") {
			t.Fatal("load dropped JIT options or validation", err)
		}
	}
}
