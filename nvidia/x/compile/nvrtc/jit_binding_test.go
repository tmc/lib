package nvrtc_test

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda/kernel"
)

func TestJITPublicProducerManifestRoundTrip(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	c, err := nvrtc.New(nvrtc.Config{RootDir: dir})
	if err != nil {
		t.Fatal(err)
	}
	adapter := nvrtc.NewNVRTCAdapter(c)
	_, zero := nvrtc.StripOfflineFlags([]string{"-O0"})
	if !zero.OptLevelSet {
		t.Fatal("public zero producer lost presence")
	}
	levels := []kernel.JITOptions{{}, zero, {OptLevel: 4}, {OptLevel: 4, OptLevelSet: true}}
	keys := make([]string, len(levels))
	for i, jit := range levels {
		id := nvrtc.CacheCompilerIdentity{TargetArch: "compute_80", OutputKind: nvrtc.OutputPTX, JITOptions: jit}
		keys[i] = nvrtc.CompilerCacheKey("same source", id)
		// A descriptor storage fixture, with no asserted compiler provenance.
		art, err := kernel.NewArtifact(kernel.KindPTX, []byte("fixture ptx"), "k", kernel.Schema{}, "compute_80", kernel.WithJIT(jit))
		if err != nil {
			t.Fatal(err)
		}
		if err := adapter.Store(ctx, "same source", id, art); err != nil {
			t.Fatal(err)
		}
		fresh, err := nvrtc.New(nvrtc.Config{RootDir: dir})
		if err != nil {
			t.Fatal(err)
		}
		got, hit, err := nvrtc.NewNVRTCAdapter(fresh).Lookup(ctx, "same source", id)
		if err != nil || !hit || got.JITOptions() != jit {
			t.Fatal(got, hit, err)
		}
		opts, vals := got.JITOptions().DriverOptions()
		if i == 0 {
			if len(opts) != 0 {
				t.Fatal(opts)
			}
		} else if len(opts) != 1 || opts[0] != driver.JITOptimizationLevel || vals[0] != uintptr(jit.OptLevel) {
			t.Fatal(opts, vals)
		}
	}
	if keys[0] == keys[1] || keys[1] == keys[2] || keys[2] != keys[3] {
		t.Fatal(keys)
	}
}

func TestJITAdapterRejectsWrongIdentityAndTampering(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	c, err := nvrtc.New(nvrtc.Config{RootDir: dir})
	if err != nil {
		t.Fatal(err)
	}
	id := nvrtc.CacheCompilerIdentity{TargetArch: "compute_80", OutputKind: nvrtc.OutputPTX, JITOptions: kernel.JITOptions{OptLevelSet: true}}
	art, err := kernel.NewArtifact(kernel.KindPTX, []byte("fixture ptx"), "k", kernel.Schema{}, "compute_80")
	if err != nil {
		t.Fatal(err)
	}
	adapter := nvrtc.NewNVRTCAdapter(c)
	if err := adapter.Store(ctx, "source", id, art); err == nil {
		t.Fatal("unset descriptor stored for explicit zero")
	}
	entries, _ := filepath.Glob(filepath.Join(dir, "manifests", "*.manifest"))
	if len(entries) != 0 {
		t.Fatal("failed Store published manifest", entries)
	}
	spec := art.Spec()
	spec.JITOptions = id.JITOptions
	art, err = kernel.NewArtifactFromSpec(spec)
	if err != nil {
		t.Fatal(err)
	}
	if err := adapter.Store(ctx, "source", id, art); err != nil {
		t.Fatal(err)
	}
	key := nvrtc.CompilerCacheKey("source", id)
	path := filepath.Join(dir, "artifacts", key+"-"+art.Digest()+".artifact")
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var stored map[string]any
	if err := json.Unmarshal(data, &stored); err != nil {
		t.Fatal(err)
	}
	jit, ok := stored["jit_options"].(map[string]any)
	if !ok || jit["opt_level_set"] != true {
		t.Fatalf("persisted jit_options = %v, want opt_level_set", stored["jit_options"])
	}
	delete(jit, "opt_level_set") // Raw payload and its digest stay unchanged.
	data, err = json.Marshal(stored)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	fresh, err := nvrtc.New(nvrtc.Config{RootDir: dir})
	if err != nil {
		t.Fatal(err)
	}
	got, hit, err := nvrtc.NewNVRTCAdapter(fresh).Lookup(ctx, "source", id)
	if got != nil || hit || !errors.Is(err, nvrtc.ErrCorruptArtifact) {
		t.Fatal(got, hit, err)
	}
	if _, err := os.Stat(filepath.Join(dir, "manifests", key+".manifest")); !os.IsNotExist(err) {
		t.Fatal("wrong identity was not quarantined", err)
	}
	id.JITOptions.OptLevel = 5
	if _, _, err := adapter.Lookup(ctx, "source", id); err == nil {
		t.Fatal("invalid identity admitted")
	}
}
