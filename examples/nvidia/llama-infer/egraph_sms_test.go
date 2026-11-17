package main

import (
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	cudalower "github.com/tmc/lib/nvidia/x/ir/lower"
)

// smsTestModel is a small Llama whose decode projections are skinny gemms.
var smsTestModel = ModelConfig{
	ModelType:         "llama",
	HiddenSize:        256,
	IntermediateSize:  256,
	NumHiddenLayers:   2,
	NumAttentionHeads: 4,
	NumKeyValueHeads:  1,
	VocabSize:         256,
	RmsNormEps:        1e-5,
	RopeTheta:         10000,
	MaxSeqLen:         64,
}

// TestCrossLayerDecodeSMs checks that the cross-layer megakernel's skinny
// gemms take the device's SM count, and that a build without one is
// refused.
func TestCrossLayerDecodeSMs(t *testing.T) {
	for _, sms := range []int{0, 20, 48} {
		cfg := smsTestModel
		plan, _, err := buildCrossLayerDecodeMegakernel(&cfg, true, 0, 1, 1, "sm_121a", sms)
		if sms == 0 {
			if err == nil || !strings.Contains(err.Error(), "no SM count") {
				t.Errorf("SMs 0: error %v, want no SM count", err)
			}
			continue
		}
		if err != nil {
			t.Fatalf("SMs %d: %v", sms, err)
		}
		if plan.SMs != sms {
			t.Errorf("SMs %d: plan has %d SMs", sms, plan.SMs)
		}
		n := 0
		for _, k := range plan.Kernels {
			if k.GEMM == nil {
				continue
			}
			n++
			if k.GEMM.SMs != sms {
				t.Errorf("SMs %d: %s has %d SMs", sms, k.GEMM.Name, k.GEMM.SMs)
			}
		}
		if n == 0 {
			t.Errorf("SMs %d: no skinny gemms", sms)
		}
	}
}

// TestAutonomousDecodeEngineSMs checks that the engine's plans take the
// device's SM count, and that it refuses a config without one.
func TestAutonomousDecodeEngineSMs(t *testing.T) {
	cfg := smsTestModel
	_, err := NewAutonomousDecodeEngine(AutonomousDecodeConfig{Model: &cfg, QKVBias: true, Target: "sm_121a"})
	if err == nil || !strings.Contains(err.Error(), "no device SM count") {
		t.Errorf("NewAutonomousDecodeEngine without SMs: error %v, want no device SM count", err)
	}
	e, err := NewAutonomousDecodeEngine(AutonomousDecodeConfig{Model: &cfg, QKVBias: true, Target: "sm_121a", Buckets: []int{2}, DeviceSMs: 20})
	if err != nil {
		t.Fatal(err)
	}
	plans := map[string]*cudalower.Plan{
		"layer L post":      e.LayerLPostPlan,
		"next layer attnIn": e.LayerNextAttnInPlan,
		"cross-layer":       e.CrossLayerPlan,
		"bucket 2":          e.BucketPlans[2],
	}
	for name, p := range plans {
		if p == nil || p.SMs != 20 {
			t.Errorf("%s plan: %+v, want 20 SMs", name, p)
		}
	}
}

// TestLlamaBundleSMs checks that a bundle is built for a stated SM count,
// records it, and that a bundle recording none does not load.
func TestLlamaBundleSMs(t *testing.T) {
	dir := t.TempDir()
	cfg := smsTestModel
	bundle := func(sms int) (*LlamaAOTBundleManifest, string, error) {
		path := filepath.Join(dir, "b.egbundle")
		m, err := BuildAndExportLlamaBundle(LlamaAOTBundleConfig{
			Model: &cfg, QKVBias: true, LayerL: 0, LayerNext: 1, Buckets: []int{1},
			Arch: "sm_121a", DeviceSMs: sms, DriverVersion: "580.173.02", CUDAVersion: "13.0", WeightDigest: "sms_test",
		}, path)
		return m, path, err
	}
	if _, _, err := bundle(0); err == nil || !strings.Contains(err.Error(), "no device SM count") {
		t.Errorf("bundle without SMs: error %v, want no device SM count", err)
	}
	m, path, err := bundle(48)
	if err != nil {
		t.Fatal(err)
	}
	if m.SMs != 48 {
		t.Errorf("manifest SMs %d, want 48", m.SMs)
	}
	loaded, _, err := LoadVerifiedLlamaBundle(path)
	if err != nil {
		t.Fatal(err)
	}
	if loaded.SMs != 48 {
		t.Errorf("loaded manifest SMs %d, want 48", loaded.SMs)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if bytes.Count(data, []byte(`"sms": 48`)) != 1 {
		t.Fatalf("bundle has %d \"sms\": 48 fields, want 1", bytes.Count(data, []byte(`"sms": 48`)))
	}
	// Keep the manifest length, which the archive header records.
	none := filepath.Join(dir, "none.egbundle")
	if err := os.WriteFile(none, bytes.Replace(data, []byte(`"sms": 48`), []byte(`"sms":  0`), 1), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, _, err := LoadVerifiedLlamaBundle(none); err == nil || !strings.Contains(err.Error(), "no SM count") {
		t.Errorf("load of a bundle recording no SM count: error %v, want no SM count", err)
	}
}

// TestLlamaBundleSMsSource checks that a tcgen05 bundle's sources follow
// its SM count: the skinny gemms of more than 512 columns that the
// cross-layer fusion makes from its tcgen05 gemms choose their rows per
// block from it.
func TestLlamaBundleSMsSource(t *testing.T) {
	dir := t.TempDir()
	cfg := smsTestModel
	cfg.HiddenSize, cfg.IntermediateSize, cfg.NumAttentionHeads, cfg.NumKeyValueHeads = 1024, 1024, 16, 4
	src := func(sms int) string {
		m, err := BuildAndExportLlamaBundle(LlamaAOTBundleConfig{
			Model: &cfg, QKVBias: true, LayerL: 0, LayerNext: 1, Buckets: []int{1},
			Arch: "sm_100a", DeviceSMs: sms, DriverVersion: "580.173.02", CUDAVersion: "13.0", WeightDigest: "sms_test",
		}, filepath.Join(dir, fmt.Sprintf("b%d.egbundle", sms)))
		if err != nil {
			t.Fatal(err)
		}
		return m.Buckets[0].CUDASource
	}
	if src(20) == src(148) {
		t.Error("sm_100a bundles for 20 and 148 SMs have the same source")
	}
}
