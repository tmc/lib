package dfly

import (
	"bytes"
	"encoding/json"
	"math"

	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	st "github.com/tmc/lib/nvidia/x/host/safetensors"
)

var oracleDir = os.Getenv("DFLY2_ORACLE_DIR")

func external(t *testing.T, name string) []byte {
	t.Helper()
	if oracleDir == "" {
		t.Skip("set DFLY2_ORACLE_DIR to run external dfly2 fixture tests")
	}
	data, err := os.ReadFile(filepath.Join(oracleDir, name))
	if os.IsNotExist(err) {
		t.Skipf("external fixture %s unavailable", name)
	}
	if err != nil {
		t.Fatal(err)
	}
	return data
}

func TestExportIndex(t *testing.T) {
	c, err := ParseConfig(external(t, "metadata/draft.config.json"))
	if err != nil {
		t.Fatal(err)
	}
	index := external(t, "metadata/draft.safetensors.index.json")
	if err := ValidateIndex(c, index); err != nil {
		t.Fatal(err)
	}
	var heads map[string]struct {
		Dtype st.Dtype
		Shape []int
		Shard string
	}
	if err := json.Unmarshal(external(t, "metadata/draft.headers.json"), &heads); err != nil {
		t.Fatal(err)
	}
	specs, err := c.specs()
	if err != nil {
		t.Fatal(err)
	}
	if len(heads) != 2392 || len(specs) != len(heads) {
		t.Fatalf("header count %d vs spec count %d", len(heads), len(specs))
	}
	for name, h := range heads {
		s := specs[name]
		if s.dtype != h.Dtype || s.shard != h.Shard || !slices.Equal(s.shape, h.Shape) {
			t.Errorf("%s spec %+v != header %+v", name, s, h)
		}
	}
}

func TestOracleCheckpoint(t *testing.T) {
	c, err := ParseConfig(external(t, "oracle/config.json"))
	if err != nil {
		t.Fatal(err)
	}
	cp, err := Open(c, filepath.Join(oracleDir, "oracle/weights.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	defer cp.Close()
	if _, err := cp.Tensor("layers.0.self_attn.wkv.weight"); err != nil {
		t.Fatal(err)
	}
}

func tinyConfig() Config {
	return Config{
		ModelType: "dfly2", ModelArch: "dflash", LayerArch: "dflash", AttentionType: "dsv41_mla", DraftMLPType: "moe", MoERouterScoreFunc: "sqrtsoftplus",
		MTPFusion: "slot0", EnableHiddenCorrection: true, AttentiveCorrection: true, EnableConfidenceHead: true, ConfidenceOnPrenormHidden: true,
		MoERouterEnableExpertBias: true, RouteNorm: true, SharedExpertSwigluClamp: true, NumSharedExperts: 1, DSABackend: "torch",
		AttentiveCorrectionBlockKeys: true, AttentiveCorrectionBlockMode: "gated", AttentiveCorrectionBlockKVIn: "hidden_embed",
		HiddenSize: 4, NumHiddenLayers: 3, NumAttentionHeads: 1, HeadDim: 2, QKRopeHeadDim: 2, QLoRARank: 2, OLoRARank: 1, OGroups: 1,
		NumExperts: 3, NumExpertsPerTok: 3, MoEIntermediateSize: 2, HCMult: 4, HCSinkhornIters: 20, HCEps: 1e-6, RMSNormEps: 1e-20,
		VocabSize: 8, BlockSize: 6, MaskTokenID: 7, SwigluLimit: 10, RouterScalingFactor: 1.5, MaxPositionEmbeddings: 64, OriginalSeqLen: 32,
		RopeTheta: 160000, RopeFactor: 16, BetaFast: 32, BetaSlow: 1, TargetHiddenSize: 4, TargetNumHiddenLayers: 4,
		TargetLayerIDs: []int{0}, NumTargetLayers: 1, TargetIndexLayer: []int{0, 1, 2}, TargetKVLayers: []int{0, 1, 2}, TargetIndexTopk: 2,
		ContextLocalWindow: 2, HiddenCorrectionIntermediateSize: 4, AttentiveCorrectionSourceLayer: -1,
	}
}

func TestStrictConfigAndHeader(t *testing.T) {
	c := tinyConfig()
	raw, err := json.Marshal(c)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := ParseConfig(raw); err != nil {
		t.Fatal(err)
	}
	bad := append([]byte(`{"unknown":1,`), raw[1:]...)
	if _, err := ParseConfig(bad); err == nil {
		t.Fatal("accepted unknown field")
	}
	spec, err := c.specs()
	if err != nil {
		t.Fatal(err)
	}
	var tensors []st.Tensor
	for k, v := range spec {
		n := v.dtype.Size()
		for _, d := range v.shape {
			n *= d
		}
		tensors = append(tensors, st.Tensor{Name: k, Dtype: v.dtype, Shape: v.shape, Data: make([]byte, n)})
	}
	p := filepath.Join(t.TempDir(), "weights.safetensors")
	if err := st.WriteFile(p, tensors, nil); err != nil {
		t.Fatal(err)
	}
	cp, err := Open(c, p)
	if err != nil {
		t.Fatal(err)
	}
	w, err := cp.Tensor("mtp_fusion.gate")
	if err != nil || !bytes.Equal(w.Data, make([]byte, 16)) {
		t.Fatalf("read weight: %v, %v", w, err)
	}
	if err := cp.Close(); err != nil {
		t.Fatal(err)
	}
	tensors[0].Shape = []int{len(tensors[0].Data) / tensors[0].Dtype.Size(), 1, 1, 1}
	if err := st.WriteFile(p, tensors, nil); err != nil {
		t.Fatal(err)
	}
	if cp, err := Open(c, p); err == nil {
		cp.Close()
		t.Fatal("accepted wrong tensor shape")
	}
}

// Run on a host with the verified B6 checkpoint mounted locally.
func TestRealExportCheckpoint(t *testing.T) {
	path := os.Getenv("DFLY_EXPORT_DIR")
	if path == "" {
		t.Skip("set DFLY_EXPORT_DIR to the verified B6 export")
	}
	data, err := os.ReadFile(filepath.Join(path, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	c, err := ParseConfig(data)
	if err != nil {
		t.Fatal(err)
	}
	start := time.Now()
	cp, err := Open(c, path)
	if err != nil {
		t.Fatal(err)
	}
	defer cp.Close()
	openTime := time.Since(start)
	specs, err := c.specs()
	if err != nil {
		t.Fatal(err)
	}
	counts := make(map[st.Dtype]int)
	var bytes int64
	for _, s := range specs {
		counts[s.dtype]++
		n := int64(s.dtype.Size())
		for _, d := range s.shape {
			n *= int64(d)
		}
		bytes += n
	}
	if len(specs) != 2392 || bytes != 8847248264 {
		t.Fatalf("found %d tensors and %d payload bytes", len(specs), bytes)
	}
	t.Logf("open=%s tensors=%d payload_bytes=%d dtypes=%v", openTime, len(specs), bytes, counts)
	for _, tc := range []struct {
		name  string
		dtype st.Dtype
	}{
		{"model.final_norm.weight", st.BF16},
		{"model.layers.0.attn.attn_sink", st.F32},
		{"model.layers.0.ffn.experts.0.w1.weight", st.I8},
		{"model.layers.0.ffn.experts.0.w1.scale", st.F8E8M0},
	} {
		start := time.Now()
		x, err := cp.Tensor(tc.name)
		if err != nil {
			t.Fatal(err)
		}
		if x.Dtype != tc.dtype || len(x.Data) == 0 {
			t.Fatalf("%s: dtype %s, bytes %d", tc.name, x.Dtype, len(x.Data))
		}
		if x.Dtype == st.F32 || x.Dtype == st.BF16 {
			values, err := st.DecodeFloat32(x.Dtype, x.Data)
			if err != nil {
				t.Fatal(err)
			}
			nonzero := false
			for _, v := range values {
				if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
					t.Fatalf("%s: non-finite value", tc.name)
				}
				nonzero = nonzero || v != 0
			}
			if !nonzero {
				t.Fatalf("%s: all zero values", tc.name)
			}
		}
		t.Logf("read=%s tensor=%s dtype=%s shape=%v bytes=%d", time.Since(start), tc.name, x.Dtype, x.Shape, len(x.Data))
	}
}
