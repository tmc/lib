package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cudadtype"
	"github.com/tmc/lib/nvidia/x/egraph/autotune"
)

func TestLlamaAOTBundleExportVerifyAndWarmLoad(t *testing.T) {
	tmpDir := t.TempDir()
	cacheDir := filepath.Join(tmpDir, "pgo-cache")
	pgoCache := autotune.NewVerifiedPGOCache(cacheDir)

	modelCfg := ModelConfig{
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

	buckets := []int{1, 2, 4, 8}
	pgoCubins := make(map[int][]byte, len(buckets))
	for _, m := range buckets {
		cubin := []byte(fmt.Sprintf("ELF-CUBIN-SM121A-LLAMA-CROSS-L0-L1-BUCKET-M%d", m))
		pgoCubins[m] = cubin
	}

	bundlePath := filepath.Join(tmpDir, "llama_l0_l1.egbundle")
	exported, err := BuildAndExportLlamaBundle(LlamaAOTBundleConfig{
		Model:         &modelCfg,
		QKVBias:       true,
		LayerL:        0,
		LayerNext:     1,
		Buckets:       buckets,
		Arch:          "sm_121a",
		DeviceSMs:     48,
		DriverVersion: "580.173.02",
		CUDAVersion:   "13.0",
		WeightDigest:  "llama3_8b_test_weights_v1",
		PGOCache:      pgoCache,
		PGOCubins:     pgoCubins,
	}, bundlePath)
	if err != nil {
		t.Fatalf("BuildAndExportLlamaBundle: %v", err)
	}

	if exported == nil {
		t.Fatal("BuildAndExportLlamaBundle returned nil manifest")
	}
	if exported.PageAlignment != LlamaBundlePageAlignment {
		t.Fatalf("PageAlignment = %d, want %d", exported.PageAlignment, LlamaBundlePageAlignment)
	}
	if exported.DataBasePage == 0 || exported.DataBasePage%LlamaBundlePageAlignment != 0 {
		t.Fatalf("DataBasePage = %d, want non-zero multiple of %d", exported.DataBasePage, LlamaBundlePageAlignment)
	}
	if len(exported.Buckets) != len(buckets) {
		t.Fatalf("len(exported.Buckets) = %d, want %d", len(exported.Buckets), len(buckets))
	}

	// Verify all buckets {1, 2, 4, 8} passed VerifyMegakernelBarrierSafety.
	for i, wantM := range buckets {
		b := exported.Buckets[i]
		if b.BucketM != wantM {
			t.Fatalf("bucket[%d].BucketM = %d, want %d", i, b.BucketM, wantM)
		}
		if b.BarrierReport == nil || !b.BarrierReport.Passed() {
			t.Fatalf("bucket M=%d BarrierReport failed: %+v", wantM, b.BarrierReport)
		}
		if !b.BarrierReport.RAWBarrierDominanceOK ||
			!b.BarrierReport.ArenaAliasingSafetyOK ||
			!b.BarrierReport.NamedBarrierUniformityOK ||
			!b.BarrierReport.EpochSlotNonOverlapOK {
			t.Fatalf("bucket M=%d BarrierReport properties incomplete: %+v", wantM, b.BarrierReport)
		}
		if b.NumStages != 6 {
			t.Fatalf("bucket M=%d NumStages = %d, want 6", wantM, b.NumStages)
		}
		if len(b.StageSpans) != 6 {
			t.Fatalf("bucket M=%d len(StageSpans) = %d, want 6", wantM, len(b.StageSpans))
		}
		if !strings.Contains(b.LineInfoSource, "#line ") {
			t.Fatalf("bucket M=%d LineInfoSource missing #line directives", wantM)
		}
		if b.PGOEntry == nil {
			t.Fatalf("bucket M=%d missing PGOEntry", wantM)
		}
		if b.PGOEntry.CubinOffset%LlamaBundlePageAlignment != 0 {
			t.Fatalf("bucket M=%d PGO CubinOffset = %d, not %d-byte page aligned",
				wantM, b.PGOEntry.CubinOffset, LlamaBundlePageAlignment)
		}
	}

	// Verify 4096-byte page alignment of all Safetensors weight tensor offsets.
	if len(exported.Weights) == 0 {
		t.Fatal("exported.Weights is empty")
	}
	for name, hdr := range exported.Weights {
		if hdr.PageOffset < exported.DataBasePage {
			t.Fatalf("weight %q PageOffset %d < DataBasePage %d", name, hdr.PageOffset, exported.DataBasePage)
		}
		if hdr.PageOffset%LlamaBundlePageAlignment != 0 {
			t.Fatalf("weight %q PageOffset = %d, not %d-byte page aligned", name, hdr.PageOffset, LlamaBundlePageAlignment)
		}
		if hdr.ByteLength == 0 {
			t.Fatalf("weight %q ByteLength = 0", name)
		}
	}

	// Verify the warm load only reads and checks the archive, and exact
	// source recovery.
	loaded, sources := checkBundleLoadCost(t, bundlePath)
	if loaded == nil {
		t.Fatal("LoadVerifiedLlamaBundle returned nil manifest")
	}
	if loaded.PayloadSHA256 != exported.PayloadSHA256 {
		t.Fatalf("loaded.PayloadSHA256 = %s, want %s", loaded.PayloadSHA256, exported.PayloadSHA256)
	}
	if len(sources) != len(buckets) {
		t.Fatalf("len(sources) = %d, want %d", len(sources), len(buckets))
	}
	for i, m := range buckets {
		src, ok := sources[m]
		if !ok || src == "" {
			t.Fatalf("missing CUDA source for bucket M=%d", m)
		}
		if src != exported.Buckets[i].CUDASource {
			t.Fatalf("bucket M=%d loaded source mismatch", m)
		}
	}
}

func TestLlamaAOTBundleTamperRejection(t *testing.T) {
	tmpDir := t.TempDir()
	modelCfg := DefaultModelConfig()

	cacheDir := filepath.Join(tmpDir, "pgo")
	cache := autotune.NewVerifiedPGOCache(cacheDir)
	key := autotune.PGOCacheKey{
		Arch:          "sm_121a",
		DriverVersion: "580.173.02",
		CUDAVersion:   "13.0",
		WeightDigest:  "llama_tamper_test",
		PlanKey:       "llama_cross_l0_l1_m1",
		ShapeBucket:   1,
	}
	cubin := []byte("ELF-CUBIN-TAMPER-TEST-M1")
	proof := autotune.PGOPromotionProof{
		Key:            key,
		CandidateName:  "llama_cross_l0_l1_skinny_m1",
		CubinSHA256:    sha256.Sum256(cubin),
		SourceSHA256:   sha256.Sum256([]byte("__global__ void k(){}")),
		ScreenBlocks:   3,
		HoldoutBlocks:  6,
		ScreenRatio:    1.07,
		HoldoutRatio:   1.06,
		AANullRatio:    1.00,
		OneSidedPValue: 0.015625,
		TokensMatched:  true,
		PromotedAt:     time.Date(2026, 10, 31, 10, 0, 0, 0, time.UTC),
	}
	if err := cache.Store(key, proof, cubin); err != nil {
		t.Fatalf("cache.Store: %v", err)
	}

	bundlePath := filepath.Join(tmpDir, "tamper.egbundle")
	manifest, err := BuildAndExportLlamaBundle(LlamaAOTBundleConfig{
		Model:         &modelCfg,
		LayerL:        0,
		LayerNext:     1,
		Buckets:       []int{1, 2, 4, 8},
		Arch:          "sm_121a",
		DeviceSMs:     48,
		DriverVersion: "580.173.02",
		CUDAVersion:   "13.0",
		WeightDigest:  "llama_tamper_test",
		PlanKeyPrefix: "llama_cross_l0_l1",
		PGOCache:      cache,
	}, bundlePath)
	if err != nil {
		t.Fatalf("BuildAndExportLlamaBundle: %v", err)
	}

	origBytes, err := os.ReadFile(bundlePath)
	if err != nil {
		t.Fatalf("ReadFile: %v", err)
	}

	var firstWeightOffset int
	for _, w := range manifest.Weights {
		firstWeightOffset = int(w.PageOffset)
		break
	}
	cubinOffset := int(manifest.PGOCache[0].CubinOffset)

	tamperOffsets := []struct {
		name   string
		offset int
	}{
		{"magic_byte", 0},
		{"manifest_json_byte", 32},
		{"header_padding_byte", int(manifest.DataBasePage) - 1},
		{"weight_tensor_byte", firstWeightOffset},
		{"pgo_cubin_byte", cubinOffset},
		{"trailing_payload_byte", len(origBytes) - 1},
	}

	for _, tc := range tamperOffsets {
		t.Run(tc.name, func(t *testing.T) {
			corrupted := bytes.Clone(origBytes)
			corrupted[tc.offset] ^= 0x01
			corruptedPath := filepath.Join(tmpDir, tc.name+".egbundle")
			if err := os.WriteFile(corruptedPath, corrupted, 0o644); err != nil {
				t.Fatalf("WriteFile: %v", err)
			}
			if _, _, err := LoadVerifiedLlamaBundle(corruptedPath); err == nil {
				t.Fatalf("LoadVerifiedLlamaBundle succeeded on corrupted %s at offset %d, want error", tc.name, tc.offset)
			}
		})
	}
}

func TestLlamaAOTBundleFullLayerExportAndLoad(t *testing.T) {
	tmpDir := t.TempDir()
	modelCfg := ModelConfig{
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

	buckets := []int{1, 2, 4, 8}
	bundlePath := filepath.Join(tmpDir, "llama_full.egbundle")
	manifest, err := BuildAndExportLlamaBundle(LlamaAOTBundleConfig{
		Model:         &modelCfg,
		LayerL:        0,
		LayerNext:     1,
		FullLayer:     true,
		Buckets:       buckets,
		Arch:          "sm_121a",
		DeviceSMs:     48,
		DriverVersion: "580.173.02",
		CUDAVersion:   "13.0",
	}, bundlePath)
	if err != nil {
		t.Fatalf("BuildAndExportLlamaBundle (full-layer): %v", err)
	}
	if !manifest.FullLayer {
		t.Fatal("expected manifest.FullLayer = true")
	}
	if len(manifest.Buckets) != len(buckets) {
		t.Fatalf("len(manifest.Buckets) = %d, want %d", len(manifest.Buckets), len(buckets))
	}
	for i, wantM := range buckets {
		b := manifest.Buckets[i]
		if b.BucketM != wantM {
			t.Fatalf("bucket[%d].BucketM = %d, want %d", i, b.BucketM, wantM)
		}
		if b.BarrierReport == nil || !b.BarrierReport.Passed() {
			t.Fatalf("full-layer bucket M=%d barrier report failed: %+v", wantM, b.BarrierReport)
		}
		if b.NumStages != 18 {
			t.Fatalf("full-layer bucket M=%d NumStages = %d, want 18", wantM, b.NumStages)
		}
	}

	loaded, sources := checkBundleLoadCost(t, bundlePath)
	if loaded.BarriersSHA256 != manifest.BarriersSHA256 || len(sources) != len(buckets) {
		t.Fatalf("loaded full-layer bundle mismatch")
	}
}

// bundleLoadTries is how many warm loads checkBundleLoadCost measures.
const bundleLoadTries = 5

// maxBundleLoadAllocs bounds the allocations of one warm load. A load
// allocates per manifest entry, a few hundred for the test bundles; the
// build that produced them allocates over 20,000.
const maxBundleLoadAllocs = 1000

// checkBundleLoadCost loads bundlePath bundleLoadTries times and checks
// that a warm load only reads and verifies the archive: it allocates no
// more than one read of the file plus a decode of its manifest, and at
// most maxBundleLoadAllocs times. A load that rebuilt, recompiled or read
// the file again would exceed one or both.
//
// The costs are allocation counts, not times, so host load cannot move
// them; the fewest of several loads excludes allocations by other
// goroutines. BenchmarkLoadVerifiedLlamaBundle measures the time.
func checkBundleLoadCost(t *testing.T, bundlePath string) (*LlamaAOTBundleManifest, map[int]string) {
	t.Helper()
	data, err := os.ReadFile(bundlePath)
	if err != nil {
		t.Fatal(err)
	}
	if len(data) < llamaBundleHeaderPrefix {
		t.Fatalf("bundle is %d bytes, shorter than its header", len(data))
	}
	manifestLen := binary.LittleEndian.Uint64(data[8:16])
	maxBytes := uint64(len(data)) + 4*manifestLen + 256<<10

	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(1))
	var (
		loaded  *LlamaAOTBundleManifest
		sources map[int]string
		allocs  uint64
		nbytes  uint64
	)
	for i := range bundleLoadTries {
		var before, after runtime.MemStats
		runtime.ReadMemStats(&before)
		m, s, err := LoadVerifiedLlamaBundle(bundlePath)
		runtime.ReadMemStats(&after)
		if err != nil {
			t.Fatalf("LoadVerifiedLlamaBundle: %v", err)
		}
		loaded, sources = m, s
		if n := after.Mallocs - before.Mallocs; i == 0 || n < allocs {
			allocs = n
		}
		if n := after.TotalAlloc - before.TotalAlloc; i == 0 || n < nbytes {
			nbytes = n
		}
	}
	t.Logf("warm load: %d allocs, %d bytes (file %d, manifest %d)", allocs, nbytes, len(data), manifestLen)
	if allocs > maxBundleLoadAllocs {
		t.Errorf("warm load made %d allocations, want at most %d: it does more than read and verify the bundle", allocs, maxBundleLoadAllocs)
	}
	if nbytes > maxBytes {
		t.Errorf("warm load allocated %d bytes, want at most %d (one read of the %d-byte file and a decode of its %d-byte manifest)", nbytes, maxBytes, len(data), manifestLen)
	}
	return loaded, sources
}

// BenchmarkLoadVerifiedLlamaBundle measures a warm load of a full-layer
// bundle.
func BenchmarkLoadVerifiedLlamaBundle(b *testing.B) {
	cfg := ModelConfig{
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
	bundlePath := filepath.Join(b.TempDir(), "llama_full.egbundle")
	if _, err := BuildAndExportLlamaBundle(LlamaAOTBundleConfig{
		Model:         &cfg,
		LayerL:        0,
		LayerNext:     1,
		FullLayer:     true,
		Buckets:       []int{1, 2, 4, 8},
		Arch:          "sm_121a",
		DeviceSMs:     48,
		DriverVersion: "580.173.02",
		CUDAVersion:   "13.0",
	}, bundlePath); err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	for b.Loop() {
		if _, _, err := LoadVerifiedLlamaBundle(bundlePath); err != nil {
			b.Fatal(err)
		}
	}
}

// TestLlamaBundleWeightSpecShapes checks that every weight spec's shape
// describes its data when num_attention_heads*head_dim is not hidden_size.
func TestLlamaBundleWeightSpecShapes(t *testing.T) {
	width := map[string]int{"BF16": 2, "F32": 4}
	tests := []struct {
		name    string
		headDim int
	}{
		{"qdim equals hidden", 64},
		{"qdim below hidden", 32},
		{"qdim above hidden", 128},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := ModelConfig{HiddenSize: 256, IntermediateSize: 256, NumHiddenLayers: 2,
				NumAttentionHeads: 4, NumKeyValueHeads: 1, ExplicitHeadDim: tt.headDim, VocabSize: 256}
			specs := defaultLlamaBundleWeightSpecs(&cfg, nil, 0, 1)
			if len(specs) == 0 {
				t.Fatal("no weight specs")
			}
			for _, s := range specs {
				n := width[s.DType]
				if n == 0 {
					t.Fatalf("%s: unknown dtype %q", s.Name, s.DType)
				}
				for _, d := range s.Shape {
					n *= d
				}
				if n != len(s.Data) {
					t.Errorf("%s: shape %v %s is %d bytes, data is %d", s.Name, s.Shape, s.DType, n, len(s.Data))
				}
			}
		})
	}
}

// TestLlamaBundleProjectionOrientation exports q_proj and o_proj with
// num_attention_heads*head_dim != hidden_size, reads them back through
// LoadVerifiedLlamaBundle's headers, and checks every element (r, c)
// against the [out, in] weight it came from. A transposed header indexes
// a different element.
func TestLlamaBundleProjectionOrientation(t *testing.T) {
	// fill gives element (r, c) of an [out, in] matrix a value that is
	// exact in bfloat16 and differs from (r', c') when r%8 != r'%8 or
	// c%16 != c'%16.
	fill := func(out, in int) []float32 {
		w := make([]float32, out*in)
		for r := range out {
			for c := range in {
				w[r*in+c] = float32(int(1)<<(r%8)) * (1 + float32(c%16)/16)
			}
		}
		return w
	}
	tests := []struct {
		name    string
		headDim int
	}{
		{"qdim below hidden", 64},
		{"qdim above hidden", 192},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := ModelConfig{ModelType: "llama", HiddenSize: 512, IntermediateSize: 512, NumHiddenLayers: 2,
				NumAttentionHeads: 4, NumKeyValueHeads: 1, ExplicitHeadDim: tt.headDim, VocabSize: 256,
				RmsNormEps: 1e-5, RopeTheta: 10000, MaxSeqLen: 64}
			hidden, qDim := cfg.HiddenSize, cfg.NumAttentionHeads*cfg.HeadDim()
			w := GenerateDeterministicWeights(&cfg)
			for i := range w.Layers {
				w.Layers[i].WQ = fill(qDim, hidden)
				w.Layers[i].WO = fill(hidden, qDim)
			}
			path := filepath.Join(t.TempDir(), "orient.egbundle")
			if _, err := BuildAndExportLlamaBundle(LlamaAOTBundleConfig{
				Model: &cfg, Weights: w, LayerL: 0, LayerNext: 1, Buckets: []int{1},
				Arch: "sm_121a", DeviceSMs: 48, DriverVersion: "580.173.02", CUDAVersion: "13.0", WeightDigest: "orientation",
			}, path); err != nil {
				t.Fatalf("BuildAndExportLlamaBundle: %v", err)
			}
			man, _, err := LoadVerifiedLlamaBundle(path)
			if err != nil {
				t.Fatalf("LoadVerifiedLlamaBundle: %v", err)
			}
			data, err := os.ReadFile(path)
			if err != nil {
				t.Fatal(err)
			}
			for l := range w.Layers {
				for _, p := range []struct {
					name    string
					src     []float32
					out, in int
				}{
					{"q_proj", w.Layers[l].WQ, qDim, hidden},
					{"o_proj", w.Layers[l].WO, hidden, qDim},
				} {
					name := fmt.Sprintf("model.layers.%d.self_attn.%s.weight", l, p.name)
					h, ok := man.Weights[name]
					if !ok {
						t.Fatalf("%s: not in bundle", name)
					}
					if h.DType != "BF16" || len(h.Shape) != 2 || h.ByteLength != uint64(2*p.out*p.in) {
						t.Fatalf("%s: header %s %v %d bytes, want BF16 2-D %d bytes", name, h.DType, h.Shape, h.ByteLength, 2*p.out*p.in)
					}
					raw := data[h.PageOffset : h.PageOffset+h.ByteLength]
					bad := 0
					for r := range h.Shape[0] {
						for c := range h.Shape[1] {
							got := cudadtype.BF16frombits(binary.LittleEndian.Uint16(raw[2*(r*h.Shape[1]+c):]))
							if r >= p.out || c >= p.in || got != p.src[r*p.in+c] {
								if bad == 0 {
									t.Errorf("%s: header shape %v: element (%d, %d) = %v, want [out %d, in %d] element", name, h.Shape, r, c, got, p.out, p.in)
								}
								bad++
							}
						}
					}
					if bad > 0 {
						t.Errorf("%s: %d of %d elements differ", name, bad, p.out*p.in)
					}
				}
			}
		})
	}
}
