//go:build linux && !tpu

package main

import (
	"context"
	"errors"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudaerrors"
)

// mmapTestCheckpoints returns the stock checkpoint and an aligned repack of
// it. LLAMA_MMAP_MODEL_PATH names an existing repack (llama-infer -mmap-pack);
// without it the test writes one.
func mmapTestCheckpoints(t *testing.T) (stock, packed string) {
	t.Helper()
	stock = os.Getenv("LLAMA_MODEL_PATH")
	if stock == "" {
		t.Skip("LLAMA_MODEL_PATH is empty")
	}
	packed = os.Getenv("LLAMA_MMAP_MODEL_PATH")
	if packed == "" {
		packed = filepath.Join(t.TempDir(), "packed")
		if err := writeAlignedCheckpoint(stock, packed); err != nil {
			t.Fatal(err)
		}
	}
	return stock, packed
}

// mmapCoherent reports whether device 0 can serve mapped weights, from the
// same attributes cudammap.Register checks.
func mmapCoherent(t *testing.T) bool {
	t.Helper()
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Skipf("no CUDA device: %v", err)
	}
	defer dev.Close()
	integrated, err := dev.Attribute(driver.DevAttrIntegrated)
	if err != nil {
		t.Fatal(err)
	}
	hostTables, err := dev.Attribute(driver.DevAttrPageableMemoryAccessUsesHostPageTables)
	if err != nil {
		t.Fatal(err)
	}
	return integrated != 0 || hostTables != 0
}

func compileTimed(t *testing.T, cfg Config) (*ModelEngine, time.Duration) {
	t.Helper()
	start := time.Now()
	eng, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}
	elapsed := time.Since(start)
	t.Cleanup(func() {
		if err := closeCUDAEngine(cfg); err != nil {
			t.Error(err)
		}
	})
	return eng, elapsed
}

// TestServeMmapZeroCopyParityAndStartup checks that weights read in place
// through a registered mapping give the bits the uploaded weights give, and
// that they cost no device allocation.
func TestServeMmapZeroCopyParityAndStartup(t *testing.T) {
	stock, packed := mmapTestCheckpoints(t)
	if !mmapCoherent(t) {
		t.Skip("device has no coherent unified memory; see TestMmapWeightsRefusesNonCoherentDevice")
	}
	uploadCfg := Llama3_2_1BConfig(stock)
	uploadCfg.Precision = "bf16"
	uploadCfg.MaxSeqLen = 256
	mappedCfg := uploadCfg
	mappedCfg.ModelPath = packed
	mappedCfg.MMapWeights = true

	// Control: the stock layout maps nothing and must be refused, not
	// uploaded under the mmap name.
	stockCfg := uploadCfg
	stockCfg.MMapWeights = true
	if _, err := GetOrCompileEngine(stockCfg); err == nil || !strings.Contains(err.Error(), "-mmap-pack") {
		t.Fatalf("stock checkpoint with -mmap-weights: err = %v, want a repack refusal", err)
	}

	upload, uploadTime := compileTimed(t, uploadCfg)
	mapped, mappedTime := compileTimed(t, mappedCfg)
	r := mapped.weights.mmap
	if mapped.weights.mapped == nil || r.Copied != 0 || r.Mapped == 0 {
		t.Fatalf("mapped engine receipt %s, want every tensor mapped", r)
	}
	uploadBytes, _ := upload.memory.Snapshot()
	mappedBytes, _ := mapped.memory.Snapshot()
	if saved := int64(uploadBytes) - int64(mappedBytes); saved != r.MappedBytes {
		t.Fatalf("device allocation saved %d bytes, want the %d mapped", saved, r.MappedBytes)
	}
	t.Logf("receipt %s; engine compile upload=%v mapped=%v; tracked device bytes upload=%d mapped=%d",
		r, uploadTime, mappedTime, uploadBytes, mappedBytes)

	// Single-stream logits, bit for bit, then a greedy continuation.
	for _, eng := range []*ModelEngine{upload, mapped} {
		if err := eng.ResetKV(); err != nil {
			t.Fatal(err)
		}
	}
	prompt := []int32{128000, 791, 1401, 311, 69311, 15592, 78335, 374}
	var next [2]int32
	for pos := 0; pos < len(prompt)+24; pos++ {
		tok := next[0]
		if pos < len(prompt) {
			tok = prompt[pos]
		}
		var logits [2][]float32
		for i, eng := range []*ModelEngine{upload, mapped} {
			cfg := uploadCfg
			if i == 1 {
				cfg = mappedCfg
			}
			var err error
			if next[i], err = GPUForwardPassKV(eng, cfg, nil, tok, pos); err != nil {
				t.Fatal(err)
			}
			if logits[i], err = eng.ReadLogits(); err != nil {
				t.Fatal(err)
			}
		}
		if next[0] != next[1] {
			t.Fatalf("position %d: greedy token %d uploaded, %d mapped", pos, next[0], next[1])
		}
		for j := range logits[0] {
			if math.Float32bits(logits[0][j]) != math.Float32bits(logits[1][j]) {
				t.Fatalf("position %d logit %d: %g uploaded, %g mapped", pos, j, logits[0][j], logits[1][j])
			}
		}
	}

	// The serving step reads the mapped o_proj, down_proj, norms and
	// embedding in place and copies q|k|v and gate|up out of the mapping.
	settings := func(mmap bool) *servesettings.Manager {
		m, err := servesettings.New(servesettings.Options{
			Bootstrap:  map[string]any{"serve.max_active": 2, "model.mmap_weights": mmap},
			Transition: servesettings.ImmediateTransition,
		})
		if err != nil {
			t.Fatal(err)
		}
		return m
	}
	if _, err := newServeBackend(mapped, Config{Settings: settings(false)}, 2); err == nil {
		t.Fatal("serving settings without model.mmap_weights accepted a mapped engine")
	}
	var tokens [2][]int32
	for i, eng := range []*ModelEngine{upload, mapped} {
		cfg := uploadCfg
		if i == 1 {
			cfg = mappedCfg
		}
		cfg.Settings = settings(i == 1)
		b, err := newTestServeBackend(t, eng, cfg, 2)
		if err != nil {
			t.Fatal(err)
		}
		live := &continuousbatch.State{PromptTokenIDs: prompt}
		res := b.PrefillBatch([]continuousbatch.PrefillRequest{{Context: context.Background(), State: live}})
		if res[0].Err != nil {
			t.Fatal(res[0].Err)
		}
		live.Current = res[0].Token.ID
		tokens[i] = append(tokens[i], live.Current)
		for range 32 {
			r := b.DecodeBatch(context.Background(), []*continuousbatch.State{live})
			if r[0].Err != nil {
				t.Fatal(r[0].Err)
			}
			live.Current = r[0].Token.ID
			live.Position++
			tokens[i] = append(tokens[i], live.Current)
		}
		b.Close()
	}
	for j := range tokens[0] {
		if tokens[0][j] != tokens[1][j] {
			t.Fatalf("serve token %d: %d uploaded, %d mapped\nuploaded %v\nmapped   %v", j, tokens[0][j], tokens[1][j], tokens[0], tokens[1])
		}
	}
	t.Logf("serve greedy tokens match over %d steps: %v", len(tokens[0]), tokens[0])
}

// TestMmapWeightsRefusesNonCoherentDevice runs where the other test skips: on
// a discrete PCIe GPU the mapped load must fail with ErrUnsupported rather
// than serve weights across the bus or copy them.
func TestMmapWeightsRefusesNonCoherentDevice(t *testing.T) {
	_, packed := mmapTestCheckpoints(t)
	if mmapCoherent(t) {
		t.Skip("device has coherent unified memory")
	}
	cfg := Llama3_2_1BConfig(packed)
	cfg.Precision = "bf16"
	cfg.MaxSeqLen = 256
	cfg.MMapWeights = true
	_, err := GetOrCompileEngine(cfg)
	if !errors.Is(err, cudaerrors.ErrUnsupported) {
		t.Fatalf("mapped load on a non-coherent device: err = %v, want ErrUnsupported", err)
	}
	t.Logf("refused: %v", err)
}
