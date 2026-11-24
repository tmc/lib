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
	"unsafe"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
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
	// The compat libcuda (620.70 over kernel module 580.173 on the GB10)
	// fails cuMemHostRegister with INVALID_VALUE on every read-only file
	// mapping, aligned or not, where the system libcuda accepts them.
	cudatest.SkipOnCompatStack(t, "it refuses to register read-only file mappings")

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

	// The driver's own record, independent of the tracker: mapped weights
	// are registered host memory, uploaded ones device allocations.
	for i, pair := range [][2]WeightSlice{
		{upload.weights.EmbedTokens, mapped.weights.EmbedTokens},
		{upload.weights.Layers[0].WO, mapped.weights.Layers[0].WO},
		{upload.weights.Layers[7].WDown, mapped.weights.Layers[7].WDown},
		{upload.weights.Layers[15].InputNorm, mapped.weights.Layers[15].InputNorm},
	} {
		if got := pointerMemoryType(t, upload.dev, pair[0].Ptr()); got != driver.MemoryTypeDevice {
			t.Errorf("uploaded weight %d is memory type %v, want device", i, got)
		}
		if got := pointerMemoryType(t, mapped.dev, pair[1].Ptr()); got != driver.MemoryTypeHost {
			t.Errorf("mapped weight %d is memory type %v, want host", i, got)
		}
	}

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

func pointerMemoryType(t *testing.T, dev *cuda.Device, p driver.DevicePtr) driver.MemoryType {
	t.Helper()
	var mt driver.MemoryType
	if err := dev.WithContext(func() error {
		return p.PointerGetAttribute(unsafe.Pointer(&mt), driver.PointerAttributeMemoryType)
	}); err != nil {
		t.Fatalf("cuPointerGetAttribute(%v): %v", p, err)
	}
	return mt
}

// TestMmapWeightLoadABBA times the weight load alone, uploaded (A) against
// mapped (B), in interleaved ABBA pairs after one warm-up of each, so both
// files are in the page cache. Each arm reads the checkpoint, places it on
// the device and frees it. It reports the per-arm medians, the median pair
// difference, the sign counts, and the fall in cuMemGetInfo free memory with
// the weights resident (host-shared on GB10, so only indicative). It
// asserts nothing; run it with LLAMA_SERVE_TIMING=1.
func TestMmapWeightLoadABBA(t *testing.T) {
	stock, packed := mmapTestCheckpoints(t)
	if os.Getenv("LLAMA_SERVE_TIMING") == "" {
		t.Skip("LLAMA_SERVE_TIMING is empty")
	}
	if !mmapCoherent(t) {
		t.Skip("device has no coherent unified memory")
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()
	const pairs = 10
	arm := func(mapped bool) (time.Duration, int64) {
		before := deviceFreeBytes(t, dev)
		start := time.Now()
		var w *GPUModelWeights
		var cfg *ModelConfig
		if mapped {
			m, c, mc, err := loadMappedRetainedModel(packed)
			if err != nil {
				t.Fatal(err)
			}
			cfg = c
			if w, err = uploadMappedRetainedModel(dev, nil, m, cfg, mc, WeightBF16); err != nil {
				t.Fatal(err)
			}
		} else {
			m, c, err := LoadRetainedModel(stock)
			if err != nil {
				t.Fatal(err)
			}
			cfg = c
			if w, err = UploadRetainedModelToGPUAs(dev, nil, m, cfg, WeightBF16); err != nil {
				t.Fatal(err)
			}
		}
		elapsed := time.Since(start)
		drop := before - deviceFreeBytes(t, dev)
		w.Free()
		return elapsed, drop
	}
	arm(false)
	arm(true)
	var as, bs, diffs []time.Duration
	var aDrop, bDrop int64
	faster, slower := 0, 0
	for p := range pairs {
		var da, db time.Duration
		if p%2 == 0 {
			da, aDrop = arm(false)
			db, bDrop = arm(true)
		} else {
			db, bDrop = arm(true)
			da, aDrop = arm(false)
		}
		as, bs, diffs = append(as, da), append(bs, db), append(diffs, da-db)
		switch {
		case db < da:
			faster++
		case db > da:
			slower++
		}
	}
	t.Logf("weight load: uploaded %v, mapped %v, median pair difference %v, mapped faster in %d of %d pairs, slower in %d",
		serveMedian(as), serveMedian(bs), serveMedian(diffs), faster, pairs, slower)
	t.Logf("cuMemGetInfo free drop with weights resident (last pair): uploaded %d, mapped %d bytes", aDrop, bDrop)
}

// TestServeMmapDecodeABBA times captured decode steps of a serving step over
// uploaded weights (A) and one over mapped weights (B) in interleaved ABBA
// pairs at 1 and 16 rows with 300 tokens of context, with an A/A control, as
// TestServePDLDecodeABBA does. It asserts nothing; run it with
// LLAMA_SERVE_TIMING=1.
func TestServeMmapDecodeABBA(t *testing.T) {
	stock, packed := mmapTestCheckpoints(t)
	if os.Getenv("LLAMA_SERVE_TIMING") == "" {
		t.Skip("LLAMA_SERVE_TIMING is empty")
	}
	if !mmapCoherent(t) {
		t.Skip("device has no coherent unified memory")
	}
	uploadCfg := Llama3_2_1BConfig(stock)
	uploadCfg.Precision = "bf16"
	uploadCfg.MaxSeqLen = 2048
	mappedCfg := uploadCfg
	mappedCfg.ModelPath = packed
	mappedCfg.MMapWeights = true
	upload, _ := compileTimed(t, uploadCfg)
	mapped, _ := compileTimed(t, mappedCfg)
	const slots, ctxLen, perArm, pairs = 16, 300, 50, 20
	ctx := context.Background()
	step := func(eng *ModelEngine, mmap bool) *serveStep {
		m, err := servesettings.New(servesettings.Options{Bootstrap: map[string]any{
			"serve.weight_dtype": "bf16", "serve.cublaslt_autotune": false, "serve.max_active": slots, "model.mmap_weights": mmap,
		}})
		if err != nil {
			t.Fatal(err)
		}
		s, err := newServeStepWithSettings(eng.dev, eng.memory, eng.weights, eng.mCfg, slots, m.Snapshot())
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { s.close() })
		prompt := make([]serveRow, ctxLen)
		for slot := range slots {
			for i := range prompt {
				prompt[i] = serveRow{token: int32(1000 + i), slot: slot, pos: i}
			}
			if _, err := s.run(ctx, prompt, []int{ctxLen - 1}); err != nil {
				t.Fatal(err)
			}
		}
		return s
	}
	a, a2, b := step(upload, false), step(upload, false), step(mapped, true)
	arm := func(s *serveStep, rows []serveRow, outs []int) time.Duration {
		ds := make([]time.Duration, perArm)
		for i := range ds {
			start := time.Now()
			if _, err := s.run(ctx, rows, outs); err != nil {
				t.Fatal(err)
			}
			ds[i] = time.Since(start)
		}
		return serveMedian(ds)
	}
	for _, c := range []int{1, 16} {
		rows := make([]serveRow, c)
		outs := make([]int, c)
		for i := range rows {
			rows[i] = serveRow{token: 1234, slot: i, pos: ctxLen}
			outs[i] = i
		}
		for _, s := range []*serveStep{a, a2, b} {
			arm(s, rows, outs) // capture and warm
		}
		for _, cmp := range []struct {
			name string
			x, y *serveStep
		}{{"A/A", a, a2}, {"A/B mmap", a, b}} {
			var xs, ys, diffs []time.Duration
			faster, slower := 0, 0
			for p := range pairs {
				var dx, dy time.Duration
				if p%2 == 0 {
					dx = arm(cmp.x, rows, outs)
					dy = arm(cmp.y, rows, outs)
				} else {
					dy = arm(cmp.y, rows, outs)
					dx = arm(cmp.x, rows, outs)
				}
				xs, ys, diffs = append(xs, dx), append(ys, dy), append(diffs, dx-dy)
				switch {
				case dy < dx:
					faster++
				case dy > dx:
					slower++
				}
			}
			t.Logf("decode %d rows %s: first %v/step, second %v/step, median pair difference %v, second faster in %d of %d pairs, slower in %d",
				c, cmp.name, serveMedian(xs), serveMedian(ys), serveMedian(diffs), faster, pairs, slower)
		}
	}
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
	if !errors.Is(err, cuda.ErrUnsupported) {
		t.Fatalf("mapped load on a non-coherent device: err = %v, want ErrUnsupported", err)
	}
	t.Logf("refused: %v", err)
}
