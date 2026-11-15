//go:build linux && !tpu

package main

import (
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudakv"
	"github.com/tmc/lib/nvidia/x/cudamem"
)

// kvGuardSentinel fills every KV row of a guarded cache before a test writes
// it, so a row the test reads back as all sentinel was never stored.
const kvGuardSentinel = float32(-12345.5)

// TestForwardPassStepRejectsPosition checks that the eager decode step
// refuses a position outside the KV cache before it touches the device, so it
// needs no GPU: every argument the step would dereference is nil.
func TestForwardPassStepRejectsPosition(t *testing.T) {
	cfg := ModelConfig{MaxSeqLen: 32}
	for _, pos := range []int{-1, 32, 33, 1 << 20} {
		if _, err := gpuForwardPassStep(nil, &cfg, nil, nil, nil, nil, nil, 0, pos, nil, true, nil); err == nil {
			t.Errorf("gpuForwardPassStep(pos=%d) with MaxSeqLen %d: got nil error", pos, cfg.MaxSeqLen)
		}
	}
}

// newKVBoundsEngine returns a dense, eager CUDA engine with a 32-position
// cache. The paged, FP8 and graph paths are off: each bounds positions on its
// own, and this test is about the dense eager step.
func newKVBoundsEngine(t *testing.T) (*ModelEngine, Config) {
	t.Helper()
	requireCUDAHardware(t)
	t.Setenv("LLAMA_INFER_PAGED_KV", "")
	t.Setenv("LLAMA_INFER_FP8_KV", "")
	t.Setenv("LLAMA_INFER_CUDA_GRAPH", "")
	cfg := Config{Name: "EagerKVBounds", Dim: 256, HiddenDim: 512, NumLayers: 2, NumHeads: 4, NumKVHeads: 2,
		HeadDim: 64, VocabSize: 256, MaxSeqLen: 32, Eps: 1e-5, RopeTheta: 10000, Precision: "bf16", TestMode: true}
	eng, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if eng.scratch.graph != nil || eng.paged != nil || eng.fp8 != nil {
		t.Fatal("engine is not dense and eager")
	}
	if eng.mCfg.MaxSeqLen != cfg.MaxSeqLen {
		t.Fatalf("engine MaxSeqLen = %d, want %d", eng.mCfg.MaxSeqLen, cfg.MaxSeqLen)
	}
	return eng, cfg
}

// guardedKV is a sequence cache with guard rows allocated past MaxSeqLen, so
// an unbounded store lands in memory the test owns and can read back.
type guardedKV struct {
	seq    *SequenceKVCache
	layers int
	rows   int // MaxSeqLen plus the guard rows
	kvDim  int
}

func newGuardedKV(t *testing.T, eng *ModelEngine, guardRows int) *guardedKV {
	t.Helper()
	m := &eng.mCfg
	kv, err := cudakv.NewTracked(eng.dev, eng.memory, m.NumHiddenLayers, m.NumKeyValueHeads, m.HeadDim(), m.MaxSeqLen+guardRows)
	if err != nil {
		t.Fatalf("NewTracked: %v", err)
	}
	t.Cleanup(func() { kv.Close() })
	g := &guardedKV{seq: &SequenceKVCache{Cache: kv}, layers: m.NumHiddenLayers, rows: m.MaxSeqLen + guardRows, kvDim: m.NumKeyValueHeads * m.HeadDim()}
	g.fill(t)
	return g
}

// fill sets every row of every layer's K and V to kvGuardSentinel.
func (g *guardedKV) fill(t *testing.T) {
	t.Helper()
	fill := make([]float32, g.rows*g.kvDim)
	for i := range fill {
		fill[i] = kvGuardSentinel
	}
	g.each(t, func(_ string, buf cudamem.Slice[float32]) {
		if err := buf.CopyFromHost(fill); err != nil {
			t.Fatalf("fill: %v", err)
		}
	})
}

// written reports, for every layer's K and V, how many elements of each row
// differ from the sentinel. It calls check once per row.
func (g *guardedKV) written(t *testing.T, check func(name string, row, written int)) {
	t.Helper()
	got := make([]float32, g.rows*g.kvDim)
	g.each(t, func(name string, buf cudamem.Slice[float32]) {
		if err := buf.CopyToHost(got); err != nil {
			t.Fatalf("read %s: %v", name, err)
		}
		for row := 0; row < g.rows; row++ {
			n := 0
			for _, v := range got[row*g.kvDim : (row+1)*g.kvDim] {
				if v != kvGuardSentinel {
					n++
				}
			}
			check(name, row, n)
		}
	})
}

func (g *guardedKV) each(t *testing.T, f func(name string, buf cudamem.Slice[float32])) {
	t.Helper()
	for l := 0; l < g.layers; l++ {
		layer, err := g.seq.Cache.Layer(l)
		if err != nil {
			t.Fatalf("Layer(%d): %v", l, err)
		}
		f(fmt.Sprintf("layer %d K", l), layer.K)
		f(fmt.Sprintf("layer %d V", l), layer.V)
	}
}

// TestEagerDecodeKVGuardPastMaxSeqLen steps eager decode past MaxSeqLen into
// a KV cache allocated with guard rows beyond it. A step at pos >= MaxSeqLen
// must be refused and leave the guard rows untouched. The rows below
// MaxSeqLen must have been written, which shows the store and the readback
// both work.
func TestEagerDecodeKVGuardPastMaxSeqLen(t *testing.T) {
	eng, cfg := newKVBoundsEngine(t)
	const guardRows = 3
	g := newGuardedKV(t, eng, guardRows)

	tok := int32(3)
	refused := 0
	for pos := 0; pos < cfg.MaxSeqLen+guardRows; pos++ {
		next, err := GPUForwardPassKV(eng, cfg, g.seq, tok, pos)
		if pos < cfg.MaxSeqLen {
			if err != nil {
				t.Fatalf("GPUForwardPassKV(pos=%d): %v", pos, err)
			}
			tok = next
			continue
		}
		if err == nil {
			t.Errorf("GPUForwardPassKV(pos=%d) with MaxSeqLen %d: got nil error, want refusal", pos, cfg.MaxSeqLen)
			continue
		}
		refused++
	}
	g.written(t, func(name string, row, n int) {
		switch {
		case row < cfg.MaxSeqLen && n == 0:
			t.Errorf("%s row %d: never written (store or readback broken)", name, row)
		case row >= cfg.MaxSeqLen && n != 0:
			t.Errorf("%s guard row %d: %d of %d elements overwritten past MaxSeqLen %d", name, row, n, g.kvDim, cfg.MaxSeqLen)
		}
	})
	t.Logf("refused %d of %d steps past MaxSeqLen %d", refused, guardRows, cfg.MaxSeqLen)

	// DecodeStep reaches the same step through the engine's own cache,
	// which has no guard rows; only the refusal can be checked here.
	if _, err := DecodeStep(cfg, tok, cfg.MaxSeqLen); err == nil {
		t.Errorf("DecodeStep(pos=%d) with MaxSeqLen %d: got nil error, want refusal", cfg.MaxSeqLen, cfg.MaxSeqLen)
	}
}

// TestSerialPrefillRejectsLongPrompt checks that serial prefill refuses a
// prompt longer than the KV cache before it touches the device, so it needs
// no GPU: the engine has no device, cache or kernels. Without the length
// check the engine still fails, allocating its cache on no device, so the
// test checks the error is the refusal.
func TestSerialPrefillRejectsLongPrompt(t *testing.T) {
	eng := &ModelEngine{mCfg: ModelConfig{MaxSeqLen: 4}}
	_, _, err := gpuSerialPrefillPassKVMeasured(eng, Config{}, nil, make([]int32, 5))
	if err == nil || !strings.Contains(err.Error(), "prompt of 5 tokens exceeds KV cache of 4 positions") {
		t.Errorf("prefill of 5 tokens with MaxSeqLen 4: got error %v, want the length refusal", err)
	}
}

// TestSerialPrefillKVGuardPastMaxSeqLen runs serial prefill with a prompt
// longer than MaxSeqLen into a KV cache allocated with guard rows beyond it.
// The prompt must be refused before any row is written, not at the first
// step past the end. A prompt of exactly MaxSeqLen tokens must then fill the
// rows below MaxSeqLen and leave the guard rows untouched.
func TestSerialPrefillKVGuardPastMaxSeqLen(t *testing.T) {
	eng, cfg := newKVBoundsEngine(t)
	const guardRows = 3
	g := newGuardedKV(t, eng, guardRows)

	prompt := make([]int32, cfg.MaxSeqLen+guardRows)
	for i := range prompt {
		prompt[i] = int32(1 + i%(cfg.VocabSize-1))
	}
	if _, err := GPUPrefillPassKV(eng, cfg, g.seq, prompt); err == nil {
		t.Errorf("prefill of %d tokens with MaxSeqLen %d: got nil error, want refusal", len(prompt), cfg.MaxSeqLen)
	}
	g.written(t, func(name string, row, n int) {
		if n != 0 {
			t.Errorf("refused prefill: %s row %d: %d of %d elements written", name, row, n, g.kvDim)
		}
	})

	if _, err := GPUPrefillPassKV(eng, cfg, g.seq, prompt[:cfg.MaxSeqLen]); err != nil {
		t.Fatalf("prefill of %d tokens with MaxSeqLen %d: %v", cfg.MaxSeqLen, cfg.MaxSeqLen, err)
	}
	g.written(t, func(name string, row, n int) {
		switch {
		case row < cfg.MaxSeqLen && n == 0:
			t.Errorf("%s row %d: never written (store or readback broken)", name, row)
		case row >= cfg.MaxSeqLen && n != 0:
			t.Errorf("%s guard row %d: %d of %d elements overwritten past MaxSeqLen %d", name, row, n, g.kvDim, cfg.MaxSeqLen)
		}
	})
}
