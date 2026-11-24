//go:build linux && !tpu

package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/lock"

	cudaattn "github.com/tmc/lib/nvidia/x/nn/attn"
	cudakv "github.com/tmc/lib/nvidia/x/nn/kv"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
	tilemega "github.com/tmc/lib/nvidia/x/tile/mega"
)

func TestDecodeGraphZeroUpdateReplay(t *testing.T) {
	if os.Getenv("LLAMA_MEGAKERNEL_NATIVE") != "1" && os.Getenv("LLAMA_SERVE_IKET_NATIVE") != "1" {
		t.Skip("native qualification pending: LLAMA_MEGAKERNEL_NATIVE=1 required")
	}
	if _, err := lock.Inherited(os.Getenv); err != nil {
		t.Fatalf("native gate enabled without inherited GPU lock: %v", err)
	}

	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatalf("cuda.NewDevice(0): %v", err)
	}
	defer dev.Close()

	cfg := ModelConfig{
		HiddenSize:        128,
		IntermediateSize:  256,
		NumHiddenLayers:   2,
		NumAttentionHeads: 4,
		NumKeyValueHeads:  2,
		VocabSize:         64,
		MaxSeqLen:         32,
		RmsNormEps:        1e-5,
		RopeTheta:         10000.0,
		FuseEGraph:        true,
	}
	hd := cfg.HeadDim()
	qDim := cfg.NumAttentionHeads * hd
	kvDim := cfg.NumKeyValueHeads * hd

	mkHost := func(n int, scale float32, seed int) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = float32(math.Sin(float64(i*7+seed))) * scale
		}
		return out
	}
	hostW := &ModelWeights{
		EmbedTokens: mkHost(cfg.VocabSize*cfg.HiddenSize, 0.05, 1),
		Norm:        mkHost(cfg.HiddenSize, 1.0, 2),
		LMHead:      mkHost(cfg.VocabSize*cfg.HiddenSize, 0.05, 3),
		Layers:      make([]LayerWeights, cfg.NumHiddenLayers),
	}
	for l := 0; l < cfg.NumHiddenLayers; l++ {
		hostW.Layers[l] = LayerWeights{
			InputNorm: mkHost(cfg.HiddenSize, 1.0, 10+l*10),
			PostNorm:  mkHost(cfg.HiddenSize, 1.0, 11+l*10),
			WQ:        mkHost(qDim*cfg.HiddenSize, 0.04, 12+l*10),
			WK:        mkHost(kvDim*cfg.HiddenSize, 0.04, 13+l*10),
			WV:        mkHost(kvDim*cfg.HiddenSize, 0.04, 14+l*10),
			WO:        mkHost(cfg.HiddenSize*qDim, 0.04, 15+l*10),
			WGate:     mkHost(cfg.IntermediateSize*cfg.HiddenSize, 0.04, 16+l*10),
			WUp:       mkHost(cfg.IntermediateSize*cfg.HiddenSize, 0.04, 17+l*10),
			WDown:     mkHost(cfg.HiddenSize*cfg.IntermediateSize, 0.04, 18+l*10),
		}
	}

	tracker := &cuda.Tracker{}
	gpuW, err := UploadModelToGPU(dev, tracker, hostW, &cfg)
	if err != nil {
		t.Fatalf("UploadModelToGPU: %v", err)
	}
	defer gpuW.Free()

	gm, err := CompileGPUModules(dev)
	if err != nil {
		t.Fatalf("CompileGPUModules: %v", err)
	}
	defer gm.Close()

	attnCompiled, err := nvrtc.Compile(cudaattn.CausalFlashAttentionTemplate,
		nvrtc.WithName("attn.cu"),
		nvrtc.WithDeviceArch(dev),
	)
	if err != nil {
		t.Fatalf("Compile attn.cu: %v", err)
	}
	attnMod, err := loadCUDAProgram(dev, attnCompiled)
	if err != nil {
		t.Fatalf("loadCUDAProgram(attn): %v", err)
	}
	defer attnMod.Close()
	rawAttn, err := attnMod.Function("CausalFlashAttentionDecode")
	if err != nil {
		t.Fatalf("Function(CausalFlashAttentionDecode): %v", err)
	}
	attnFn, err := newBoundedKernel(dev, rawAttn)
	if err != nil {
		t.Fatalf("newBoundedKernel: %v", err)
	}

	const argmaxSrc = `
extern "C" __global__ void TestArgmaxSample(const float* __restrict__ logits, int* __restrict__ out, int vocab) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        float best = logits[0];
        int best_i = 0;
        for (int i = 1; i < vocab; ++i) {
            if (logits[i] > best) {
                best = logits[i];
                best_i = i;
            }
        }
        out[0] = best_i;
    }
}
`
	sampleCompiled, err := nvrtc.Compile(argmaxSrc,
		nvrtc.WithName("sample.cu"),
		nvrtc.WithDeviceArch(dev),
	)
	if err != nil {
		t.Fatalf("Compile sample.cu: %v", err)
	}
	sampleMod, err := loadCUDAProgram(dev, sampleCompiled)
	if err != nil {
		t.Fatalf("loadCUDAProgram(sample): %v", err)
	}
	defer sampleMod.Close()
	sampleFn, err := sampleMod.Function("TestArgmaxSample")
	if err != nil {
		t.Fatalf("Function(TestArgmaxSample): %v", err)
	}

	stream, err := dev.NewStream()
	if err != nil {
		t.Fatalf("NewStream: %v", err)
	}
	defer stream.Close()

	kvEager, err := cudakv.NewTracked(dev, tracker, cfg.NumHiddenLayers, cfg.NumKeyValueHeads, hd, cfg.MaxSeqLen)
	if err != nil {
		t.Fatalf("NewTracked(eager): %v", err)
	}
	defer kvEager.Close()

	spEager, err := NewGPUScratchpad(dev, tracker, &cfg)
	if err != nil {
		t.Fatalf("NewGPUScratchpad(eager): %v", err)
	}
	defer spEager.Free()
	spEager.graph = nil

	kvGraph, err := cudakv.NewTracked(dev, tracker, cfg.NumHiddenLayers, cfg.NumKeyValueHeads, hd, cfg.MaxSeqLen)
	if err != nil {
		t.Fatalf("NewTracked(graph): %v", err)
	}
	defer kvGraph.Close()

	spGraph, err := NewGPUScratchpad(dev, tracker, &cfg)
	if err != nil {
		t.Fatalf("NewGPUScratchpad(graph): %v", err)
	}
	defer spGraph.Free()
	spGraph.graph = &decodeGraph{}

	// Every position the cache holds. The sampled tokens settle on one value
	// after a few steps, so they cannot tell a correct replay from one that
	// attends over the wrong positions; the logits can.
	steps := cfg.MaxSeqLen
	logitsEager := make([]float32, cfg.VocabSize)
	logitsGraph := make([]float32, cfg.VocabSize)
	tokEager := int32(3)
	tokGraph := int32(3)
	for pos := 0; pos < steps; pos++ {
		var err error
		tokEager, err = GPUForwardPassStep(gpuW, &cfg, kvEager, spEager, gm, attnFn, sampleFn, tokEager, pos, stream, true)
		if err != nil {
			t.Fatalf("eager GPUForwardPassStep(pos=%d): %v", pos, err)
		}
		tokGraph, err = spGraph.graph.step(gpuW, &cfg, kvGraph, spGraph, gm, attnFn, sampleFn, tokGraph, pos, stream, nil)
		if err != nil {
			t.Fatalf("graph step(pos=%d): %v", pos, err)
		}
		if tokGraph != tokEager {
			t.Fatalf("pos=%d: graph token=%d != eager token=%d", pos, tokGraph, tokEager)
		}
		if err := dev.WithContext(func() error {
			if err := spEager.Logits.CopyToHost(logitsEager); err != nil {
				return err
			}
			return spGraph.Logits.CopyToHost(logitsGraph)
		}); err != nil {
			t.Fatalf("pos=%d: copy logits: %v", pos, err)
		}
		// The paths launch the same kernels in the same order, and
		// ApplyRoPEDevicePos rotates with ApplyRoPE's arithmetic
		// (TestDecodeGraphRoPEMatchesForward), so the logits are equal
		// bit for bit at every position.
		for i, want := range logitsEager {
			if got := logitsGraph[i]; math.Float32bits(got) != math.Float32bits(want) {
				t.Fatalf("pos=%d: graph logit[%d]=%g, eager %g (diff %g)", pos, i, got, want, got-want)
			}
		}
	}

	if spGraph.graph.rebuilds != 1 {
		t.Fatalf("decodeGraph rebuilds = %d, want 1 (zero per-token cuGraphExecUpdate)", spGraph.graph.rebuilds)
	}
	if spGraph.graph.replays != uint64(steps) {
		t.Fatalf("decodeGraph replays = %d, want %d", spGraph.graph.replays, steps)
	}
}

func TestServeMegakernelDecodeParityAndZeroMemset(t *testing.T) {
	if os.Getenv("LLAMA_MEGAKERNEL_NATIVE") != "1" && os.Getenv("LLAMA_SERVE_IKET_NATIVE") != "1" {
		t.Skip("native qualification pending: LLAMA_MEGAKERNEL_NATIVE=1 required")
	}
	if _, err := lock.Inherited(os.Getenv); err != nil {
		t.Fatalf("native gate enabled without inherited GPU lock: %v", err)
	}

	dev, tracker, w, cfg, cleanup := loadOrBuildServeTestModel(t)
	defer cleanup()

	t.Setenv("LLAMA_SERVE_MEGAKERNEL", "0")
	baseStep, err := newTestServeStep(t, dev, tracker, w, cfg, serveMegaMaxRows)
	if err != nil {
		t.Fatalf("newTestServeStep(baseline): %v", err)
	}
	defer baseStep.close()

	t.Setenv("LLAMA_SERVE_MEGAKERNEL", "1")
	megaStep, err := newTestServeStep(t, dev, tracker, w, cfg, serveMegaMaxRows)
	if err != nil {
		t.Fatalf("newTestServeStep(megakernel): %v", err)
	}
	defer megaStep.close()

	if megaStep.mega == nil {
		t.Fatal("megaStep.mega is nil with LLAMA_SERVE_MEGAKERNEL=1")
	}
	// The check below reads both steps' final norms and the baseline's
	// logits, which the in-kernel head does not write; the head has its
	// own host emulation test.
	megaStep.mega.head = false
	if _, err := tilemega.PrepareCooperativeGrid(
		megaStep.mega.grid.CTAs,
		megaStep.mega.grid.ThreadsPerCTA,
		megaStep.mega.grid.SharedBytes,
		megaStep.mega.grid.MaxActivePerSM,
		megaStep.mega.grid.MultiProcessorCount,
	); err != nil {
		t.Fatalf("PrepareCooperativeGrid validation failed: %v", err)
	}

	lm := make([]float32, w.LMHead.Len())
	if err := dev.WithContext(func() error { return w.LMHead.CopyToHost(lm) }); err != nil {
		t.Fatalf("copy LM head: %v", err)
	}
	// In FP8 mode the baseline's logits are unscaled unless this is on.
	if err := baseStep.setScaleLogits(true); err != nil {
		t.Fatalf("baseStep.setScaleLogits: %v", err)
	}
	baseLogits := func(n int) ([]float32, error) {
		z := make([]float32, n*cfg.VocabSize)
		err := dev.WithContext(func() error { return baseStep.logits.Slice(0, n*cfg.VocabSize).CopyToHost(z) })
		return z, err
	}
	const steps = 4
	ref, emu := serveMegaRefNorms(t, dev, w, cfg, serveMegaMaxRows, steps)
	if os.Getenv("LLAMA_MODEL_PATH") != "" {
		checkServeMegaRefGolden(t, ref, cfg.VocabSize)
	}
	checkServeMegaConditioning(t, ref, emu)
	ctx := context.Background()
	h := cfg.HiddenSize
	readMegaRow := func(r int) []uint16 {
		raw := make([]uint16, h)
		if err := dev.WithContext(func() error { return megaStep.normX.Slice(r*h, (r+1)*h).CopyToHost(raw) }); err != nil {
			t.Fatalf("read megakernel final norm row %d: %v", r, err)
		}
		return raw
	}
	const invariantRow = 7
	var atRow [steps][]uint16
	for _, m := range []int{1, 2, 4, 5, 8, 16} {
		for stepIdx := 0; stepIdx < steps; stepIdx++ {
			rows := make([]serveRow, m)
			outputs := make([]int, m)
			stepRef := make([]float32, 0, m*cfg.HiddenSize)
			stepEmu := make([]float32, 0, m*cfg.HiddenSize)
			for r := 0; r < m; r++ {
				rows[r] = serveRow{
					token: serveMegaToken(stepIdx, r, cfg.VocabSize),
					slot:  r,
					pos:   stepIdx,
				}
				outputs[r] = r
				stepRef = append(stepRef, ref[r][stepIdx]...)
				stepEmu = append(stepEmu, emu[r][stepIdx]...)
			}
			want, err := baseStep.run(ctx, rows, outputs)
			if err != nil {
				t.Fatalf("baseStep.run(m=%d, step=%d): %v", m, stepIdx, err)
			}
			got, err := megaStep.run(ctx, rows, outputs)
			if err != nil {
				t.Fatalf("megaStep.run(m=%d, step=%d): %v", m, stepIdx, err)
			}
			if err := checkServeMegaParity(dev, baseStep, megaStep, stepRef, stepEmu, lm, baseLogits, got, want, t.Logf); err != nil {
				t.Fatalf("m=%d step=%d: %v", m, stepIdx, err)
			}
			if m == 8 {
				atRow[stepIdx] = readMegaRow(invariantRow)
			}
		}
	}

	// The megakernel computes a row the same way at every row count and
	// position, so row invariantRow of the m=8 steps, whose tokens are the
	// ill-conditioned ones at step 1, must come out bit for bit again as
	// the only row of m=1 steps on another slot.
	for stepIdx := 0; stepIdx < steps; stepIdx++ {
		rows := []serveRow{{token: serveMegaToken(stepIdx, invariantRow, cfg.VocabSize), slot: 0, pos: stepIdx}}
		if _, err := megaStep.run(ctx, rows, []int{0}); err != nil {
			t.Fatalf("megaStep.run(m=1, step=%d): %v", stepIdx, err)
		}
		alone := readMegaRow(0)
		if !slices.Equal(alone, atRow[stepIdx]) {
			for j := range alone {
				if alone[j] != atRow[stepIdx][j] {
					t.Fatalf("step %d: row %d's tokens alone on slot 0 give final norm element %d = %g, at m=8 row %d %g",
						stepIdx, invariantRow, j, bfloat16ToFloat32(alone[j]), invariantRow, bfloat16ToFloat32(atRow[stepIdx][j]))
				}
			}
		}
	}

	// Verify monotonic epoch counter advanced without any cudaMemsetAsync reset.
	hostEpoch := make([]uint64, 1)
	if err := dev.WithContext(func() error { return megaStep.mega.readyEpoch.CopyToHost(hostEpoch) }); err != nil {
		t.Fatalf("CopyToHost(readyEpoch): %v", err)
	}
	epoch := hostEpoch[0] >> 32
	if epoch == 0 {
		t.Fatalf("megakernel readyEpoch upper 32 bits = 0 after 24 multi-layer decode steps, want > 0")
	}
}

// serveMegaToken is the token row r feeds at step s of
// TestServeMegakernelDecodeParityAndZeroMemset.
func serveMegaToken(s, r, vocab int) int32 { return int32((s*7 + r*5 + 3) % vocab) }

// serveMegaRefNorms returns, as ref[r][s], the final norm the float32 host
// forward pass ([forwardNorm]) gives for row r at step s of
// TestServeMegakernelDecodeParityAndZeroMemset: slot r fed
// serveMegaToken(s', r) at position s' for s' = 0..s. It reads the weights
// back from w, so it uses the rounded values the kernels see. It returns as
// emu[r][s] the same pass rounding to bfloat16 where the serving step
// stores bfloat16 ([forwardNormRounded]).
func serveMegaRefNorms(t *testing.T, dev *cuda.Device, w *GPUModelWeights, cfg ModelConfig, rows, steps int) (ref, emu [][][]float32) {
	t.Helper()
	start := time.Now()
	hw, err := hostModelWeights(dev, w)
	if err != nil {
		t.Fatalf("read weights to host: %v", err)
	}
	ref, emu = make([][][]float32, rows), make([][][]float32, rows)
	var wg sync.WaitGroup
	for r := range rows {
		for _, out := range []struct {
			norms [][][]float32
			round func([]float32)
		}{{ref, nil}, {emu, roundBF16}} {
			wg.Go(func() {
				kv := NewKVCacheState(cfg.NumHiddenLayers, steps, cfg.NumKeyValueHeads*cfg.HeadDim())
				for s := range steps {
					out.norms[r] = append(out.norms[r], forwardNormRounded(hw, &cfg, kv, serveMegaToken(s, r, cfg.VocabSize), s, out.round))
				}
			})
		}
	}
	wg.Wait()
	for r := range rows {
		for s := range steps {
			if len(ref[r][s]) != cfg.HiddenSize || len(emu[r][s]) != cfg.HiddenSize {
				t.Fatalf("host forward row %d step %d: %d and %d values, want %d", r, s, len(ref[r][s]), len(emu[r][s]), cfg.HiddenSize)
			}
		}
	}
	t.Logf("float32 host reference and its bfloat16 emulation: %d rows x %d steps in %v", rows, steps, time.Since(start).Round(time.Millisecond))
	return ref, emu
}

// checkServeMegaConditioning logs each fixture row's conditioning, the
// bf16 ulps of its largest element by which emu lies farthest from ref, and
// fails if more than serveMegaIllConditionedRows rows exceed
// serveMegaIllConditioned: the conditioning term widens the parity bound,
// so a change that made every row ill-conditioned must not pass as one
// that left them alone.
func checkServeMegaConditioning(t *testing.T, ref, emu [][][]float32) {
	t.Helper()
	var ill []string
	for r := range ref {
		var b strings.Builder
		for s := range ref[r] {
			var top, c float64
			for _, v := range ref[r][s] {
				top = math.Max(top, math.Abs(float64(v)))
			}
			ulp := math.Ldexp(1, math.Ilogb(top)-7)
			for i, v := range ref[r][s] {
				c = math.Max(c, math.Abs(float64(emu[r][s][i])-float64(v))/ulp)
			}
			fmt.Fprintf(&b, " %.2f", c)
			if c > serveMegaIllConditioned {
				ill = append(ill, fmt.Sprintf("row %d step %d (%.2f)", r, s, c))
			}
		}
		t.Logf("row %d conditioning by step:%s", r, b.String())
	}
	if len(ill) > serveMegaIllConditionedRows {
		t.Fatalf("%d rows conditioned over %g bf16 ulps, want at most %d: %s", len(ill), float64(serveMegaIllConditioned), serveMegaIllConditionedRows, strings.Join(ill, ", "))
	}
}

const (
	// serveMegaIllConditioned is the conditioning, in bf16 ulps, above
	// which a fixture row counts as ill-conditioned. On
	// Llama-3.2-1B-Instruct the rows below it reach 8.76 (row 3, step 1).
	serveMegaIllConditioned = 16
	// serveMegaIllConditionedRows is how many fixture rows may be: on
	// Llama-3.2-1B-Instruct, row 7 at step 1 (91 ulps).
	serveMegaIllConditionedRows = 1
)

// roundBF16 rounds each element of v to bfloat16 in place.
func roundBF16(v []float32) {
	for i, x := range v {
		v[i] = bfloat16ToFloat32(float32ToBfloat16(x))
	}
}

// checkServeMegaRefGolden checks the float32 host reference against
// Hugging Face transformers' float32 final norms for the same rows of
// Llama-3.2-1B-Instruct, kept as a subset in
// testdata/megakernel_hf_final_norm.json with their provenance: each
// element must agree within serveMegaRefGoldenULPs bf16 ulps of the HF
// row's largest element.
func checkServeMegaRefGolden(t *testing.T, ref [][][]float32, vocab int) {
	t.Helper()
	data, err := os.ReadFile("testdata/megakernel_hf_final_norm.json")
	if err != nil {
		t.Fatal(err)
	}
	var golden struct {
		Rows []struct {
			Row, Step int
			Tokens    []int32
			Index     []int
			Value     []float64
		}
	}
	if err := json.Unmarshal(data, &golden); err != nil {
		t.Fatalf("parse golden: %v", err)
	}
	if len(golden.Rows) == 0 {
		t.Fatal("golden has no rows")
	}
	worst := 0.0
	for _, g := range golden.Rows {
		for k, tok := range g.Tokens {
			if want := serveMegaToken(k, g.Row, vocab); tok != want {
				t.Fatalf("golden row %d step %d token %d is %d, test feeds %d", g.Row, g.Step, k, tok, want)
			}
		}
		x := ref[g.Row][g.Step]
		var top float64
		for _, v := range g.Value {
			top = math.Max(top, math.Abs(v))
		}
		ulp := math.Ldexp(1, math.Ilogb(top)-7)
		for j, i := range g.Index {
			d := math.Abs(float64(x[i])-g.Value[j]) / ulp
			worst = math.Max(worst, d)
			if d > serveMegaRefGoldenULPs {
				t.Fatalf("row %d step %d element %d: float32 host reference %g, HF %g: %.3f bf16 ulps of %g apart, want <= %g",
					g.Row, g.Step, i, x[i], g.Value[j], d, top, serveMegaRefGoldenULPs)
			}
		}
	}
	t.Logf("float32 host reference within %.3f bf16 ulps of HF float32 on %d golden rows", worst, len(golden.Rows))
}

// serveMegaRefGoldenULPs bounds the float32 host reference's distance from
// HF's float32 final norms, in bf16 ulps of the row's largest element.
const serveMegaRefGoldenULPs = 0.05

// hostModelWeights reads w back as float32 host weights in the layout
// [UploadModelToGPU] takes.
func hostModelWeights(dev *cuda.Device, w *GPUModelWeights) (*ModelWeights, error) {
	read := func(s WeightSlice) ([]float32, error) {
		if s.Len() == 0 {
			return nil, nil
		}
		v := make([]float32, s.Len())
		return v, dev.WithContext(func() error { return s.CopyToHost(v) })
	}
	var errs []error
	get := func(s WeightSlice) []float32 {
		v, err := read(s)
		errs = append(errs, err)
		return v
	}
	hw := &ModelWeights{
		EmbedTokens: get(w.EmbedTokens),
		Norm:        get(w.Norm),
		Layers:      make([]LayerWeights, len(w.Layers)),
	}
	for i, l := range w.Layers {
		hw.Layers[i] = LayerWeights{
			InputNorm: get(l.InputNorm),
			PostNorm:  get(l.PostNorm),
			WQ:        get(l.WQ),
			WK:        get(l.WK),
			WV:        get(l.WV),
			QBias:     get(l.QBias),
			KBias:     get(l.KBias),
			VBias:     get(l.VBias),
			WO:        get(l.WO),
			WGate:     get(l.WGate),
			WUp:       get(l.WUp),
			WDown:     get(l.WDown),
		}
	}
	return hw, errors.Join(errs...)
}

// checkServeMegaParity compares a megakernel step with the baseline step
// that ran the same rows, and both with ref, the float32 host reference
// for those rows' final norms. The two steps sum the residual stream in
// different orders, and the baseline's rounding moves with the NVRTC
// version and the row count, so neither is the other's reference: each
// megakernel element must be no farther from ref than the baseline's is,
// plus serveMegaNormULPs bf16 ulps of the row's largest element, plus the
// row's conditioning: the farthest emu, the host reference rounded to
// bfloat16 where the steps store bfloat16, lies from ref. On most rows
// that is under one ulp, but some token sequences amplify bfloat16 storage
// rounding: on Llama-3.2-1B-Instruct, row 7 at step 1 (tokens 38, 45) has
// emu 91 ulps from ref, Hugging Face bfloat16 125, and the baseline 70 at
// one row and 11 at two or more, each stage of it within float32 rounding
// of its own inputs. A fixed bound there would compare the megakernel with
// the baseline's luck.
// Tokens must then agree unless that norm difference, carried through the
// LM head lm, closes the baseline's logit gap between them, which it reads
// with baseLogits: the loadOrBuildServeTestModel fixture, sin(i+1) in every
// tensor, has top-two logit margins down to a few 1e-6, which one-ulp norm
// differences flip.
//
// The token check has a blind spot. It accepts a megakernel token g in place
// of the baseline's w whenever z[w]-z[g]+shift <= slop, so it cannot tell a
// bug that picks g from rounding when the baseline gap z[w]-z[g] is below
// slop-shift. On this fixture (h=512) slop is 3.5e-5 to 6.3e-5, while the
// top-two margins at the steps that agree are 4.6e-5 to 2.3e-4: a bug that
// returned the baseline's runner-up is caught at step 0 (7.9e-5 behind,
// against a slop of 6.3e-5) but would pass at a step whose margin is under
// about 6e-5. Such a bug must also leave the final norms within
// serveMegaNormULPs, so it lies after the norm, in choosing or placing the
// token.
func checkServeMegaParity(dev *cuda.Device, base, mega *serveStep, ref, emu, lm []float32, baseLogits func(n int) ([]float32, error), got, want []int32, logf func(string, ...any)) error {
	h, vocab := base.cfg.HiddenSize, base.cfg.VocabSize
	n := len(want)
	read := func(s *serveStep) ([]float32, error) {
		raw := make([]uint16, n*h)
		if err := dev.WithContext(func() error { return s.normX.Slice(0, n*h).CopyToHost(raw) }); err != nil {
			return nil, err
		}
		v := make([]float32, len(raw))
		for i, b := range raw {
			v[i] = bfloat16ToFloat32(b)
		}
		return v, nil
	}
	bn, err := read(base)
	if err != nil {
		return err
	}
	mn, err := read(mega)
	if err != nil {
		return err
	}
	if len(ref) != n*h || len(emu) != n*h {
		return fmt.Errorf("reference has %d and %d values, want %d", len(ref), len(emu), n*h)
	}
	worst, maxCond := math.Inf(-1), 0.0
	var errs []error
	var conds []string
	for r := 0; r < n; r++ {
		var top float64
		for i := r * h; i < (r+1)*h; i++ {
			top = math.Max(top, math.Max(math.Abs(float64(bn[i])), math.Abs(float64(mn[i]))))
		}
		ulp := math.Ldexp(1, math.Ilogb(top)-7)
		var cond float64
		for i := r * h; i < (r+1)*h; i++ {
			cond = math.Max(cond, math.Abs(float64(emu[i])-float64(ref[i]))/ulp)
		}
		maxCond = math.Max(maxCond, cond)
		conds = append(conds, fmt.Sprintf("%.2f", cond))
		for i := r * h; i < (r+1)*h; i++ {
			dm := math.Abs(float64(mn[i]) - float64(ref[i]))
			db := math.Abs(float64(bn[i]) - float64(ref[i]))
			worst = math.Max(worst, (dm-db)/ulp)
			if dm > db+(serveMegaNormULPs+cond)*ulp {
				errs = append(errs, fmt.Errorf("row %d final norm element %d: megakernel %g is %.2f bf16 ulps of the row maximum %g from the float32 reference %g, more than %d plus the row's conditioning %.2f past the baseline %g (%.2f ulps)",
					r, i-r*h, mn[i], dm/ulp, top, ref[i], serveMegaNormULPs, cond, bn[i], db/ulp))
				break
			}
		}
	}
	logf("final norms: megakernel at most %.2f bf16 ulps farther from the float32 reference than the baseline; row conditioning %s", worst, strings.Join(conds, " "))
	if err := errors.Join(errs...); err != nil {
		return err
	}
	var logits []float32
	for r := range want {
		if got[r] == want[r] {
			continue
		}
		if logits == nil {
			if logits, err = baseLogits(n); err != nil {
				return err
			}
		}
		// The LM head is linear, so the norm difference shifts the
		// baseline's want-over-got logit gap by exactly shift. The
		// megakernel may pick got only if the shifted gap is within
		// float32 rounding of the two GEMM dot products (4 sqrt(h) ulps
		// of their magnitude) of favoring it.
		var shift, mag float64
		for i := 0; i < h; i++ {
			ww, wg := float64(lm[int(want[r])*h+i]), float64(lm[int(got[r])*h+i])
			shift += float64(mn[r*h+i]-bn[r*h+i]) * (ww - wg)
			mag += math.Max(math.Abs(float64(mn[r*h+i])), math.Abs(float64(bn[r*h+i]))) * (math.Abs(ww) + math.Abs(wg))
		}
		slop := 4 * math.Sqrt(float64(h)) * 0x1p-24 * mag
		z := logits[r*vocab : (r+1)*vocab]
		gap := float64(z[want[r]] - z[got[r]])
		if gap+shift > slop {
			return fmt.Errorf("row %d: megakernel token %d, baseline %d: baseline logit gap %g, shifted %g by the norm difference, exceeds rounding %g", r, got[r], want[r], gap, shift, slop)
		}
		logf("row %d: megakernel token %d, baseline %d: baseline logit gap %g, shifted %g by the norm difference, within rounding %g", r, got[r], want[r], gap, shift, slop)
	}
	return nil
}

// serveMegaNormULPs bounds how much farther, in bf16 ulps of the row's
// largest element, a megakernel final-norm element may be from the float32
// reference than the baseline's, beyond the row's conditioning. Small
// elements differ by three ulps of their own size, so a per-element ulp
// bound is too tight.
const serveMegaNormULPs = 2

// TestServeMegakernelAbortNative checks the abort word on hardware: a cause
// stored before a step, and a sync budget of one nanosecond, which every
// barrier wait passes, each fail that step with its cause. The next step
// then matches the baseline, so the host reset the word and the ready
// counter the stopped grid left mid-epoch.
func TestServeMegakernelAbortNative(t *testing.T) {
	if os.Getenv("LLAMA_MEGAKERNEL_NATIVE") != "1" {
		t.Skip("native qualification pending: LLAMA_MEGAKERNEL_NATIVE=1 required")
	}
	if _, err := lock.Inherited(os.Getenv); err != nil {
		t.Fatalf("native gate enabled without inherited GPU lock: %v", err)
	}
	dev, tracker, w, cfg, cleanup := loadOrBuildServeTestModel(t)
	defer cleanup()
	t.Setenv("LLAMA_SERVE_MEGAKERNEL", "0")
	baseStep, err := newTestServeStep(t, dev, tracker, w, cfg, 8)
	if err != nil {
		t.Fatalf("newTestServeStep(baseline): %v", err)
	}
	defer baseStep.close()
	t.Setenv("LLAMA_SERVE_MEGAKERNEL", "1")
	megaStep, err := newTestServeStep(t, dev, tracker, w, cfg, 8)
	if err != nil {
		t.Fatalf("newTestServeStep(megakernel): %v", err)
	}
	defer megaStep.close()
	if megaStep.mega == nil {
		t.Fatal("megaStep.mega is nil with LLAMA_SERVE_MEGAKERNEL=1")
	}
	ctx := context.Background()
	rows := []serveRow{{token: 3, slot: 0, pos: 0}, {token: 8, slot: 1, pos: 0}}
	outputs := []int{0, 1}
	want, err := baseStep.run(ctx, rows, outputs)
	if err != nil {
		t.Fatal(err)
	}
	m := megaStep.mega
	// The budget is a launch argument, so a graph captured before the
	// change replays the old value: drop the step's graphs with it.
	setBudget := func(ns uint64) {
		m.syncBudgetNs = ns
		megaStep.resetCapturedGraphs()
	}
	tests := []struct {
		name  string
		setup func()
		undo  func()
		cause uint32
	}{
		{"host cause before launch", func() { m.abort.HostSlice()[0] = 42 }, func() {}, 42},
		{"one-nanosecond sync budget", func() { setBudget(1) }, func() { setBudget(serveMegaSyncBudget) }, tilemega.AbortDeadline},
	}
	for pos, tt := range tests {
		tt.setup()
		r := slices.Clone(rows)
		for i := range r {
			r[i].pos = pos + 1
		}
		_, err := megaStep.run(ctx, r, outputs)
		tt.undo()
		if err == nil || !strings.Contains(err.Error(), fmt.Sprintf("abort cause %d", tt.cause)) {
			t.Fatalf("%s: step error %v, want abort cause %d", tt.name, err, tt.cause)
		}
		if got := m.abort.HostSlice()[0]; got != 0 {
			t.Fatalf("%s: abort word %d after the failed step, want it reset to 0", tt.name, got)
		}
		// Recompute position 0 so the comparison does not depend on the
		// KV entries the stopped step may have half written.
		got, err := megaStep.run(ctx, rows, outputs)
		if err != nil {
			t.Fatalf("%s: step after the abort: %v", tt.name, err)
		}
		if !slices.Equal(got, want) {
			t.Fatalf("%s: step after the abort = %v, baseline %v", tt.name, got, want)
		}
	}
}

func TestServeMegakernelL4Qualification(t *testing.T) {
	if os.Getenv("LLAMA_MEGAKERNEL_L4_QUAL") != "1" {
		t.Skip("native qualification pending: LLAMA_MEGAKERNEL_L4_QUAL=1 required")
	}
	if _, err := lock.Inherited(os.Getenv); err != nil {
		t.Fatalf("native gate enabled without inherited GPU lock: %v", err)
	}
	modelPath := os.Getenv("LLAMA_MODEL_PATH")
	if modelPath == "" {
		t.Fatal("LLAMA_MEGAKERNEL_L4_QUAL=1 requires LLAMA_MODEL_PATH pointing to Llama-3.2-1B-Instruct")
	}

	cfg := Llama3_2_1BConfig(modelPath)
	cfg.Precision = "bf16"
	cfg.MaxSeqLen = 512
	eng, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatalf("GetOrCompileEngine(%q): %v", modelPath, err)
	}
	dev, tracker, w, mCfg := eng.dev, eng.memory, eng.weights, eng.mCfg

	t.Setenv("LLAMA_SERVE_MEGAKERNEL", "0")
	baseStep, err := newTestServeStep(t, dev, tracker, w, mCfg, 8)
	if err != nil {
		t.Fatalf("newTestServeStep(baseline): %v", err)
	}
	defer baseStep.close()
	if err := baseStep.setScaleLogits(true); err != nil {
		t.Fatalf("baseStep.setScaleLogits: %v", err)
	}

	t.Setenv("LLAMA_SERVE_MEGAKERNEL", "1")
	megaStep, err := newTestServeStep(t, dev, tracker, w, mCfg, 8)
	if err != nil {
		t.Fatalf("newTestServeStep(megakernel): %v", err)
	}
	defer megaStep.close()
	if err := megaStep.setScaleLogits(true); err != nil {
		t.Fatalf("megaStep.setScaleLogits: %v", err)
	}
	if megaStep.mega == nil {
		t.Fatal("megaStep.mega is nil")
	}
	t.Logf("MEGA_GRID ctas=%d threads=%d maxActivePerSM=%d sms=%d maxResident=%d",
		megaStep.mega.grid.CTAs, megaStep.mega.grid.ThreadsPerCTA,
		megaStep.mega.grid.MaxActivePerSM, megaStep.mega.grid.MultiProcessorCount,
		megaStep.mega.grid.MaxResidentCTAs())

	ctx := context.Background()

	// Build 4 distinct tokenized prompts so slots 0..3 hold real KV prefixes.
	prompts := []string{
		"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nExplain how a GPU warp scheduler hides global memory latency in three concise sentences.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
		"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nList the first eight prime numbers in ascending order.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
		"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nWhat is the capital city of Japan and what island is it on?<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
		"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nWrite a short formula for kinetic energy in classical mechanics.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
	}
	promptToks := make([][]int32, len(prompts))
	for i, p := range prompts {
		toks, err := eng.tokenizer.Encode(p)
		if err != nil {
			t.Fatalf("Encode prompt %d: %v", i, err)
		}
		if len(toks) < 8 {
			t.Fatalf("prompt %d too short: %d tokens", i, len(toks))
		}
		promptToks[i] = toks
	}

	prefillSlots := func(step *serveStep, numSlots int) ([]int32, []int) {
		firstTok := make([]int32, numSlots)
		nextPos := make([]int, numSlots)
		for sIdx := 0; sIdx < numSlots; sIdx++ {
			pt := promptToks[sIdx]
			rows := make([]serveRow, len(pt))
			for j, tok := range pt {
				rows[j] = serveRow{token: tok, slot: sIdx, pos: j}
			}
			out, err := step.run(ctx, rows, []int{len(pt) - 1})
			if err != nil {
				t.Fatalf("prefill slot %d: %v", sIdx, err)
			}
			firstTok[sIdx] = out[0]
			nextPos[sIdx] = len(pt)
		}
		return firstTok, nextPos
	}

	readLogits := func(step *serveStep, mo int) []float32 {
		host := make([]float32, mo*mCfg.VocabSize)
		if err := dev.WithContext(func() error {
			return step.logits.Slice(0, mo*mCfg.VocabSize).CopyToHost(host)
		}); err != nil {
			t.Fatalf("CopyToHost(logits): %v", err)
		}
		return host
	}

	top2Margin := func(logits []float32) float32 {
		best1, best2 := float32(math.Inf(-1)), float32(math.Inf(-1))
		for _, v := range logits {
			if v > best1 {
				best2 = best1
				best1 = v
			} else if v > best2 {
				best2 = v
			}
		}
		return best1 - best2
	}

	// 1. CUPTI Activity Count: Launches & GPU Kernels per Token (Normal Graph vs Megakernel Graph vs Megakernel Eager).
	t.Run("CUPTILaunchesPerToken", func(t *testing.T) {
		const traceTokens = 32
		measureCUPTI := func(label string, step *serveStep, eager bool, batchM int) (kernelsPerTok, graphLaunchPerTok, driverLaunchPerTok, runtimeLaunchPerTok, memsetsPerTok float64) {
			prevEager := step.eager
			step.eager = eager
			defer func() { step.eager = prevEager }()

			initTok, initPos := prefillSlots(step, batchM)
			// Warm up 4 decode steps so graph capture & workspace setup happen outside CUPTI.
			rows := make([]serveRow, batchM)
			outs := make([]int, batchM)
			for r := 0; r < batchM; r++ {
				rows[r] = serveRow{token: initTok[r], slot: r, pos: initPos[r]}
				outs[r] = r
			}
			for wStep := 0; wStep < 4; wStep++ {
				next, err := step.run(ctx, rows, outs)
				if err != nil {
					t.Fatalf("%s warmup step %d: %v", label, wStep, err)
				}
				for r := 0; r < batchM; r++ {
					rows[r].token = next[r]
					rows[r].pos++
				}
			}
			if err := dev.WithContext(driver.CtxSynchronize); err != nil {
				t.Fatalf("%s pre-CUPTI sync: %v", label, err)
			}

			sess, err := cuptix.StartActivity(cuptix.ActivityConfig{
				Kinds: []cupti.ActivityKind{
					cupti.ActivityKindConcurrentKernel,
					cupti.ActivityKindDriver,
					cupti.ActivityKindRuntime,
					cupti.ActivityKindMemset,
				},
				BufferBytes:          4 << 20,
				MaxBuffers:           32,
				MaxRecords:           200000,
				UnfilteredDriverAPIs: true,
			})
			if sess != nil {
				defer sess.Close()
			}
			if err != nil {
				t.Fatalf("cuptiactivity.Start(%s): %v", label, err)
			}

			for tokIdx := 0; tokIdx < traceTokens; tokIdx++ {
				next, err := step.run(ctx, rows, outs)
				if err != nil {
					t.Fatalf("%s step %d: %v", label, tokIdx, err)
				}
				for r := 0; r < batchM; r++ {
					rows[r].token = next[r]
					rows[r].pos++
				}
			}
			if err := dev.WithContext(driver.CtxSynchronize); err != nil {
				t.Fatalf("%s post-CUPTI sync: %v", label, err)
			}
			if err := sess.Close(); err != nil {
				t.Fatalf("cuptiactivity.Close(%s): %v", label, err)
			}
			res := sess.Result()
			if !res.Closed || res.PendingBuffers != 0 || res.RefusedBuffers != 0 || res.DroppedRecords != 0 || res.IncompleteRecords != 0 || res.FirstError != nil {
				t.Fatalf("%s unclean CUPTI result: closed=%v pending=%d refused=%d dropped=%d incomplete=%d err=%v",
					label, res.Closed, res.PendingBuffers, res.RefusedBuffers, res.DroppedRecords, res.IncompleteRecords, res.FirstError)
			}

			var totalKernels, graphKernels, memsets int
			kernelNames := map[string]int{}
			kernelNanos := map[string]uint64{}
			kernelRegs := map[string]uint16{}
			kernelLocalMem := map[string]uint32{}
			driverCalls := map[string]int{}
			runtimeCalls := map[string]int{}
			for _, rec := range res.Records {
				switch rec.Kind {
				case cupti.ActivityKindConcurrentKernel:
					totalKernels++
					if rec.GraphID != 0 {
						graphKernels++
					}
					kernelNames[rec.Name]++
					if rec.Complete && rec.End >= rec.Start {
						kernelNanos[rec.Name] += (rec.End - rec.Start)
					}
					kernelRegs[rec.Name] = rec.RegistersPerThread
					if rec.LocalMemoryPerThread > kernelLocalMem[rec.Name] {
						kernelLocalMem[rec.Name] = rec.LocalMemoryPerThread
					}
				case cupti.ActivityKindMemset:
					memsets++
				case cupti.ActivityKindDriver:
					name, err := cupti.GetCallbackName(cupti.CbDomainDriverApi, rec.CallbackID)
					if err == nil {
						driverCalls[name]++
					}
				case cupti.ActivityKindRuntime:
					name, err := cupti.GetCallbackName(cupti.CbDomainRuntimeApi, rec.CallbackID)
					if err == nil {
						runtimeCalls[name]++
					}
				}
			}

			var cuGraphLaunches, cuKernelLaunches, cudaRuntimeLaunches int
			for name, cnt := range driverCalls {
				switch name {
				case "cuGraphLaunch", "cuGraphLaunch_ptsz":
					cuGraphLaunches += cnt
				case "cuLaunchKernel", "cuLaunchKernel_ptsz", "cuLaunchKernelEx", "cuLaunchKernelEx_ptsz", "cuLaunchCooperativeKernel", "cuLaunchCooperativeKernel_ptsz":
					cuKernelLaunches += cnt
				}
			}
			for name, cnt := range runtimeCalls {
				if strings.HasPrefix(name, "cudaLaunch") || strings.HasPrefix(name, "cudaGraphLaunch") {
					cudaRuntimeLaunches += cnt
				}
			}

			kernelsPerTok = float64(totalKernels) / float64(traceTokens)
			graphLaunchPerTok = float64(cuGraphLaunches) / float64(traceTokens)
			driverLaunchPerTok = float64(cuKernelLaunches) / float64(traceTokens)
			runtimeLaunchPerTok = float64(cudaRuntimeLaunches) / float64(traceTokens)
			memsetsPerTok = float64(memsets) / float64(traceTokens)

			t.Logf("CUPTI_LAUNCHES label=%s batchM=%d steps=%d total_gpu_kernels=%d (%.2f/step, graph_node_kernels=%d) cuGraphLaunch=%d (%.2f/step) cuLaunchKernel=%d (%.2f/step) cudaLaunchRuntime=%d (%.2f/step) memsets=%d (%.2f/step)",
				label, batchM, traceTokens, totalKernels, kernelsPerTok, graphKernels,
				cuGraphLaunches, graphLaunchPerTok, cuKernelLaunches, driverLaunchPerTok,
				cudaRuntimeLaunches, runtimeLaunchPerTok, memsets, memsetsPerTok)

			type kv struct {
				k string
				v int
			}
			var sortedK []kv
			var sumKernelNs uint64
			for k, v := range kernelNames {
				sortedK = append(sortedK, kv{k, v})
				sumKernelNs += kernelNanos[k]
			}
			sort.Slice(sortedK, func(i, j int) bool { return kernelNanos[sortedK[i].k] > kernelNanos[sortedK[j].k] })
			t.Logf("  CUPTI_SUM_KERNEL_MS label=%s batchM=%d sum_kernel_ms_per_step=%.4f",
				label, batchM, float64(sumKernelNs)/1e6/float64(traceTokens))
			for _, item := range sortedK {
				msPerStep := float64(kernelNanos[item.k]) / 1e6 / float64(traceTokens)
				t.Logf("  CUPTI_KERNEL label=%s count=%d (%.2f/step) ms_per_step=%.4f regs=%d local_mem=%d name=%s",
					label, item.v, float64(item.v)/float64(traceTokens), msPerStep,
					kernelRegs[item.k], kernelLocalMem[item.k], item.k)
				if item.k == "ServePersistentDecodeMegakernel" && kernelLocalMem[item.k] != 0 {
					t.Fatalf("ServePersistentDecodeMegakernel spilled registers to local memory: local_mem=%d bytes/thread", kernelLocalMem[item.k])
				}
			}
			return
		}

		for _, batchM := range []int{1, 4} {
			gK, gGL, gKL, gRL, gMem := measureCUPTI("normal_graph", baseStep, false, batchM)
			mGK, mGGL, mGKL, mGRL, mGMem := measureCUPTI("megakernel_graph", megaStep, false, batchM)
			mEK, mEGL, mEKL, mERL, mEMem := measureCUPTI("megakernel_eager", megaStep, true, batchM)

			if gK < 140 || gGL != 1.0 || gKL != 0.0 || gMem != 0.0 {
				t.Fatalf("unexpected normal_graph M=%d CUPTI counts: kernels=%.2f graphLaunch=%.2f driverLaunch=%.2f runtimeLaunch=%.2f memsets=%.2f",
					batchM, gK, gGL, gKL, gRL, gMem)
			}
			if mGK != 3.0 || mGGL != 1.0 || mGKL != 0.0 || mGMem != 0.0 {
				t.Fatalf("unexpected megakernel_graph M=%d CUPTI counts: kernels=%.2f (want 3.00) graphLaunch=%.2f (want 1.00) driverLaunch=%.2f (want 0.00) runtimeLaunch=%.2f memsets=%.2f (want 0.00)",
					batchM, mGK, mGGL, mGKL, mGRL, mGMem)
			}
			if mEK != 3.0 || mEGL != 0.0 || mEKL < 2.0 || mEMem != 0.0 {
				t.Fatalf("unexpected megakernel_eager M=%d CUPTI counts: kernels=%.2f (want 3.00) graphLaunch=%.2f (want 0.00) driverLaunch=%.2f (want >=2.00) runtimeLaunch=%.2f memsets=%.2f (want 0.00)",
					batchM, mEK, mEGL, mEKL, mERL, mEMem)
			}
		}
	})

	// 1b. Intra-Megakernel %globaltimer Breakdown (Grid Barrier vs GEMV Bandwidth vs L4 261.6 GB/s Ceiling).
	t.Run("IKETGlobaltimerAndBandwidthBreakdown", func(t *testing.T) {
		const (
			profSteps    = 32
			l4CeilingGBs = 261.6
		)
		h := float64(mCfg.HiddenSize)
		inter := float64(mCfg.IntermediateSize)
		hd := float64(mCfg.HeadDim())
		qDim := float64(mCfg.NumAttentionHeads) * hd
		kvDim := float64(mCfg.NumKeyValueHeads) * hd
		qkvDim := qDim + 2*kvDim
		layers := float64(mCfg.NumHiddenLayers)
		vocab := float64(mCfg.VocabSize)

		qkvBytes := layers * qkvDim * h * 2.0
		oBytes := layers * h * qDim * 2.0
		gateUpBytes := layers * (2.0 * inter) * h * 2.0
		downBytes := layers * h * inter * 2.0
		layerGemmBytes := qkvBytes + oBytes + gateUpBytes + downBytes
		lmHeadBytes := vocab * h * 2.0
		totalWeightBytes := layerGemmBytes + lmHeadBytes
		numBarriers := 1 + mCfg.NumHiddenLayers*8

		for _, batchM := range []int{1, 4} {
			initTok, initPos := prefillSlots(megaStep, batchM)
			rows := make([]serveRow, batchM)
			outs := make([]int, batchM)
			for r := 0; r < batchM; r++ {
				rows[r] = serveRow{token: initTok[r], slot: r, pos: initPos[r]}
				outs[r] = r
			}

			// Enable %globaltimer profiling in eager mode so profPtr != 0 is passed.
			megaStep.mega.enableProf = true
			megaStep.eager = true
			// Warmup 4 steps, then zero profBuf and run profSteps.
			for wStep := 0; wStep < 4; wStep++ {
				next, err := megaStep.run(ctx, rows, outs)
				if err != nil {
					megaStep.mega.enableProf = false
					megaStep.eager = false
					t.Fatalf("prof warmup: %v", err)
				}
				for r := 0; r < batchM; r++ {
					rows[r].token = next[r]
					rows[r].pos++
				}
			}
			if err := dev.WithContext(func() error {
				if err := megaStep.stream.Synchronize(ctx); err != nil {
					return err
				}
				return megaStep.mega.profBuf.CopyFromHost(make([]uint64, serveMegaProfSlots))
			}); err != nil {
				megaStep.mega.enableProf = false
				megaStep.eager = false
				t.Fatalf("zero profBuf: %v", err)
			}

			for sIdx := 0; sIdx < profSteps; sIdx++ {
				next, err := megaStep.run(ctx, rows, outs)
				if err != nil {
					megaStep.mega.enableProf = false
					megaStep.eager = false
					t.Fatalf("prof step %d: %v", sIdx, err)
				}
				for r := 0; r < batchM; r++ {
					rows[r].token = next[r]
					rows[r].pos++
				}
			}
			hostProf := make([]uint64, serveMegaProfSlots)
			if err := dev.WithContext(func() error {
				if err := megaStep.stream.Synchronize(ctx); err != nil {
					return err
				}
				return megaStep.mega.profBuf.CopyToHost(hostProf)
			}); err != nil {
				megaStep.mega.enableProf = false
				megaStep.eager = false
				t.Fatalf("read profBuf: %v", err)
			}
			megaStep.mega.enableProf = false
			megaStep.eager = false

			msOf := func(slot int) float64 {
				return float64(hostProf[slot]) / 1e6 / float64(profSteps)
			}
			gbsOf := func(bytes, ms float64) float64 {
				if ms <= 0 {
					return 0
				}
				return (bytes / 1e9) / (ms / 1e3)
			}

			barrierMs := msOf(serveMegaProfGridBarrier)
			embedMs := msOf(serveMegaProfEmbed)
			inNormMs := msOf(serveMegaProfInNorm)
			qkvMs := msOf(serveMegaProfQKV)
			ropeMs := msOf(serveMegaProfRoPEKV)
			attnMs := msOf(serveMegaProfGQAAttn)
			oMs := msOf(serveMegaProfOProj)
			postNormMs := msOf(serveMegaProfPostNorm)
			gateUpMs := msOf(serveMegaProfGateUpSwiGLU)
			downMs := msOf(serveMegaProfDownProj)
			finalNormMs := msOf(serveMegaProfFinalNorm)

			gemvMs := qkvMs + oMs + gateUpMs + downMs
			nonGemvMs := embedMs + inNormMs + ropeMs + attnMs + postNormMs + finalNormMs
			totalMegaMs := barrierMs + gemvMs + nonGemvMs
			gemvGBs := gbsOf(layerGemmBytes, gemvMs)
			megaTotalGBs := gbsOf(layerGemmBytes, totalMegaMs)

			t.Logf("MEGA_BREAKDOWN batchM=%d steps=%d total_mega_ms=%.4f (%.1f GB/s, %.1f%% of %.1f GB/s) gemv_ms=%.4f (%.1f GB/s, %.1f%% of %.1f GB/s) grid_barrier_ms=%.4f (%d barriers, %.2f us/barrier, %.1f%% of mega) non_gemv_ms=%.4f (%.1f%% of mega) layer_weight_GB=%.4f step_weight_GB=%.4f",
				batchM, profSteps,
				totalMegaMs, megaTotalGBs, 100*megaTotalGBs/l4CeilingGBs, l4CeilingGBs,
				gemvMs, gemvGBs, 100*gemvGBs/l4CeilingGBs, l4CeilingGBs,
				barrierMs, numBarriers, (barrierMs*1000)/float64(numBarriers), 100*barrierMs/totalMegaMs,
				nonGemvMs, 100*nonGemvMs/totalMegaMs,
				layerGemmBytes/1e9, totalWeightBytes/1e9)
			t.Logf("  MEGA_STAGE batchM=%d qkv_ms=%.4f (%.1f GB/s) o_ms=%.4f (%.1f GB/s) gate_up_swiglu_ms=%.4f (%.1f GB/s) down_ms=%.4f (%.1f GB/s)",
				batchM,
				qkvMs, gbsOf(qkvBytes, qkvMs),
				oMs, gbsOf(oBytes, oMs),
				gateUpMs, gbsOf(gateUpBytes, gateUpMs),
				downMs, gbsOf(downBytes, downMs))
			t.Logf("  MEGA_NON_GEMV batchM=%d embed_ms=%.4f in_norm_ms=%.4f rope_kv_ms=%.4f gqa_attn_ms=%.4f post_norm_ms=%.4f final_norm_ms=%.4f",
				batchM, embedMs, inNormMs, ropeMs, attnMs, postNormMs, finalNormMs)
		}
	})

	// 2. Greedy Token & Logit Parity on 16-Layer Llama-3.2-1B-Instruct + Mutant Control.
	t.Run("GreedyTokenParityAndMutantControl", func(t *testing.T) {
		const genSteps = 64
		for _, batchM := range []int{1, 4} {
			baseTok, basePos := prefillSlots(baseStep, batchM)
			megaTok, megaPos := prefillSlots(megaStep, batchM)
			for r := 0; r < batchM; r++ {
				if baseTok[r] != megaTok[r] {
					t.Fatalf("M=%d prefill token[%d]: base=%d mega=%d", batchM, r, baseTok[r], megaTok[r])
				}
			}

			// Teacher-forced step-by-step greedy parity & logit diff across 64 decode steps.
			tfMatches := 0
			tfTotal := genSteps * batchM
			var maxStepLogitDiff float32
			var maxFlipMargin float32
			tfRowsBase := make([]serveRow, batchM)
			tfRowsMega := make([]serveRow, batchM)
			outs := make([]int, batchM)
			for r := 0; r < batchM; r++ {
				tfRowsBase[r] = serveRow{token: baseTok[r], slot: r, pos: basePos[r]}
				tfRowsMega[r] = serveRow{token: megaTok[r], slot: r, pos: megaPos[r]}
				outs[r] = r
			}
			for sIdx := 0; sIdx < genSteps; sIdx++ {
				wantOut, err := baseStep.run(ctx, tfRowsBase, outs)
				if err != nil {
					t.Fatalf("M=%d baseStep.run(step=%d): %v", batchM, sIdx, err)
				}
				gotOut, err := megaStep.run(ctx, tfRowsMega, outs)
				if err != nil {
					t.Fatalf("M=%d megaStep.run(step=%d): %v", batchM, sIdx, err)
				}
				baseLogits := readLogits(baseStep, batchM)
				megaLogits := readLogits(megaStep, batchM)
				for i := range baseLogits {
					d := float32(math.Abs(float64(baseLogits[i] - megaLogits[i])))
					if d > maxStepLogitDiff {
						maxStepLogitDiff = d
					}
				}
				for r := 0; r < batchM; r++ {
					rowLogits := baseLogits[r*mCfg.VocabSize : (r+1)*mCfg.VocabSize]
					margin := top2Margin(rowLogits)
					if wantOut[r] == gotOut[r] {
						tfMatches++
					} else {
						if margin > maxFlipMargin {
							maxFlipMargin = margin
						}
						t.Logf("NEAR_TIE_FLIP M=%d step=%d slot=%d want=%d got=%d base_top2_margin=%.6f",
							batchM, sIdx, r, wantOut[r], gotOut[r], margin)
						if margin > 0.25 {
							t.Fatalf("M=%d step=%d slot=%d: non-near-tie token mismatch want=%d got=%d margin=%.6f",
								batchM, sIdx, r, wantOut[r], gotOut[r], margin)
						}
					}
					// Advance both with baseStep's token for teacher-forced alignment.
					tfRowsBase[r].token = wantOut[r]
					tfRowsBase[r].pos++
					tfRowsMega[r].token = wantOut[r]
					tfRowsMega[r].pos++
				}
			}

			// Free-running autoregressive greedy rollout across 64 decode steps.
			baseTokAR, basePosAR := prefillSlots(baseStep, batchM)
			megaTokAR, megaPosAR := prefillSlots(megaStep, batchM)
			arRowsBase := make([]serveRow, batchM)
			arRowsMega := make([]serveRow, batchM)
			for r := 0; r < batchM; r++ {
				arRowsBase[r] = serveRow{token: baseTokAR[r], slot: r, pos: basePosAR[r]}
				arRowsMega[r] = serveRow{token: megaTokAR[r], slot: r, pos: megaPosAR[r]}
			}
			arMatches := 0
			firstDivStep := make([]int, batchM)
			firstDivMargin := make([]float32, batchM)
			for r := range firstDivStep {
				firstDivStep[r] = -1
			}
			for sIdx := 0; sIdx < genSteps; sIdx++ {
				wantOut, err := baseStep.run(ctx, arRowsBase, outs)
				if err != nil {
					t.Fatalf("AR M=%d baseStep.run(step=%d): %v", batchM, sIdx, err)
				}
				gotOut, err := megaStep.run(ctx, arRowsMega, outs)
				if err != nil {
					t.Fatalf("AR M=%d megaStep.run(step=%d): %v", batchM, sIdx, err)
				}
				baseLogits := readLogits(baseStep, batchM)
				for r := 0; r < batchM; r++ {
					if wantOut[r] == gotOut[r] {
						arMatches++
					} else if firstDivStep[r] == -1 {
						firstDivStep[r] = sIdx
						firstDivMargin[r] = top2Margin(baseLogits[r*mCfg.VocabSize : (r+1)*mCfg.VocabSize])
					}
					arRowsBase[r].token = wantOut[r]
					arRowsBase[r].pos++
					arRowsMega[r].token = gotOut[r]
					arRowsMega[r].pos++
				}
			}
			t.Logf("GREEDY_PARITY M=%d steps=%d teacher_forced=%d/%d (%.2f%%) max_logit_diff=%.6f max_flip_margin=%.6f autoregressive=%d/%d (%.2f%%) first_div_step=%v first_div_margin=%v",
				batchM, genSteps, tfMatches, tfTotal, 100*float64(tfMatches)/float64(tfTotal),
				maxStepLogitDiff, maxFlipMargin,
				arMatches, tfTotal, 100*float64(arMatches)/float64(tfTotal),
				firstDivStep, firstDivMargin)
		}

		// Positive control mutant: omitResidual=1 (eager so cached graph isn't replayed) MUST fail parity loudly.
		baseTokM, basePosM := prefillSlots(baseStep, 1)
		megaTokM, megaPosM := prefillSlots(megaStep, 1)
		mRowBase := []serveRow{{token: baseTokM[0], slot: 0, pos: basePosM[0]}}
		mRowMega := []serveRow{{token: megaTokM[0], slot: 0, pos: megaPosM[0]}}
		wantClean, err := baseStep.run(ctx, mRowBase, []int{0})
		if err != nil {
			t.Fatalf("mutant control baseStep: %v", err)
		}
		cleanLogits := readLogits(baseStep, 1)

		megaStep.mega.omitResidual = 1
		megaStep.eager = true
		gotMut, err := megaStep.run(ctx, mRowMega, []int{0})
		megaStep.mega.omitResidual = 0
		megaStep.eager = false
		if err != nil {
			t.Fatalf("mutant control megaStep: %v", err)
		}
		mutLogits := readLogits(megaStep, 1)
		var mutMaxDiff float32
		for i := range cleanLogits {
			d := float32(math.Abs(float64(cleanLogits[i] - mutLogits[i])))
			if d > mutMaxDiff {
				mutMaxDiff = d
			}
		}
		t.Logf("MUTANT_POSITIVE_CONTROL omitResidual=1 clean_tok=%d mut_tok=%d max_logit_diff=%.6f", wantClean[0], gotMut[0], mutMaxDiff)
		if mutMaxDiff < 1.0 || gotMut[0] == wantClean[0] {
			t.Fatalf("omitResidual=1 mutant control did not fire: clean=%d mut=%d maxDiff=%.6f", wantClean[0], gotMut[0], mutMaxDiff)
		}
	})

	// 3. Paired 20-Round ABBA TPOT Timing at c=1 (M=1) and c=4 (M=4).
	t.Run("TPOT_ABBA_C1_and_C4", func(t *testing.T) {
		const (
			abbaPairs   = 20
			stepsPerLeg = 32
			warmupSteps = 8
		)

		median := func(xs []float64) float64 {
			cp := slices.Clone(xs)
			sort.Float64s(cp)
			n := len(cp)
			if n == 0 {
				return 0
			}
			if n%2 == 1 {
				return cp[n/2]
			}
			return 0.5 * (cp[n/2-1] + cp[n/2])
		}

		for _, batchM := range []int{1, 4} {
			baseTok, basePos := prefillSlots(baseStep, batchM)
			megaTok, megaPos := prefillSlots(megaStep, batchM)

			evStartBase, err := dev.NewEvent()
			if err != nil {
				t.Fatal(err)
			}
			defer evStartBase.Close()
			evEndBase, err := dev.NewEvent()
			if err != nil {
				t.Fatal(err)
			}
			defer evEndBase.Close()

			evStartMega, err := dev.NewEvent()
			if err != nil {
				t.Fatal(err)
			}
			defer evStartMega.Close()
			evEndMega, err := dev.NewEvent()
			if err != nil {
				t.Fatal(err)
			}
			defer evEndMega.Close()

			runLeg := func(step *serveStep, evS, evE *cuda.Event, initTok []int32, initPos []int, nSteps int) (gpuMsPerStep, wallMsPerStep float64) {
				rows := make([]serveRow, batchM)
				outs := make([]int, batchM)
				for r := 0; r < batchM; r++ {
					rows[r] = serveRow{token: initTok[r], slot: r, pos: initPos[r]}
					outs[r] = r
				}
				if err := dev.WithContext(func() error {
					if err := step.stream.Synchronize(ctx); err != nil {
						return err
					}
					return evS.Record(step.stream)
				}); err != nil {
					t.Fatalf("evS.Record: %v", err)
				}
				t0 := time.Now()
				for sIdx := 0; sIdx < nSteps; sIdx++ {
					next, err := step.run(ctx, rows, outs)
					if err != nil {
						t.Fatalf("ABBA leg step %d: %v", sIdx, err)
					}
					for r := 0; r < batchM; r++ {
						rows[r].token = next[r]
						rows[r].pos++
					}
				}
				if err := dev.WithContext(func() error {
					if err := evE.Record(step.stream); err != nil {
						return err
					}
					return step.stream.Synchronize(ctx)
				}); err != nil {
					t.Fatalf("evE.Record/Sync: %v", err)
				}
				wallDur := time.Since(t0)
				gpuDur, err := evE.ElapsedSince(evS)
				if err != nil {
					t.Fatalf("ElapsedSince: %v", err)
				}
				gpuMsPerStep = float64(gpuDur.Nanoseconds()) / 1e6 / float64(nSteps)
				wallMsPerStep = float64(wallDur.Nanoseconds()) / 1e6 / float64(nSteps)
				return
			}

			// Warm up both paths so graphs are instantiated and clocks settle.
			_, _ = runLeg(baseStep, evStartBase, evEndBase, baseTok, basePos, warmupSteps)
			_, _ = runLeg(megaStep, evStartMega, evEndMega, megaTok, megaPos, warmupSteps)

			var aGPU, bGPU, aWall, bWall, aaNoiseGPU []float64
			megaFaster, megaSlower := 0, 0
			for p := 0; p < abbaPairs; p++ {
				// ABBA: A1 (normal graph), B1 (megakernel), B2 (megakernel), A2 (normal graph)
				a1G, a1W := runLeg(baseStep, evStartBase, evEndBase, baseTok, basePos, stepsPerLeg)
				b1G, b1W := runLeg(megaStep, evStartMega, evEndMega, megaTok, megaPos, stepsPerLeg)
				b2G, b2W := runLeg(megaStep, evStartMega, evEndMega, megaTok, megaPos, stepsPerLeg)
				a2G, a2W := runLeg(baseStep, evStartBase, evEndBase, baseTok, basePos, stepsPerLeg)

				aMeanG := 0.5 * (a1G + a2G)
				bMeanG := 0.5 * (b1G + b2G)
				aMeanW := 0.5 * (a1W + a2W)
				bMeanW := 0.5 * (b1W + b2W)

				aGPU = append(aGPU, aMeanG)
				bGPU = append(bGPU, bMeanG)
				aWall = append(aWall, aMeanW)
				bWall = append(bWall, bMeanW)
				aaNoiseGPU = append(aaNoiseGPU, a2G-a1G)

				if bMeanG < aMeanG {
					megaFaster++
				} else if bMeanG > aMeanG {
					megaSlower++
				}
			}

			medAGPU := median(aGPU)
			medBGPU := median(bGPU)
			medAWall := median(aWall)
			medBWall := median(bWall)
			medAANoise := median(aaNoiseGPU)
			deltaGPU := medBGPU - medAGPU
			deltaGPUPct := 100.0 * deltaGPU / medAGPU
			deltaWall := medBWall - medAWall
			deltaWallPct := 100.0 * deltaWall / medAWall

			const l4CeilingGBs = 261.6
			h := float64(mCfg.HiddenSize)
			inter := float64(mCfg.IntermediateSize)
			hd := float64(mCfg.HeadDim())
			qDim := float64(mCfg.NumAttentionHeads) * hd
			kvDim := float64(mCfg.NumKeyValueHeads) * hd
			qkvDim := qDim + 2*kvDim
			layers := float64(mCfg.NumHiddenLayers)
			vocab := float64(mCfg.VocabSize)
			stepWeightBytes := layers*(qkvDim*h+h*qDim+2*inter*h+h*inter)*2.0 + vocab*h*2.0
			normalGBs := (stepWeightBytes / 1e9) / (medAGPU / 1e3)
			megaGBs := (stepWeightBytes / 1e9) / (medBGPU / 1e3)

			t.Logf("TPOT_ABBA c=%d pairs=%d steps_per_leg=%d normal_graph_gpu_ms=%.4f (%.2f GB/s, %.1f%% of %.1f) megakernel_gpu_ms=%.4f (%.2f GB/s, %.1f%% of %.1f) delta_gpu_ms=%+.4f (%+.2f%%) normal_graph_wall_ms=%.4f megakernel_wall_ms=%.4f delta_wall_ms=%+.4f (%+.2f%%) mega_faster=%d mega_slower=%d aa_noise_gpu_ms=%+.4f",
				batchM, abbaPairs, stepsPerLeg,
				medAGPU, normalGBs, 100*normalGBs/l4CeilingGBs, l4CeilingGBs,
				medBGPU, megaGBs, 100*megaGBs/l4CeilingGBs, l4CeilingGBs,
				deltaGPU, deltaGPUPct,
				medAWall, medBWall, deltaWall, deltaWallPct,
				megaFaster, megaSlower, medAANoise)
		}
	})
}

// TestServeMegakernelCooperativeNative grows the serve megakernel's grid
// one CTA past what its SMs hold at once. The cooperative launch must be
// refused by the driver, at once, rather than start a grid whose barrier
// waits out its budget for a CTA that is never resident; the next step at
// the real grid must then run. With a plain launch the step instead stops
// after the budget, and the abort record names the missing CTA.
func TestServeMegakernelCooperativeNative(t *testing.T) {
	if os.Getenv("LLAMA_MEGAKERNEL_NATIVE") != "1" {
		t.Skip("native qualification pending: LLAMA_MEGAKERNEL_NATIVE=1 required")
	}
	if _, err := lock.Inherited(os.Getenv); err != nil {
		t.Fatalf("native gate enabled without inherited GPU lock: %v", err)
	}
	dev, tracker, w, cfg, cleanup := loadOrBuildServeTestModel(t)
	defer cleanup()
	t.Setenv("LLAMA_SERVE_MEGAKERNEL", "1")
	megaStep, err := newTestServeStep(t, dev, tracker, w, cfg, 8)
	if err != nil {
		t.Fatalf("newTestServeStep(megakernel): %v", err)
	}
	defer megaStep.close()
	m := megaStep.mega
	if m == nil {
		t.Fatal("megaStep.mega is nil with LLAMA_SERVE_MEGAKERNEL=1")
	}
	t.Logf("SERVE grid %d CTAs of %d threads, %d per SM on %d SMs", m.grid.CTAs, m.grid.ThreadsPerCTA, m.grid.MaxActivePerSM, m.grid.MultiProcessorCount)
	// Room in the abort record for the extra CTA, in case it runs.
	big, err := cuda.AllocMapped[uint32](dev, serveMegaAbortCTA0+int(m.grid.CTAs)+1)
	if err != nil {
		t.Fatal(err)
	}
	old := m.abort
	m.abort = big
	defer func() {
		m.abort = old
		_ = big.Close()
	}()

	ctx := context.Background()
	rows := []serveRow{{token: 3, slot: 0, pos: 0}, {token: 8, slot: 1, pos: 0}}
	outputs := []int{0, 1}
	m.grid.CTAs++
	t0 := time.Now()
	_, err = megaStep.run(ctx, rows, outputs)
	m.grid.CTAs--
	t.Logf("SERVE grid %d: %v after %v", m.grid.CTAs+1, err, time.Since(t0))
	if !errors.Is(err, driver.ErrCooperativeLaunchTooLarge) {
		t.Fatalf("grid one CTA past residency: %v; want driver.ErrCooperativeLaunchTooLarge", err)
	}
	if _, err := megaStep.run(ctx, rows, outputs); err != nil {
		t.Fatalf("step at the real grid after the refusal: %v", err)
	}
}

func TestServeQKNormDecodeParity(t *testing.T) {
	if os.Getenv("LLAMA_MEGAKERNEL_NATIVE") != "1" && os.Getenv("LLAMA_SERVE_IKET_NATIVE") != "1" {
		t.Skip("native qualification pending: LLAMA_MEGAKERNEL_NATIVE=1 required")
	}
	if _, err := lock.Inherited(os.Getenv); err != nil {
		t.Fatalf("native gate enabled without inherited GPU lock: %v", err)
	}

	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatalf("cuda.NewDevice(0): %v", err)
	}
	defer dev.Close()
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatalf("ComputeCapability: %v", err)
	}
	drvVer, _ := driver.DriverGetVersion()
	t.Logf("QKNORM_PROVENANCE sm=%d.%d driver_version=%d", major, minor, drvVer)

	ctx := context.Background()

	t.Run("SyntheticQwen3", func(t *testing.T) {
		f := false
		cfg := ModelConfig{
			ModelType:         "qwen3",
			HiddenSize:        256,
			IntermediateSize:  512,
			NumHiddenLayers:   2,
			NumAttentionHeads: 4,
			NumKeyValueHeads:  2,
			ExplicitHeadDim:   128,
			VocabSize:         64,
			MaxSeqLen:         32,
			RmsNormEps:        1e-6,
			RopeTheta:         1e6,
			TieWordEmbeddings: true,
			AttentionBias:     &f,
			QKNorm:            true,
		}
		hd := cfg.HeadDim()
		hostW := GenerateDeterministicWeights(&cfg)
		for l := range hostW.Layers {
			for i := 0; i < hd; i++ {
				hostW.Layers[l].QNorm[i] = 0.25 + 2.25*float32(math.Abs(math.Sin(float64(i*7+l*3+1))))
				hostW.Layers[l].KNorm[i] = 0.25 + 2.25*float32(math.Abs(math.Cos(float64(i*11+l*5+2))))
			}
			for i := range hostW.Layers[l].WQ {
				hostW.Layers[l].WQ[i] *= 6.0
			}
			for i := range hostW.Layers[l].WK {
				hostW.Layers[l].WK[i] *= 6.0
			}
		}
		roundSlice := func(in []float32) []float32 {
			out := make([]float32, len(in))
			for i, v := range in {
				out[i] = bfloat16ToFloat32(float32ToBfloat16(v))
			}
			return out
		}
		refW := &ModelWeights{
			EmbedTokens: roundSlice(hostW.EmbedTokens),
			Norm:        roundSlice(hostW.Norm),
			Layers:      make([]LayerWeights, cfg.NumHiddenLayers),
		}
		refW.LMHead = refW.EmbedTokens
		for l := range hostW.Layers {
			hw := hostW.Layers[l]
			refW.Layers[l] = LayerWeights{
				InputNorm: roundSlice(hw.InputNorm),
				PostNorm:  roundSlice(hw.PostNorm),
				WQ:        roundSlice(hw.WQ),
				WK:        roundSlice(hw.WK),
				WV:        roundSlice(hw.WV),
				WO:        roundSlice(hw.WO),
				QNorm:     roundSlice(hw.QNorm),
				KNorm:     roundSlice(hw.KNorm),
				WGate:     roundSlice(hw.WGate),
				WUp:       roundSlice(hw.WUp),
				WDown:     roundSlice(hw.WDown),
			}
		}

		tracker := &cuda.Tracker{}
		gpuW, err := UploadModelToGPUAs(dev, tracker, hostW, &cfg, WeightBF16)
		if err != nil {
			t.Fatalf("UploadModelToGPUAs: %v", err)
		}
		defer gpuW.Free()

		t.Setenv("LLAMA_SERVE_MEGAKERNEL", "0")
		baseStep, err := newTestServeStep(t, dev, tracker, gpuW, cfg, serveMegaMaxRows)
		if err != nil {
			t.Fatalf("newTestServeStep(baseline): %v", err)
		}
		defer baseStep.close()
		if err := baseStep.setScaleLogits(true); err != nil {
			t.Fatalf("baseStep.setScaleLogits: %v", err)
		}

		t.Setenv("LLAMA_SERVE_MEGAKERNEL", "1")
		megaStep, err := newTestServeStep(t, dev, tracker, gpuW, cfg, serveMegaMaxRows)
		if err != nil {
			t.Fatalf("newTestServeStep(megakernel): %v", err)
		}
		defer megaStep.close()
		if err := megaStep.setScaleLogits(true); err != nil {
			t.Fatalf("megaStep.setScaleLogits: %v", err)
		}
		if megaStep.mega == nil {
			t.Fatal("megaStep.mega is nil with LLAMA_SERVE_MEGAKERNEL=1")
		}

		cpuKV := NewKVCacheState(cfg.NumHiddenLayers, cfg.MaxSeqLen, cfg.NumKeyValueHeads*hd)
		tok := int32(3)
		for pos := 0; pos < 4; pos++ {
			wantLogits := Forward(refW, &cfg, cpuKV, tok, pos)
			wantTok := sampleArgmax(wantLogits)

			rows := []serveRow{{token: tok, slot: 0, pos: pos}}
			outs := []int{0}
			gotBase, err := baseStep.run(ctx, rows, outs)
			if err != nil {
				t.Fatalf("baseStep.run(pos=%d): %v", pos, err)
			}
			gotMega, err := megaStep.run(ctx, rows, outs)
			if err != nil {
				t.Fatalf("megaStep.run(pos=%d): %v", pos, err)
			}
			if gotBase[0] != wantTok {
				t.Fatalf("pos=%d: serveStep token=%d != CPU reference token=%d", pos, gotBase[0], wantTok)
			}
			if gotMega[0] != wantTok {
				t.Fatalf("pos=%d: megakernel token=%d != CPU reference token=%d", pos, gotMega[0], wantTok)
			}

			baseLogits := make([]float32, cfg.VocabSize)
			megaLogits := make([]float32, cfg.VocabSize)
			if err := dev.WithContext(func() error {
				if err := baseStep.logits.Slice(0, cfg.VocabSize).CopyToHost(baseLogits); err != nil {
					return err
				}
				return megaStep.logits.Slice(0, cfg.VocabSize).CopyToHost(megaLogits)
			}); err != nil {
				t.Fatalf("CopyToHost(logits): %v", err)
			}
			for i, want := range wantLogits {
				if d := math.Abs(float64(baseLogits[i] - want)); d > 5e-2*(1+math.Abs(float64(want))) {
					t.Fatalf("pos=%d logit[%d]: serveStep=%g, CPU=%g (diff=%g)", pos, i, baseLogits[i], want, d)
				}
				if d := math.Abs(float64(megaLogits[i] - want)); d > 5e-2*(1+math.Abs(float64(want))) {
					t.Fatalf("pos=%d logit[%d]: megakernel=%g, CPU=%g (diff=%g)", pos, i, megaLogits[i], want, d)
				}
			}
			tok = wantTok
		}

		// Multi-row decode parity across M=4 and M=16 (serveMegaMaxRows).
		for _, batchM := range []int{4, serveMegaMaxRows} {
			rows := make([]serveRow, batchM)
			outs := make([]int, batchM)
			for r := 0; r < batchM; r++ {
				rows[r] = serveRow{token: int32((r*7 + 5) % cfg.VocabSize), slot: r, pos: 0}
				outs[r] = r
			}
			for step := 0; step < 3; step++ {
				wantOut, err := baseStep.run(ctx, rows, outs)
				if err != nil {
					t.Fatalf("M=%d step=%d baseStep: %v", batchM, step, err)
				}
				gotOut, err := megaStep.run(ctx, rows, outs)
				if err != nil {
					t.Fatalf("M=%d step=%d megaStep: %v", batchM, step, err)
				}
				if !slices.Equal(gotOut, wantOut) {
					t.Fatalf("M=%d step=%d tokens: mega=%v want=%v", batchM, step, gotOut, wantOut)
				}
				for r := 0; r < batchM; r++ {
					rows[r].token = wantOut[r]
					rows[r].pos++
				}
			}
		}
	})

	if qwenPath := os.Getenv("LLAMA_QWEN3_MODEL_PATH"); qwenPath != "" {
		t.Run("RealQwen3Checkpoint", func(t *testing.T) {
			retained, mCfg, err := LoadRetainedModel(qwenPath)
			if err != nil {
				t.Fatalf("LoadRetainedModel(%q): %v", qwenPath, err)
			}
			if !mCfg.QKNorm {
				t.Fatalf("%s: expected QKNorm=true, got false", qwenPath)
			}
			if mCfg.MaxSeqLen > 512 {
				mCfg.MaxSeqLen = 512
			}
			tok, err := LoadHFTokenizer(filepath.Join(qwenPath, "tokenizer.json"))
			if err != nil {
				t.Fatalf("LoadHFTokenizer(%q): %v", qwenPath, err)
			}
			tracker := &cuda.Tracker{}
			gpuW, err := UploadRetainedModelToGPUAs(dev, tracker, retained, mCfg, WeightBF16)
			if err != nil {
				t.Fatalf("UploadRetainedModelToGPUAs(%q): %v", qwenPath, err)
			}
			defer gpuW.Free()

			t.Setenv("LLAMA_SERVE_MEGAKERNEL", "0")
			baseStep, err := newTestServeStep(t, dev, tracker, gpuW, *mCfg, 4)
			if err != nil {
				t.Fatalf("newTestServeStep(baseline): %v", err)
			}
			defer baseStep.close()
			if err := baseStep.setScaleLogits(true); err != nil {
				t.Fatalf("baseStep.setScaleLogits: %v", err)
			}

			t.Setenv("LLAMA_SERVE_MEGAKERNEL", "1")
			megaStep, err := newTestServeStep(t, dev, tracker, gpuW, *mCfg, 4)
			if err != nil {
				t.Fatalf("newTestServeStep(megakernel): %v", err)
			}
			defer megaStep.close()
			if err := megaStep.setScaleLogits(true); err != nil {
				t.Fatalf("megaStep.setScaleLogits: %v", err)
			}
			if megaStep.mega == nil {
				t.Fatal("megaStep.mega is nil with LLAMA_SERVE_MEGAKERNEL=1")
			}

			prompt := "The first eight prime numbers in ascending order are 2, 3, 5,"
			promptIDs, err := tok.Encode(prompt)
			if err != nil {
				t.Fatalf("Encode(%q): %v", prompt, err)
			}
			if len(promptIDs) < 4 {
				t.Fatalf("encoded prompt too short: %v", promptIDs)
			}

			prefill := func(s *serveStep, slot int) (int32, int) {
				rows := make([]serveRow, len(promptIDs))
				for i, id := range promptIDs {
					rows[i] = serveRow{token: id, slot: slot, pos: i}
				}
				out, err := s.run(ctx, rows, []int{len(promptIDs) - 1})
				if err != nil {
					t.Fatalf("prefill: %v", err)
				}
				return out[0], len(promptIDs)
			}
			readLogits := func(s *serveStep) []float32 {
				host := make([]float32, mCfg.VocabSize)
				if err := dev.WithContext(func() error {
					return s.logits.Slice(0, mCfg.VocabSize).CopyToHost(host)
				}); err != nil {
					t.Fatalf("CopyToHost(logits): %v", err)
				}
				return host
			}
			top2Margin := func(logits []float32) float32 {
				best1, best2 := float32(math.Inf(-1)), float32(math.Inf(-1))
				for _, v := range logits {
					if v > best1 {
						best2 = best1
						best1 = v
					} else if v > best2 {
						best2 = v
					}
				}
				return best1 - best2
			}

			baseFirst, basePos := prefill(baseStep, 0)
			megaFirst, _ := prefill(megaStep, 0)
			if baseFirst != megaFirst {
				t.Fatalf("prefill token mismatch: serveStep=%d megakernel=%d", baseFirst, megaFirst)
			}

			const decodeSteps = 24
			tfMatches := 0
			var maxLogitDiff, maxFlipMargin float32
			curTok, curPos := baseFirst, basePos
			for step := 0; step < decodeSteps; step++ {
				row := []serveRow{{token: curTok, slot: 0, pos: curPos}}
				wantOut, err := baseStep.run(ctx, row, []int{0})
				if err != nil {
					t.Fatalf("baseStep decode %d: %v", step, err)
				}
				gotOut, err := megaStep.run(ctx, row, []int{0})
				if err != nil {
					t.Fatalf("megaStep decode %d: %v", step, err)
				}
				bLogits := readLogits(baseStep)
				mLogits := readLogits(megaStep)
				for i := range bLogits {
					if d := float32(math.Abs(float64(bLogits[i] - mLogits[i]))); d > maxLogitDiff {
						maxLogitDiff = d
					}
				}
				margin := top2Margin(bLogits)
				if wantOut[0] == gotOut[0] {
					tfMatches++
				} else {
					if margin > maxFlipMargin {
						maxFlipMargin = margin
					}
					if margin > 0.25 {
						t.Fatalf("step %d: non-near-tie token mismatch serveStep=%d megakernel=%d top2_margin=%.6f",
							step, wantOut[0], gotOut[0], margin)
					}
				}
				curTok = wantOut[0]
				curPos++
			}

			// Autoregressive rollout on slot 1.
			arBaseTok, arBasePos := prefill(baseStep, 1)
			arMegaTok, arMegaPos := prefill(megaStep, 1)
			arBaseSeq := make([]int32, 0, decodeSteps+1)
			arMegaSeq := make([]int32, 0, decodeSteps+1)
			arBaseSeq = append(arBaseSeq, arBaseTok)
			arMegaSeq = append(arMegaSeq, arMegaTok)
			arMatches := 0
			for step := 0; step < decodeSteps; step++ {
				bOut, err := baseStep.run(ctx, []serveRow{{token: arBaseTok, slot: 1, pos: arBasePos}}, []int{0})
				if err != nil {
					t.Fatalf("AR baseStep %d: %v", step, err)
				}
				mOut, err := megaStep.run(ctx, []serveRow{{token: arMegaTok, slot: 1, pos: arMegaPos}}, []int{0})
				if err != nil {
					t.Fatalf("AR megaStep %d: %v", step, err)
				}
				if bOut[0] == mOut[0] {
					arMatches++
				}
				arBaseTok = bOut[0]
				arBasePos++
				arMegaTok = mOut[0]
				arMegaPos++
				arBaseSeq = append(arBaseSeq, arBaseTok)
				arMegaSeq = append(arMegaSeq, arMegaTok)
			}
			baseText, _ := tok.Decode(arBaseSeq)
			megaText, _ := tok.Decode(arMegaSeq)
			t.Logf("QWEN3_REAL_PARITY model=%s layers=%d head_dim=%d steps=%d teacher_forced=%d/%d max_logit_diff=%.6f max_flip_margin=%.6f autoregressive=%d/%d base_text=%q mega_text=%q",
				filepath.Base(qwenPath), mCfg.NumHiddenLayers, mCfg.HeadDim(), decodeSteps,
				tfMatches, decodeSteps, maxLogitDiff, maxFlipMargin,
				arMatches, decodeSteps, baseText, megaText)

			// Positive control: zeroing q_norm/k_norm pointers in megakernel layer descriptors
			// (eager mode on slot 2) must move logits and diverge from serveStep.
			ctrlBaseTok, ctrlBasePos := prefill(baseStep, 2)
			ctrlMegaTok, ctrlMegaPos := prefill(megaStep, 2)
			wantCtrl, err := baseStep.run(ctx, []serveRow{{token: ctrlBaseTok, slot: 2, pos: ctrlBasePos}}, []int{0})
			if err != nil {
				t.Fatalf("control baseStep: %v", err)
			}
			cleanLogits := readLogits(baseStep)

			const descWords = 8
			savedDescs := make([]uint64, mCfg.NumHiddenLayers*descWords)
			mutDescs := make([]uint64, mCfg.NumHiddenLayers*descWords)
			if err := dev.WithContext(func() error {
				if err := megaStep.mega.layerDescs.CopyToHost(savedDescs); err != nil {
					return err
				}
				copy(mutDescs, savedDescs)
				for i := 0; i < mCfg.NumHiddenLayers; i++ {
					mutDescs[i*descWords+2] = 0
					mutDescs[i*descWords+3] = 0
				}
				return megaStep.mega.layerDescs.CopyFromHost(mutDescs)
			}); err != nil {
				t.Fatalf("mutate layerDescs: %v", err)
			}
			megaStep.eager = true
			gotMut, runErr := megaStep.run(ctx, []serveRow{{token: ctrlMegaTok, slot: 2, pos: ctrlMegaPos}}, []int{0})
			megaStep.eager = false
			if rerr := dev.WithContext(func() error {
				return megaStep.mega.layerDescs.CopyFromHost(savedDescs)
			}); rerr != nil {
				t.Fatalf("restore layerDescs: %v", rerr)
			}
			if runErr != nil {
				t.Fatalf("control megaStep: %v", runErr)
			}
			mutLogits := readLogits(megaStep)
			var mutMaxDiff float32
			for i := range cleanLogits {
				if d := float32(math.Abs(float64(cleanLogits[i] - mutLogits[i]))); d > mutMaxDiff {
					mutMaxDiff = d
				}
			}
			t.Logf("QWEN3_QKNORM_POSITIVE_CONTROL clean_tok=%d no_qknorm_tok=%d max_logit_diff=%.6f", wantCtrl[0], gotMut[0], mutMaxDiff)
			if mutMaxDiff < 1.0 || gotMut[0] == wantCtrl[0] {
				t.Fatalf("omitting q_norm/k_norm on real Qwen3 checkpoint did not fire control: clean=%d mut=%d maxDiff=%.6f",
					wantCtrl[0], gotMut[0], mutMaxDiff)
			}
		})
	}
}
