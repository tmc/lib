//go:build !tpu

package main

import (
	"errors"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudalock"
)

// tpFloat32ToBF16 converts a float32 to round-to-nearest-even bfloat16.
func tpFloat32ToBF16(f float32) uint16 {
	u := math.Float32bits(f)
	if (u & 0x7f800000) == 0x7f800000 {
		if (u & 0xffff) != 0 {
			return uint16((u >> 16) | 0x0040)
		}
		return uint16(u >> 16)
	}
	u += 0x7fff + ((u >> 16) & 1)
	return uint16(u >> 16)
}

// tpBF16ToFloat32 converts a bfloat16 bit pattern to float32.
func tpBF16ToFloat32(b uint16) float32 {
	return math.Float32frombits(uint32(b) << 16)
}

// tpRefLayerWeightsBF16 holds one transformer layer's BF16 weights for CPU
// reference testing of Megatron-style TP=1 vs TP=2 execution.
type tpRefLayerWeightsBF16 struct {
	InputNorm []uint16 // [HiddenSize]
	WQ        []uint16 // [NumAttentionHeads*HeadDim, HiddenSize]
	WK        []uint16 // [NumKeyValueHeads*HeadDim, HiddenSize]
	WV        []uint16 // [NumKeyValueHeads*HeadDim, HiddenSize]
	WO        []uint16 // [HiddenSize, NumAttentionHeads*HeadDim]
	PostNorm  []uint16 // [HiddenSize]
	WGate     []uint16 // [IntermediateSize, HiddenSize]
	WUp       []uint16 // [IntermediateSize, HiddenSize]
	WDown     []uint16 // [HiddenSize, IntermediateSize]
}

func tpRefRMSNormBF16(x []float32, w []uint16, eps float32) []uint16 {
	h := len(x)
	var ss float32
	for _, v := range x {
		ss += v * v
	}
	scale := float32(1.0 / math.Sqrt(float64(ss/float32(h)+eps)))
	out := make([]uint16, h)
	for i, v := range x {
		out[i] = tpFloat32ToBF16(v * scale * tpBF16ToFloat32(w[i]))
	}
	return out
}

func tpRefMatVecBF16(w []uint16, x []uint16, outDim, inDim int) []float32 {
	out := make([]float32, outDim)
	for r := range outDim {
		row := w[r*inDim : (r+1)*inDim]
		var sum float32
		for c := range inDim {
			sum += tpBF16ToFloat32(row[c]) * tpBF16ToFloat32(x[c])
		}
		out[r] = sum
	}
	return out
}

// tpRefRotateHalfRoPE rotates vec in-place using the half-split RoPE
// convention of ServeRoPEStore at sequence position pos.
func tpRefRotateHalfRoPE(vec []float32, heads, headDim, pos int, invFreq []float32) {
	half := headDim / 2
	for h := range heads {
		base := h * headDim
		for i := range half {
			angle := float64(pos) * float64(invFreq[i])
			s := float32(math.Sin(angle))
			c := float32(math.Cos(angle))
			a := vec[base+i]
			b := vec[base+i+half]
			vec[base+i] = a*c - b*s
			vec[base+i+half] = b*c + a*s
		}
	}
}

// tpRefCausalGQASequence computes multi-position causal GQA scaled dot-product
// attention with half-split RoPE and BF16 KV cache rounding across a sequence
// of seqLen positions.
func tpRefCausalGQASequence(qSeq, kSeq, vSeq [][]float32, qHeads, kvHeads, headDim int, invFreq []float32) [][]uint16 {
	seqLen := len(qSeq)
	group := qHeads / kvHeads
	scale := float32(1.0 / math.Sqrt(float64(headDim)))
	kCache := make([][]uint16, seqLen)
	vCache := make([][]uint16, seqLen)
	qRot := make([][]float32, seqLen)
	for p := range seqLen {
		qCopy := append([]float32(nil), qSeq[p]...)
		kCopy := append([]float32(nil), kSeq[p]...)
		tpRefRotateHalfRoPE(qCopy, qHeads, headDim, p, invFreq)
		tpRefRotateHalfRoPE(kCopy, kvHeads, headDim, p, invFreq)
		qRot[p] = qCopy
		kCache[p] = make([]uint16, kvHeads*headDim)
		vCache[p] = make([]uint16, kvHeads*headDim)
		for i := range kvHeads * headDim {
			kCache[p][i] = tpFloat32ToBF16(kCopy[i])
			vCache[p][i] = tpFloat32ToBF16(vSeq[p][i])
		}
	}
	out := make([][]uint16, seqLen)
	for p := range seqLen {
		out[p] = make([]uint16, qHeads*headDim)
		for qh := range qHeads {
			kh := qh / group
			qVec := qRot[p][qh*headDim : (qh+1)*headDim]
			scores := make([]float32, p+1)
			maxScore := float32(-math.MaxFloat32)
			for t := 0; t <= p; t++ {
				kVec := kCache[t][kh*headDim : (kh+1)*headDim]
				var dot float32
				for d := range headDim {
					dot += qVec[d] * scale * tpBF16ToFloat32(kVec[d])
				}
				scores[t] = dot
				if dot > maxScore {
					maxScore = dot
				}
			}
			var sumExp float32
			for t := 0; t <= p; t++ {
				scores[t] = float32(math.Exp(float64(scores[t] - maxScore)))
				sumExp += scores[t]
			}
			for d := range headDim {
				var acc float32
				for t := 0; t <= p; t++ {
					vVal := tpBF16ToFloat32(vCache[t][kh*headDim+d])
					acc += (scores[t] / sumExp) * vVal
				}
				out[p][qh*headDim+d] = tpFloat32ToBF16(acc)
			}
		}
	}
	return out
}

func tpRefSwiGLUBF16(gate, up []float32) []uint16 {
	out := make([]uint16, len(gate))
	for i := range gate {
		g := gate[i]
		silu := g / (1.0 + float32(math.Exp(float64(-g))))
		out[i] = tpFloat32ToBF16(silu * up[i])
	}
	return out
}

// tpRefLayerForward runs one transformer layer across a sequence of seqLen = len(x)/cfg.HiddenSize
// positions in TP=1 or TP=2 mode on the CPU.
func tpRefLayerForward(cfg ModelConfig, w tpRefLayerWeightsBF16, x []float32, tp int, doubleResidualMutant bool) ([]float32, error) {
	mutant := ""
	if doubleResidualMutant {
		mutant = "double-residual"
	}
	return tpRefLayerForwardMutant(cfg, w, x, tp, mutant)
}

func tpRefLayerForwardMutant(cfg ModelConfig, w tpRefLayerWeightsBF16, x []float32, tp int, mutant string) ([]float32, error) {
	shardedCfg, err := tpShardModelConfig(cfg, tp)
	if err != nil {
		return nil, err
	}
	h := cfg.HiddenSize
	if h <= 0 || len(x) == 0 || len(x)%h != 0 {
		return nil, fmt.Errorf("tpRefLayerForward: len(x)=%d must be a positive multiple of HiddenSize=%d", len(x), h)
	}
	seqLen := len(x) / h
	headDim := cfg.HeadDim()
	qDim := cfg.NumAttentionHeads * headDim
	kvDim := cfg.NumKeyValueHeads * headDim
	inter := cfg.IntermediateSize
	invFreq, err := cfg.RopeInvFreq()
	if err != nil {
		return nil, err
	}

	cur := make([]float32, len(x))
	copy(cur, x)

	rankFor := func(r int, target string) int {
		if tp == 2 && mutant == target {
			return 1 - r
		}
		return r
	}

	// 1. Attention block across tp ranks.
	attnPartials := make([][]float32, tp)
	for r := range tp {
		wqR, err := tpShardRowsBF16(w.WQ, qDim, h, rankFor(r, "swap-wq-only"), tp)
		if err != nil {
			return nil, err
		}
		wkR, err := tpShardRowsBF16(w.WK, kvDim, h, rankFor(r, "swap-wk-only"), tp)
		if err != nil {
			return nil, err
		}
		wvR, err := tpShardRowsBF16(w.WV, kvDim, h, rankFor(r, "swap-wv-only"), tp)
		if err != nil {
			return nil, err
		}
		woR, err := tpShardColsBF16(w.WO, h, qDim, rankFor(r, "swap-wo-only"), tp)
		if err != nil {
			return nil, err
		}
		qSeq := make([][]float32, seqLen)
		kSeq := make([][]float32, seqLen)
		vSeq := make([][]float32, seqLen)
		for p := range seqLen {
			normX := tpRefRMSNormBF16(cur[p*h:(p+1)*h], w.InputNorm, cfg.RmsNormEps)
			qSeq[p] = tpRefMatVecBF16(wqR, normX, shardedCfg.NumAttentionHeads*headDim, h)
			kSeq[p] = tpRefMatVecBF16(wkR, normX, shardedCfg.NumKeyValueHeads*headDim, h)
			vSeq[p] = tpRefMatVecBF16(wvR, normX, shardedCfg.NumKeyValueHeads*headDim, h)
		}
		attnSeq := tpRefCausalGQASequence(qSeq, kSeq, vSeq, shardedCfg.NumAttentionHeads, shardedCfg.NumKeyValueHeads, headDim, invFreq)
		partial := make([]float32, seqLen*h)
		for p := range seqLen {
			rowOut := tpRefMatVecBF16(woR, attnSeq[p], h, shardedCfg.NumAttentionHeads*headDim)
			copy(partial[p*h:(p+1)*h], rowOut)
		}
		if mutant == "double-residual" {
			for i := range partial {
				partial[i] += cur[i]
			}
		}
		attnPartials[r] = partial
	}

	// All-reduce attention partials and add residual once.
	for i := range cur {
		var sum float32
		if mutant == "drop-allreduce" {
			sum = attnPartials[0][i]
		} else {
			for r := range tp {
				sum += attnPartials[r][i]
			}
		}
		if mutant == "double-residual" || mutant == "drop-attn-residual" {
			cur[i] = sum
		} else {
			cur[i] += sum
		}
	}

	// 2. MLP block across tp ranks.
	mlpPartials := make([][]float32, tp)
	for r := range tp {
		wGateR, err := tpShardRowsBF16(w.WGate, inter, h, rankFor(r, "swap-wgate-only"), tp)
		if err != nil {
			return nil, err
		}
		wUpR, err := tpShardRowsBF16(w.WUp, inter, h, r, tp)
		if err != nil {
			return nil, err
		}
		wDownR, err := tpShardColsBF16(w.WDown, h, inter, r, tp)
		if err != nil {
			return nil, err
		}
		partial := make([]float32, seqLen*h)
		for p := range seqLen {
			normX := tpRefRMSNormBF16(cur[p*h:(p+1)*h], w.PostNorm, cfg.RmsNormEps)
			gate := tpRefMatVecBF16(wGateR, normX, shardedCfg.IntermediateSize, h)
			up := tpRefMatVecBF16(wUpR, normX, shardedCfg.IntermediateSize, h)
			act := tpRefSwiGLUBF16(gate, up)
			rowOut := tpRefMatVecBF16(wDownR, act, h, shardedCfg.IntermediateSize)
			copy(partial[p*h:(p+1)*h], rowOut)
		}
		if mutant == "double-residual" {
			for i := range partial {
				partial[i] += cur[i]
			}
		}
		mlpPartials[r] = partial
	}

	for i := range cur {
		var sum float32
		if mutant == "drop-allreduce" {
			sum = mlpPartials[0][i]
		} else {
			for r := range tp {
				sum += mlpPartials[r][i]
			}
		}
		if mutant == "double-residual" {
			cur[i] = sum
		} else {
			cur[i] += sum
		}
	}
	return cur, nil
}

// resolveDualGPULockDirs resolves the outer default lock directory and the
// inner secondary lock directory (from GPU_LOCKDIR) required for 2-GPU TP=2
// test execution.
func resolveDualGPULockDirs(getenv func(string) string) (outerDir, innerDir string, err error) {
	if getenv == nil {
		getenv = os.Getenv
	}
	outerDir = strings.TrimSpace(getenv("GPU_LOCKDIR"))
	if outerDir == "" {
		outerDir = strings.TrimSpace(cudalock.DefaultDir())
	}
	innerDir = strings.TrimSpace(getenv("GPU_LOCKDIR"))
	if home := strings.TrimSpace(getenv("HOME")); home != "" {
		defaultOuter := filepath.Join(home, "ml-explore", ".gpu-lock", "lock")
		if innerDir != "" && filepath.Clean(outerDir) == filepath.Clean(innerDir) {
			outerDir = defaultOuter
		}
		if innerDir == "" {
			innerDir = filepath.Join(home, "ml-explore", ".gpu-lock-gpu0", "lock")
		}
	}
	if outerDir == "" || innerDir == "" {
		return "", "", errors.New("multi-GPU TP=2 test requires outer default lockdir and inner GPU_LOCKDIR")
	}
	if filepath.Clean(outerDir) == filepath.Clean(innerDir) {
		return "", "", fmt.Errorf("multi-GPU TP=2 test requires two distinct GPU lock directories, got %q for both", outerDir)
	}
	return outerDir, innerDir, nil
}

// verifyDualGPULockOwners reads <dir>/owner in both outerDir and innerDir,
// parses each record with cudalock.ParseOwner, and checks that each owner PID
// satisfies isAncestor.
func verifyDualGPULockOwners(outerDir, innerDir string, isAncestor func(int) bool) error {
	for _, dir := range []string{outerDir, innerDir} {
		ownerPath := filepath.Join(dir, "owner")
		data, err := os.ReadFile(ownerPath)
		if err != nil {
			return fmt.Errorf("multi-GPU TP=2 test requires both GPU locks held; missing %s: %w", ownerPath, err)
		}
		owner, err := cudalock.ParseOwner(data)
		if err != nil {
			return fmt.Errorf("invalid owner in %s (%q): %w", ownerPath, strings.TrimSpace(string(data)), err)
		}
		if !isAncestor(owner.PID) {
			return fmt.Errorf("GPU lock %s is held by PID %d, which is not an ancestor of test PID %d", dir, owner.PID, os.Getpid())
		}
	}
	return nil
}

func TestTPShardModelConfig(t *testing.T) {
	llama32_1B := ModelConfig{
		HiddenSize:        2048,
		IntermediateSize:  8192,
		NumHiddenLayers:   16,
		NumAttentionHeads: 32,
		NumKeyValueHeads:  8,
		VocabSize:         128256,
		RmsNormEps:        1e-5,
		RopeTheta:         500000,
	}
	llama31_8B := ModelConfig{
		HiddenSize:        4096,
		IntermediateSize:  14336,
		NumHiddenLayers:   32,
		NumAttentionHeads: 32,
		NumKeyValueHeads:  8,
		VocabSize:         128256,
		RmsNormEps:        1e-5,
		RopeTheta:         500000,
	}
	tests := []struct {
		name      string
		cfg       ModelConfig
		tp        int
		wantHeads int
		wantKV    int
		wantInter int
		wantDim   int
		wantErr   bool
	}{
		{
			name:      "llama3.2-1b-tp1",
			cfg:       llama32_1B,
			tp:        1,
			wantHeads: 32,
			wantKV:    8,
			wantInter: 8192,
			wantDim:   64,
		},
		{
			name:      "llama3.2-1b-tp2",
			cfg:       llama32_1B,
			tp:        2,
			wantHeads: 16,
			wantKV:    4,
			wantInter: 4096,
			wantDim:   64,
		},
		{
			name:      "llama3.1-8b-tp2",
			cfg:       llama31_8B,
			tp:        2,
			wantHeads: 16,
			wantKV:    4,
			wantInter: 7168,
			wantDim:   128,
		},
		{
			name:    "invalid-tp-0",
			cfg:     llama32_1B,
			tp:      0,
			wantErr: true,
		},
		{
			name:    "invalid-tp-3",
			cfg:     llama32_1B,
			tp:      3,
			wantErr: true,
		},
		{
			name: "odd-attention-heads",
			cfg: ModelConfig{
				HiddenSize:        192,
				IntermediateSize:  512,
				NumAttentionHeads: 3,
				NumKeyValueHeads:  2,
			},
			tp:      2,
			wantErr: true,
		},
		{
			name: "odd-kv-heads",
			cfg: ModelConfig{
				HiddenSize:        256,
				IntermediateSize:  512,
				NumAttentionHeads: 4,
				NumKeyValueHeads:  1,
			},
			tp:      2,
			wantErr: true,
		},
		{
			name: "odd-intermediate-size",
			cfg: ModelConfig{
				HiddenSize:        256,
				IntermediateSize:  513,
				NumAttentionHeads: 4,
				NumKeyValueHeads:  2,
			},
			tp:      2,
			wantErr: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := tpShardModelConfig(tt.cfg, tt.tp)
			if (err != nil) != tt.wantErr {
				t.Fatalf("tpShardModelConfig(tp=%d) err = %v, wantErr %v", tt.tp, err, tt.wantErr)
			}
			if tt.wantErr {
				return
			}
			if got.NumAttentionHeads != tt.wantHeads {
				t.Errorf("NumAttentionHeads = %d, want %d", got.NumAttentionHeads, tt.wantHeads)
			}
			if got.NumKeyValueHeads != tt.wantKV {
				t.Errorf("NumKeyValueHeads = %d, want %d", got.NumKeyValueHeads, tt.wantKV)
			}
			if got.IntermediateSize != tt.wantInter {
				t.Errorf("IntermediateSize = %d, want %d", got.IntermediateSize, tt.wantInter)
			}
			if got.HeadDim() != tt.wantDim {
				t.Errorf("HeadDim() = %d, want %d", got.HeadDim(), tt.wantDim)
			}
		})
	}
}

func TestTPShardRowsAndColsBF16Validation(t *testing.T) {
	mat := make([]uint16, 4*6)
	for i := range mat {
		mat[i] = uint16(i + 1)
	}
	r0, err := tpShardRowsBF16(mat, 4, 6, 0, 2)
	if err != nil {
		t.Fatal(err)
	}
	r1, err := tpShardRowsBF16(mat, 4, 6, 1, 2)
	if err != nil {
		t.Fatal(err)
	}
	if len(r0) != 12 || len(r1) != 12 || r0[0] != 1 || r1[0] != 13 {
		t.Fatalf("unexpected row shards: r0[0]=%d r1[0]=%d", r0[0], r1[0])
	}

	c0, err := tpShardColsBF16(mat, 4, 6, 0, 2)
	if err != nil {
		t.Fatal(err)
	}
	c1, err := tpShardColsBF16(mat, 4, 6, 1, 2)
	if err != nil {
		t.Fatal(err)
	}
	if len(c0) != 12 || len(c1) != 12 || c0[0] != 1 || c0[3] != 7 || c1[0] != 4 || c1[3] != 10 {
		t.Fatalf("unexpected col shards: c0=%v c1=%v", c0, c1)
	}

	if _, err := tpShardRowsBF16(mat, 4, 6, 2, 2); err == nil {
		t.Error("tpShardRowsBF16 with out-of-range rank succeeded")
	}
	if _, err := tpShardColsBF16(mat, 4, 6, -1, 2); err == nil {
		t.Error("tpShardColsBF16 with negative rank succeeded")
	}
	if _, err := tpShardRowsBF16(mat[:5], 4, 6, 0, 2); err == nil {
		t.Error("tpShardRowsBF16 with wrong slice length succeeded")
	}
	if _, err := tpShardColsBF16(mat[:5], 4, 6, 0, 2); err == nil {
		t.Error("tpShardColsBF16 with wrong slice length succeeded")
	}
}

// singleGPURefLayerForward is an independent single-GPU reference for one
// transformer layer across seqLen = len(x)/cfg.HiddenSize positions. It does
// not call tpShardModelConfig, tpShardRowsBF16, or tpShardColsBF16.
func singleGPURefLayerForward(cfg ModelConfig, w tpRefLayerWeightsBF16, x []float32) ([]float32, error) {
	h := cfg.HiddenSize
	seqLen := len(x) / h
	headDim := cfg.HeadDim()
	qHeads := cfg.NumAttentionHeads
	kvHeads := cfg.NumKeyValueHeads
	qDim := qHeads * headDim
	kvDim := kvHeads * headDim
	inter := cfg.IntermediateSize
	invFreq, err := cfg.RopeInvFreq()
	if err != nil {
		return nil, err
	}

	cur := append([]float32(nil), x...)

	qSeq := make([][]float32, seqLen)
	kSeq := make([][]float32, seqLen)
	vSeq := make([][]float32, seqLen)
	for p := range seqLen {
		normX := tpRefRMSNormBF16(cur[p*h:(p+1)*h], w.InputNorm, cfg.RmsNormEps)
		qSeq[p] = tpRefMatVecBF16(w.WQ, normX, qDim, h)
		kSeq[p] = tpRefMatVecBF16(w.WK, normX, kvDim, h)
		vSeq[p] = tpRefMatVecBF16(w.WV, normX, kvDim, h)
	}
	attnSeq := tpRefCausalGQASequence(qSeq, kSeq, vSeq, qHeads, kvHeads, headDim, invFreq)
	for p := range seqLen {
		attnOut := tpRefMatVecBF16(w.WO, attnSeq[p], h, qDim)
		for i := range h {
			cur[p*h+i] += attnOut[i]
		}
	}

	for p := range seqLen {
		normX := tpRefRMSNormBF16(cur[p*h:(p+1)*h], w.PostNorm, cfg.RmsNormEps)
		gate := tpRefMatVecBF16(w.WGate, normX, inter, h)
		up := tpRefMatVecBF16(w.WUp, normX, inter, h)
		act := tpRefSwiGLUBF16(gate, up)
		mlpOut := tpRefMatVecBF16(w.WDown, act, h, inter)
		for i := range h {
			cur[p*h+i] += mlpOut[i]
		}
	}
	return cur, nil
}

func TestTPRefLayerParityAndResidualMutant(t *testing.T) {
	cfg := ModelConfig{
		HiddenSize:        32,
		IntermediateSize:  64,
		NumHiddenLayers:   1,
		NumAttentionHeads: 4,
		NumKeyValueHeads:  2,
		RmsNormEps:        1e-5,
		RopeTheta:         10000,
	}
	h := cfg.HiddenSize
	headDim := cfg.HeadDim()
	qDim := cfg.NumAttentionHeads * headDim
	kvDim := cfg.NumKeyValueHeads * headDim
	inter := cfg.IntermediateSize

	fillBF16 := func(n int, seed int, scale float32) []uint16 {
		out := make([]uint16, n)
		for i := range out {
			v := float32(((i*31+seed*17+(i/7)*13)%29)-14) * scale
			out[i] = tpFloat32ToBF16(v)
		}
		return out
	}

	w := tpRefLayerWeightsBF16{
		InputNorm: fillBF16(h, 1, 0.15),
		WQ:        fillBF16(qDim*h, 2, 0.08),
		WK:        fillBF16(kvDim*h, 3, 0.08),
		WV:        fillBF16(kvDim*h, 4, 0.08),
		WO:        fillBF16(h*qDim, 5, 0.08),
		PostNorm:  fillBF16(h, 6, 0.15),
		WGate:     fillBF16(inter*h, 7, 0.08),
		WUp:       fillBF16(inter*h, 8, 0.08),
		WDown:     fillBF16(h*inter, 9, 0.08),
	}

	const seqLen = 4
	x := make([]float32, seqLen*h)
	for i := range x {
		x[i] = float32(((i*19+7)%23)-11) * 0.25
	}

	wantSingle, err := singleGPURefLayerForward(cfg, w, x)
	if err != nil {
		t.Fatalf("singleGPURefLayerForward: %v", err)
	}
	gotTP2, err := tpRefLayerForward(cfg, w, x, 2, false)
	if err != nil {
		t.Fatalf("tp=2 forward: %v", err)
	}

	var maxDiff float64
	for i := range wantSingle {
		d := math.Abs(float64(wantSingle[i] - gotTP2[i]))
		if d > maxDiff {
			maxDiff = d
		}
	}
	if maxDiff > 1e-2 {
		t.Fatalf("TP=2 vs independent single-GPU maxDiff = %g, want <= 1e-2", maxDiff)
	}

	mutants := []string{
		"double-residual",
		"drop-attn-residual",
		"swap-wq-only",
		"swap-wk-only",
		"swap-wv-only",
		"swap-wo-only",
		"swap-wgate-only",
		"drop-allreduce",
	}
	for _, mutant := range mutants {
		t.Run("mutant-"+mutant, func(t *testing.T) {
			mutantOut, err := tpRefLayerForwardMutant(cfg, w, x, 2, mutant)
			if err != nil {
				t.Fatalf("mutant %s forward: %v", mutant, err)
			}
			var mDiff float64
			for i := range wantSingle {
				d := math.Abs(float64(wantSingle[i] - mutantOut[i]))
				if d > mDiff {
					mDiff = d
				}
			}
			if mDiff <= 1e-2 {
				t.Fatalf("mutant %s unexpectedly matched single-GPU reference: maxDiff=%g", mutant, mDiff)
			}
		})
	}
}

func TestValidateServeTPFlag(t *testing.T) {
	fs := flag.NewFlagSet("test", flag.ContinueOnError)
	registerServingSettingsFlags(fs)
	if err := fs.Set("serve-tp", "2"); err != nil {
		t.Fatalf("set -serve-tp=2: %v", err)
	}
	if err := validateServeTPFlag(fs, false, ""); err == nil {
		t.Fatal("validateServeTPFlag(-serve-tp=2 without -serve) succeeded, want error")
	}
	if err := validateServeTPFlag(fs, true, ""); err != nil {
		t.Fatalf("validateServeTPFlag(-serve-tp=2 with -serve): %v", err)
	}
}

func TestValidateTPSettings(t *testing.T) {
	if err := validateTPSettings(nil); err != nil {
		t.Fatalf("validateTPSettings(nil): %v", err)
	}
	base := *defaultServeSettingsSnapshot()
	if err := validateTPSettings(&base); err != nil {
		t.Fatalf("validateTPSettings(default): %v", err)
	}
	badIKET := base
	badIKET.Tracing.IKETEnabled = true
	badIKET.Tracing.IKETOTLPOut = "trace.jsonl"
	if err := validateTPSettings(&badIKET); err == nil {
		t.Fatal("validateTPSettings accepted IKETEnabled=true")
	}
	badReqTrace := base
	badReqTrace.Tracing.RequestsEnabled = true
	if err := validateTPSettings(&badReqTrace); err == nil {
		t.Fatal("validateTPSettings accepted RequestsEnabled=true")
	}
	badDesc := base
	badDesc.Server.ServeDescriptors = true
	if err := validateTPSettings(&badDesc); err == nil {
		t.Fatal("validateTPSettings accepted ServeDescriptors=true")
	}
	badPaged := base
	badPaged.Model.PagedKV = true
	if err := validateTPSettings(&badPaged); err == nil {
		t.Fatal("validateTPSettings accepted PagedKV=true")
	}
	badPrefix := base
	badPrefix.Model.PagedPrefix = true
	if err := validateTPSettings(&badPrefix); err == nil {
		t.Fatal("validateTPSettings accepted PagedPrefix=true")
	}
	badServePrefixCache := base
	badServePrefixCache.Prefill.PrefixCache = true
	if err := validateTPSettings(&badServePrefixCache); err == nil {
		t.Fatal("validateTPSettings accepted Prefill.PrefixCache=true")
	}
}

func TestVerifyDualGPULockOwners(t *testing.T) {
	tmp := t.TempDir()
	outerDir := filepath.Join(tmp, "ml-explore", ".gpu-lock", "lock")
	innerDir := filepath.Join(tmp, "ml-explore", ".gpu-lock-gpu0", "lock")
	if err := os.MkdirAll(outerDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(innerDir, 0o755); err != nil {
		t.Fatal(err)
	}

	t.Setenv("HOME", tmp)
	t.Setenv("GPU_LOCKDIR", innerDir)
	gotOuter, gotInner, err := resolveDualGPULockDirs(os.Getenv)
	if err != nil {
		t.Fatalf("resolveDualGPULockDirs: %v", err)
	}
	if gotOuter != outerDir || gotInner != innerDir {
		t.Fatalf("resolveDualGPULockDirs = (%q, %q), want (%q, %q)", gotOuter, gotInner, outerDir, innerDir)
	}

	// Missing owner file must fail closed.
	if err := verifyDualGPULockOwners(outerDir, innerDir, func(int) bool { return true }); err == nil {
		t.Fatal("verifyDualGPULockOwners succeeded with missing owner files")
	}

	outerLine := fmt.Sprintf("pid=%d host=test-host label=lane14-test-gpu1 token=test-token-1 epoch=1 at=2026-11-09T00:00:00Z lane=short\n", os.Getpid())
	innerLine := fmt.Sprintf("pid=%d host=test-host label=lane14-test-gpu0 token=test-token-0 epoch=1 at=2026-11-09T00:00:00Z lane=gpu0\n", 202)
	if err := os.WriteFile(filepath.Join(outerDir, "owner"), []byte(outerLine), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(innerDir, "owner"), []byte(innerLine), 0o644); err != nil {
		t.Fatal(err)
	}

	// Both PIDs are ancestors -> pass.
	if err := verifyDualGPULockOwners(outerDir, innerDir, func(pid int) bool {
		return pid == os.Getpid() || pid == 202
	}); err != nil {
		t.Fatalf("verifyDualGPULockOwners with valid ancestor owners failed: %v", err)
	}

	// Inner lock held by a non-ancestor PID -> fail closed.
	if err := verifyDualGPULockOwners(outerDir, innerDir, func(pid int) bool {
		return pid == os.Getpid()
	}); err == nil {
		t.Fatal("verifyDualGPULockOwners succeeded when inner lock PID is not an ancestor")
	}
}
