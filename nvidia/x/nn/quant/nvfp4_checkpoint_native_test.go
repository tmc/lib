// SPDX-License-Identifier: Apache-2.0

package quant

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
)

// checkpointTensor is one ModelOpt NVFP4 linear copied out of a safetensors
// shard: weight (U8, [rows, cols/2], two E2M1 codes per byte), weight_scale
// (F8_E4M3, [rows, cols/16]) and weight_scale_2 (F32 scalar), plus
// ModelOpt's own float32 dequantization of them.
type checkpointTensor struct {
	name       string
	w          *NVFP4Weight
	modelopt   []float32 // [rows, cols], from NVFP4QTensor.dequantize
	inputScale float32
}

// loadCheckpointTensor reads the directory written by the extract and
// dequant scripts (see TestNVFP4GEMVNativeCheckpoint) and checks each file
// against the sha256 recorded when it was copied out of the shard.
func loadCheckpointTensor(t *testing.T, dir string) *checkpointTensor {
	t.Helper()
	var meta struct {
		Prefix  string `json:"prefix"`
		Tensors map[string]struct {
			Name   string `json:"name"`
			DType  string `json:"dtype"`
			Shape  []int  `json:"shape"`
			SHA256 string `json:"sha256"`
		} `json:"tensors"`
	}
	data, err := os.ReadFile(filepath.Join(dir, "meta.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(data, &meta); err != nil {
		t.Fatalf("meta.json: %v", err)
	}
	read := func(suffix, dtype string, shape ...int) []byte {
		m, ok := meta.Tensors[suffix]
		if !ok {
			t.Fatalf("meta.json has no %s", suffix)
		}
		if m.DType != dtype || fmt.Sprint(m.Shape) != fmt.Sprint(shape) {
			t.Fatalf("%s: dtype %s shape %v, want %s %v", m.Name, m.DType, m.Shape, dtype, shape)
		}
		b, err := os.ReadFile(filepath.Join(dir, suffix+".bin"))
		if err != nil {
			t.Fatal(err)
		}
		if sum := sha256.Sum256(b); hex.EncodeToString(sum[:]) != m.SHA256 {
			t.Fatalf("%s.bin: sha256 %x, want %s", suffix, sum, m.SHA256)
		}
		return b
	}
	shape := meta.Tensors["weight"].Shape
	if len(shape) != 2 {
		t.Fatalf("weight shape %v is not 2-D", shape)
	}
	rows, cols := shape[0], 2*shape[1]
	f32 := func(b []byte) float32 { return math.Float32frombits(binary.LittleEndian.Uint32(b)) }
	ct := &checkpointTensor{
		name: meta.Prefix,
		w: &NVFP4Weight{
			Rows:        rows,
			Cols:        cols,
			Packed:      read("weight", "U8", rows, cols/2),
			Scales:      read("weight_scale", "F8_E4M3", rows, cols/NVFP4BlockElements),
			TensorScale: f32(read("weight_scale_2", "F32")),
		},
		inputScale: f32(read("input_scale", "F32")),
	}
	deq, err := os.ReadFile(filepath.Join(dir, "dequant.f32"))
	if err != nil {
		t.Fatal(err)
	}
	if len(deq) != 4*rows*cols {
		t.Fatalf("dequant.f32 has %d bytes, want %d", len(deq), 4*rows*cols)
	}
	ct.modelopt = make([]float32, rows*cols)
	for i := range ct.modelopt {
		ct.modelopt[i] = f32(deq[4*i:])
	}
	return ct
}

// swapNibbles returns packed with the two E2M1 codes of every byte exchanged:
// the high-nibble-first reading of a low-nibble-first tensor.
func swapNibbles(packed []byte) []byte {
	out := make([]byte, len(packed))
	for i, b := range packed {
		out[i] = b<<4 | b>>4
	}
	return out
}

// TestNVFP4GEMVNativeCheckpoint runs EmitNVFP4GEMV's kernel on an sm_120-family
// GPU over a real ModelOpt NVFP4 weight and compares y with an FP64 GEMV of
// ModelOpt's own dequantization of that weight. Set MXFP4_NVFP4_TENSOR to a
// directory holding one linear's weight.bin, weight_scale.bin,
// weight_scale_2.bin, input_scale.bin and meta.json, as copied out of the
// shard by their safetensors header offsets, and dequant.f32 from ModelOpt's
// NVFP4QTensor.dequantize. If MXFP4_NVFP4_EVIDENCE is set, the kernel source
// and CUBIN are written there.
//
// ModelOpt packs element 2i in the low nibble and 2i+1 in the high nibble
// (modelopt/torch/quantization/qtensor/nvfp4_tensor.py, NVFP4QTensor.quantize:
// packed_weight = (q_weight[..., 1::2] << 4) | q_weight[..., 0::2]). The host
// check below holds NVFP4Weight.Dequantize to that reading, and requires the
// other one to disagree with ModelOpt.
//
// The activations are NVFP4 with no tensor scale, so alpha is
// weight_scale_2. Three mutants must each fail the comparison: the packed
// weight with its nibbles swapped, alpha without weight_scale_2, and weight
// scales regrouped to one per 32 elements (the grouping of scale_vec::2X).
// The scale_vec::2X instruction itself must not compile with .ue4m3.
func TestNVFP4GEMVNativeCheckpoint(t *testing.T) {
	dir := os.Getenv("MXFP4_NVFP4_TENSOR")
	if dir == "" {
		t.Skip("SKIPPED, NOT VERIFIED: MXFP4_NVFP4_TENSOR is not set")
	}
	ct := loadCheckpointTensor(t, dir)
	n, k := ct.w.Rows, ct.w.Cols
	t.Logf("%s: [%d, %d], weight_scale_2 %g, input_scale %g", ct.name, n, k, ct.w.TensorScale, ct.inputScale)

	// Host: the Go dequantization against ModelOpt's, then the swapped
	// nibble order against ModelOpt's.
	ours, err := ct.w.Dequantize()
	if err != nil {
		t.Fatal(err)
	}
	var nonzero, ulpDiff int
	var worstDeq float64
	for i, want := range ct.modelopt {
		if want != 0 {
			nonzero++
		}
		if ours[i] != want {
			ulpDiff++
			worstDeq = max(worstDeq, math.Abs(float64(ours[i]-want))/math.Abs(float64(want)))
		}
	}
	if nonzero < len(ct.modelopt)/4 {
		t.Fatalf("ModelOpt dequantization has %d nonzero of %d elements", nonzero, len(ct.modelopt))
	}
	// Go rounds once in (code*scale)*weight_scale_2; ModelOpt rounds
	// scale*weight_scale_2 and then the product, so they may differ by an ulp.
	if worstDeq > 0x1p-23 {
		t.Fatalf("NVFP4Weight.Dequantize differs from ModelOpt by %.3g relative (%d elements differ)", worstDeq, ulpDiff)
	}
	t.Logf("Dequantize vs ModelOpt: %d of %d elements differ, worst %.3g relative", ulpDiff, len(ours), worstDeq)
	swapped := &NVFP4Weight{Rows: n, Cols: k, Packed: swapNibbles(ct.w.Packed), Scales: ct.w.Scales, TensorScale: ct.w.TensorScale}
	high, err := swapped.Dequantize()
	if err != nil {
		t.Fatal(err)
	}
	var mismatched int
	for i, want := range ct.modelopt {
		if high[i] != want {
			mismatched++
		}
	}
	if mismatched < len(ct.modelopt)/4 {
		t.Fatalf("high-nibble-first dequantization differs from ModelOpt in only %d of %d elements; the check cannot see the nibble order", mismatched, len(ct.modelopt))
	}
	t.Logf("high-nibble-first vs ModelOpt: %d of %d elements differ", mismatched, len(high))

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()
	dev, owner := cudatest.RequireOwned(ctx, t, cudatest.MinCompute(12, 0))
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatal(err)
	}
	if major != 12 {
		t.Skipf("SKIPPED, NOT VERIFIED: sm_%d%d is not in the sm_120 family", major, minor)
	}
	arch := fmt.Sprintf("sm_%d%da", major, minor)
	src, err := EmitNVFP4GEMV("nvfp4_gemv", NVFP4GEMVConfig{N: n, K: k, TargetArch: arch})
	if err != nil {
		t.Fatal(err)
	}
	opts := []nvrtc.Option{nvrtc.WithName("nvfp4_gemv.cu"), nvrtc.WithPhysicalArchTarget(arch), nvrtc.WithNoCache()}
	compiled, err := nvrtc.Compile(src, opts...)
	if err != nil {
		t.Fatalf("compile for %s: %v", arch, err)
	}
	if ev := os.Getenv("MXFP4_NVFP4_EVIDENCE"); ev != "" {
		base := filepath.Join(ev, fmt.Sprintf("nvfp4_gemv_%dx%d_%s", n, k, arch))
		if err := os.WriteFile(base+".cu", []byte(src), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(base+".cubin", compiled.CUBIN(), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	mutant2X := strings.Replace(src, "scale_vec::4X", "scale_vec::2X", 1)
	if mutant2X == src {
		t.Fatal("source has no scale_vec::4X to mutate")
	}
	if _, err := nvrtc.Compile(mutant2X, opts...); err == nil {
		t.Fatal("scale_vec::2X with .ue4m3 compiled; the 2X mutant must be rejected")
	} else {
		t.Logf("scale_vec::2X mutant rejected: %.200s", err)
	}
	module, _, err := compiled.LoadOwnedOutput(dev, nvrtc.OutputCUBIN)
	if module != nil {
		owner.Defer(module.Close)
	}
	if err != nil {
		t.Fatalf("load module: %v", err)
	}
	kernel, err := module.Function("nvfp4_gemv")
	if err != nil {
		t.Fatal(err)
	}

	// group32 keeps the first scale of each pair of 16-element blocks: the
	// weight as a scale_vec::2X (one scale per 32 elements) reading sees it.
	group32 := bytes.Clone(ct.w.Scales)
	for i := 1; i < len(group32); i += 2 {
		group32[i] = group32[i-1]
	}

	// The fp32 accumulation over K terms can be off by K*2^-24 of the sum
	// of |w*x|; the comparison is relative to that sum.
	tol := float64(k) * 0x1p-24
	for _, batch := range []int{1, 8} {
		rng := rand.New(rand.NewPCG(5, uint64(batch)))
		xPacked, xScales := make([]byte, batch*k/2), make([]byte, batch*k/16)
		ref, absSum := make([]float64, batch*n), make([]float64, batch*n)
		for b := range batch {
			x := make([]float32, k)
			for i := range x {
				x[i] = float32(rng.NormFloat64())
			}
			p, s, err := PackE2M1WithE4M3Scale(x)
			if err != nil {
				t.Fatal(err)
			}
			copy(xPacked[b*k/2:], p)
			copy(xScales[b*k/16:], s)
			xd, err := UnpackE2M1WithE4M3Scale(p, s, k)
			if err != nil {
				t.Fatal(err)
			}
			for r := range n {
				var acc, abs float64
				for c, w := range ct.modelopt[r*k : (r+1)*k] {
					acc += float64(w) * float64(xd[c])
					abs += math.Abs(float64(w) * float64(xd[c]))
				}
				ref[b*n+r], absSum[b*n+r] = acc, abs
			}
		}
		// worst returns the largest |y-ref|/sum|w*x| and |y-ref|.
		worst := func(y []float32) (rel, abs float64, at int) {
			for i, want := range ref {
				d := math.Abs(float64(y[i]) - want)
				if math.IsNaN(d) {
					return math.Inf(1), math.Inf(1), i
				}
				if absSum[i] > 0 && d/absSum[i] > rel {
					rel, at = d/absSum[i], i
				}
				abs = max(abs, d)
			}
			return rel, abs, at
		}

		y := runNVFP4GEMVNative(t, dev, owner, kernel, ct.w.Packed, ct.w.Scales, xPacked, xScales, ct.w.TensorScale, n, batch)
		rel, abs, at := worst(y)
		if rel > tol {
			t.Fatalf("batch %d: y[%d, %d] = %v, FP64 oracle %v: error %.3g of sum|w*x|, tolerance %.3g", batch, at/n, at%n, y[at], ref[at], rel, tol)
		}
		t.Logf("batch %d: PASS, max error %.3g of sum|w*x| (tolerance %.3g), max abs error %.3g, y[%d] = %v oracle %v",
			batch, rel, tol, abs, at, y[at], ref[at])

		for _, m := range []struct {
			name           string
			packed, scales []byte
			alpha          float32
		}{
			{"swapped nibble order", swapNibbles(ct.w.Packed), ct.w.Scales, ct.w.TensorScale},
			{"dropped weight_scale_2", ct.w.Packed, ct.w.Scales, 1},
			{"scales grouped by 32", ct.w.Packed, group32, ct.w.TensorScale},
		} {
			y := runNVFP4GEMVNative(t, dev, owner, kernel, m.packed, m.scales, xPacked, xScales, m.alpha, n, batch)
			rel, _, at := worst(y)
			if rel <= tol {
				t.Fatalf("batch %d: mutant %q is within %.3g of the oracle (y[%d] = %v, oracle %v); the comparison cannot see it", batch, m.name, rel, at, y[at], ref[at])
			}
			t.Logf("batch %d: mutant %q fails the oracle: error %.3g of sum|w*x|", batch, m.name, rel)
		}
	}
}
