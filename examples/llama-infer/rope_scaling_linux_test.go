//go:build linux && !tpu

package main

import (
	"math"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	cudaattn "github.com/tmc/lib/nvidia/x/nn/attn"
	cudakv "github.com/tmc/lib/nvidia/x/nn/kv"
	cudasample "github.com/tmc/lib/nvidia/x/nn/sample"
)

// llama3InvFreq64 is the llama3 rotary inverse frequency of pair i in
// float64, from transformers' _compute_llama3_parameters.
func llama3InvFreq64(i, headDim int, theta float64, rs RopeScaling) float64 {
	f := math.Pow(theta, -float64(2*i)/float64(headDim))
	old := float64(rs.OriginalMaxPositionEmbeddings)
	wavelen := 2 * math.Pi / f
	switch {
	case wavelen < old/rs.HighFreqFactor:
		return f
	case wavelen > old/rs.LowFreqFactor:
		return f / rs.Factor
	}
	smooth := (old/wavelen - rs.LowFreqFactor) / (rs.HighFreqFactor - rs.LowFreqFactor)
	return (1-smooth)*f/rs.Factor + smooth*f
}

// TestDecodeRoPEAppliesLlama3Scaling decodes one token at positions where
// llama3 rope scaling moves the angles, eagerly and through the decode graph,
// and compares the rotated key each step stores against a float64 reference
// that applies the scaling. The rotary parameters are Llama-3.2-1B's, whose
// 32 frequency pairs fall in all three llama3 bands.
func TestDecodeRoPEAppliesLlama3Scaling(t *testing.T) {
	dev := requireCUDAHardware(t)
	rs := RopeScaling{RopeType: "llama3", Factor: 32, LowFreqFactor: 1, HighFreqFactor: 4, OriginalMaxPositionEmbeddings: 8192}
	cfg := ModelConfig{
		HiddenSize:        128,
		IntermediateSize:  128,
		NumHiddenLayers:   1,
		NumAttentionHeads: 2,
		NumKeyValueHeads:  1,
		ExplicitHeadDim:   64,
		VocabSize:         16,
		MaxSeqLen:         8192,
		RmsNormEps:        1e-5,
		RopeTheta:         500000,
		RopeScaling:       &rs,
	}
	hd := cfg.HeadDim()
	half := hd / 2
	kvDim := cfg.NumKeyValueHeads * hd
	theta := float64(cfg.RopeTheta)

	// The reference must exercise every band and differ from unscaled RoPE.
	freq := make([]float64, half)
	var bands [3]int
	for i := range freq {
		freq[i] = llama3InvFreq64(i, hd, theta, rs)
		f := math.Pow(theta, -float64(2*i)/float64(hd))
		switch {
		case freq[i] == f:
			bands[0]++
		case freq[i] == f/rs.Factor:
			bands[2]++
		default:
			bands[1]++
		}
	}
	if bands[0] == 0 || bands[1] == 0 || bands[2] == 0 {
		t.Fatalf("pairs per band (high, smoothed, low) = %v; the config does not exercise all three", bands)
	}

	gen := func(n int, scale float64, seed int) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = float32(math.Sin(float64(i*7+seed)) * scale)
		}
		return out
	}
	ones := make([]float32, cfg.HiddenSize)
	for i := range ones {
		ones[i] = 1
	}
	qDim := cfg.NumAttentionHeads * hd
	hostW := &ModelWeights{
		EmbedTokens: gen(cfg.VocabSize*cfg.HiddenSize, 0.5, 1),
		Norm:        ones,
		LMHead:      gen(cfg.VocabSize*cfg.HiddenSize, 0.05, 3),
		Layers: []LayerWeights{{
			InputNorm: ones,
			PostNorm:  ones,
			WQ:        gen(qDim*cfg.HiddenSize, 0.1, 12),
			WK:        gen(kvDim*cfg.HiddenSize, 0.1, 13),
			WV:        gen(kvDim*cfg.HiddenSize, 0.1, 14),
			WO:        gen(cfg.HiddenSize*qDim, 0.05, 15),
			WGate:     gen(cfg.IntermediateSize*cfg.HiddenSize, 0.05, 16),
			WUp:       gen(cfg.IntermediateSize*cfg.HiddenSize, 0.05, 17),
			WDown:     gen(cfg.HiddenSize*cfg.IntermediateSize, 0.05, 18),
		}},
	}

	// wantK is the stored key for token tok at pos: RMSNorm, the K
	// projection and the rotation, in float64. With scaled false it rotates
	// by the unscaled frequencies.
	wantK := func(tok int32, pos int, scaled bool) []float64 {
		x := hostW.EmbedTokens[int(tok)*cfg.HiddenSize : int(tok+1)*cfg.HiddenSize]
		var ss float64
		for _, v := range x {
			ss += float64(v) * float64(v)
		}
		inv := 1 / math.Sqrt(ss/float64(len(x))+float64(cfg.RmsNormEps))
		k := make([]float64, kvDim)
		for o := range k {
			for i, v := range x {
				k[o] += float64(hostW.Layers[0].WK[o*cfg.HiddenSize+i]) * float64(v) * inv
			}
		}
		for h := 0; h < cfg.NumKeyValueHeads; h++ {
			head := k[h*hd : (h+1)*hd]
			for i := range half {
				f := freq[i]
				if !scaled {
					f = math.Pow(theta, -float64(2*i)/float64(hd))
				}
				s, c := math.Sincos(float64(pos) * f)
				a, b := head[i], head[i+half]
				head[i], head[i+half] = a*c-b*s, a*s+b*c
			}
		}
		return k
	}

	gpuW, err := UploadModelToGPU(dev, &cuda.Tracker{}, hostW, &cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer gpuW.Free()
	gm, err := CompileGPUModules(dev)
	if err != nil {
		t.Fatal(err)
	}
	defer gm.Close()
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatal(err)
	}
	attnCompiled, err := cudaattn.Compile(major, minor)
	if err != nil {
		t.Fatal(err)
	}
	attnMod, err := loadCUDAProgram(dev, attnCompiled)
	if err != nil {
		t.Fatal(err)
	}
	defer attnMod.Close()
	rawAttn, err := attnMod.Function("CausalFlashAttentionDecode")
	if err != nil {
		t.Fatal(err)
	}
	attnFn, err := newBoundedKernel(dev, rawAttn)
	if err != nil {
		t.Fatal(err)
	}
	sampleCompiled, err := cudasample.Compile(major, minor)
	if err != nil {
		t.Fatal(err)
	}
	sampleMod, err := loadCUDAProgram(dev, sampleCompiled)
	if err != nil {
		t.Fatal(err)
	}
	defer sampleMod.Close()
	sampleFn, err := sampleMod.Function("ArgmaxLogits")
	if err != nil {
		t.Fatal(err)
	}
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Close()

	type path struct {
		name string
		kv   *cudakv.Cache
		sp   *GPUScratchpad
	}
	var paths []path
	for _, name := range []string{"eager", "graph"} {
		kv, err := cudakv.NewTracked(dev, &cuda.Tracker{}, cfg.NumHiddenLayers, cfg.NumKeyValueHeads, hd, cfg.MaxSeqLen)
		if err != nil {
			t.Fatal(err)
		}
		defer kv.Close()
		sp, err := NewGPUScratchpad(dev, &cuda.Tracker{}, &cfg)
		if err != nil {
			t.Fatal(err)
		}
		defer sp.Free()
		sp.graph = nil
		if name == "graph" {
			sp.graph = &decodeGraph{}
		}
		paths = append(paths, path{name, kv, sp})
	}

	const tok = int32(5)
	got := make([]float32, kvDim)
	for _, pos := range []int{0, 1000, 4000, 8000} {
		want := wantK(tok, pos, true)
		if pos >= 1000 {
			// The positions are chosen where scaling moves the key by far
			// more than the tolerance.
			var sep float64
			for i, u := range wantK(tok, pos, false) {
				sep = math.Max(sep, math.Abs(u-want[i]))
			}
			if sep < 0.1 {
				t.Fatalf("pos=%d: scaled and unscaled references differ by only %g", pos, sep)
			}
		}
		for _, p := range paths {
			var err error
			if p.sp.graph != nil {
				_, err = p.sp.graph.step(gpuW, &cfg, p.kv, p.sp, gm, attnFn, sampleFn, tok, pos, stream, nil)
			} else {
				_, err = GPUForwardPassStep(gpuW, &cfg, p.kv, p.sp, gm, attnFn, sampleFn, tok, pos, stream, true)
			}
			if err != nil {
				t.Fatalf("%s pos=%d: %v", p.name, pos, err)
			}
			layer, err := p.kv.Layer(0)
			if err != nil {
				t.Fatal(err)
			}
			if err := dev.WithContext(func() error {
				return layer.K.Slice(pos*kvDim, (pos+1)*kvDim).CopyToHost(got)
			}); err != nil {
				t.Fatalf("%s pos=%d: read key: %v", p.name, pos, err)
			}
			// The device rounds each frequency to float32 (a few ulps
			// through the llama3 smoothing), which moves the angle by
			// up to pos*f*2^-21, and computes sin and cos within 2^-20.
			var worst float64
			for h := 0; h < cfg.NumKeyValueHeads; h++ {
				for i := range half {
					a, b := h*hd+i, h*hd+i+half
					mag := math.Hypot(want[a], want[b])
					tol := 1e-5 + mag*(float64(pos)*freq[i]*0x1p-21+0x1p-19)
					d := math.Max(math.Abs(float64(got[a])-want[a]), math.Abs(float64(got[b])-want[b]))
					worst = math.Max(worst, d)
					if d > tol {
						t.Errorf("%s pos=%d pair %d (inv freq %.3g): key differs from the llama3 reference by %.3g, tolerance %.3g",
							p.name, pos, i, freq[i], d, tol)
					}
				}
			}
			t.Logf("%s pos=%d max |key - llama3 reference| = %.3g", p.name, pos, worst)
		}
	}
}
