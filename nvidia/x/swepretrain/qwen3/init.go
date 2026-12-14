package qwen3

import (
	"math"
	"math/rand/v2"
)

// InitWeights creates deterministically initialized Qwen3 weights matching
// baselines/qwen3_130m/model.py:init_weights:
//   - truncated normal (-3, 3) scaled by 1/sqrt(fan_in) for all 2D block weights
//   - shared truncated normal draw z: embed = z / D, lm_head = z / sqrt(D)
//   - all 1D RMSNorm weights = 1.0
func InitWeights(cfg Config, seed uint64) (*Weights, error) {
	w, err := NewWeights(cfg)
	if err != nil {
		return nil, err
	}
	rng := rand.New(rand.NewPCG(seed+1, seed*0x9e3779b97f4a7c15+0xda3e39cb94b95bdb))
	truncNorm := func() float64 {
		for {
			x := rng.NormFloat64()
			if x >= -3.0 && x <= 3.0 {
				return x
			}
		}
	}

	d := float64(cfg.Hidden)
	invD := 1.0 / d
	invSqrtD := 1.0 / math.Sqrt(d)
	for i := range w.Embed {
		z := truncNorm()
		w.Embed[i] = float32(z * invD)
		w.LMHead[i] = float32(z * invSqrtD)
	}

	fillLinear := func(dst []float32, fanIn int) {
		scale := 1.0 / math.Sqrt(float64(fanIn))
		for i := range dst {
			dst[i] = float32(truncNorm() * scale)
		}
	}
	qDim := cfg.Heads * cfg.HeadDim
	for l := range w.Layers {
		lw := &w.Layers[l]
		fillLinear(lw.QProj, cfg.Hidden)
		fillLinear(lw.KProj, cfg.Hidden)
		fillLinear(lw.VProj, cfg.Hidden)
		fillLinear(lw.OProj, qDim)
		fillLinear(lw.GateProj, cfg.Hidden)
		fillLinear(lw.UpProj, cfg.Hidden)
		fillLinear(lw.DownProj, cfg.Inter)
	}
	return w, nil
}
