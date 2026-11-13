package main

import (
	"fmt"
	"math"
	"os"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudagradcheck"
	"github.com/tmc/lib/nvidia/x/cudalock"
	"github.com/tmc/lib/nvidia/x/cudaoptim"
)

// Token 1 repeats, so the embedding backward must accumulate, and one
// target is masked.
var (
	cudaTrainTokens  = []int{3, 1, 4, 1, 5, 9, 2, 6}
	cudaTrainTargets = []int{1, 4, -1, 5, 9, 2, 6, 5}
)

func newTrainNativeDevice(t *testing.T) *cuda.Device {
	t.Helper()
	if os.Getenv("LLAMA_TRAIN_NATIVE_TEST") != "1" {
		t.Skip("LLAMA_TRAIN_NATIVE_TEST is not 1: device training not executed")
	}
	if _, err := cudalock.Inherited(os.Getenv); err != nil {
		t.Fatalf("LLAMA_TRAIN_NATIVE_TEST=1 needs an inherited gpu-lock: %v", err)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := dev.Close(); err != nil {
			t.Error(err)
		}
	})
	return dev
}

func newCUDATrainServe(t *testing.T, dev *cuda.Device, i int, src string) (*trainServe, *cudaTrainer) {
	t.Helper()
	tt := llamaF64Cases[i]
	cfg, w := randomLlama(tt.cfg, tt.bias, tt.tied, 2)
	s, err := newTrainServe(cfg, w, trainServeOpt)
	if err != nil {
		t.Fatal(err)
	}
	if src == "" {
		if src, err = cudaTrainerSource(cfg); err != nil {
			t.Fatal(err)
		}
	}
	c, err := newCUDATrainerFromSource(dev, s, src)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := c.Close(); err != nil {
			t.Error(err)
		}
	})
	return s, c
}

// cudaGradTol is the tolerance of the float32 device gradient against the
// float64 one: the statistical float32 bound of [cudagradcheck.Accumulated]
// for sums of k terms, k the largest inner dimension of any GEMM in the
// step (the vocabulary, the hidden or intermediate size, or the sequence),
// widened 16x for the chain of reductions the backward composes, scaled
// by the largest gradient element. On the GB10 the worst element of the
// four llamaF64Cases used 0.065 of it; the mutants exceed it 7000x or
// more.
func cudaGradTol(cfg *ModelConfig, n int, want []float64) cudagradcheck.Tolerance {
	k := max(cfg.VocabSize, cfg.HiddenSize, cfg.IntermediateSize, cfg.NumAttentionHeads*cfg.HeadDim(), n)
	var scale float64
	for _, w := range want {
		scale = max(scale, math.Abs(w))
	}
	t := cudagradcheck.Accumulated(cudagradcheck.Float32Roundoff, k, scale)
	t.Atol *= 16
	t.Rtol *= 16
	return t
}

// checkCUDAGrad compares the device loss and gradient for the fixed tokens
// with llamaF64's at the same weights.
func checkCUDAGrad(t *testing.T, s *trainServe, c *cudaTrainer) (cudagradcheck.Report, error) {
	t.Helper()
	loss, got, err := c.grad(cudaTrainTokens, cudaTrainTargets)
	if err != nil {
		t.Fatal(err)
	}
	p := make([]float64, len(s.master))
	for i, x := range s.master {
		p[i] = float64(x)
	}
	wantLoss, want, err := s.model.lossAndGrad(p, cudaTrainTokens, cudaTrainTargets)
	if err != nil {
		t.Fatal(err)
	}
	var maxAbs, maxG float64
	for i, w := range want {
		maxAbs = max(maxAbs, math.Abs(float64(got[i])-w))
		maxG = max(maxG, math.Abs(w))
	}
	tol := cudaGradTol(s.cfg, len(cudaTrainTokens), want)
	t.Logf("%d parameters: loss %.9g want %.9g (diff %.3g); grad max|err| %.3g, max|g| %.3g, tol %+v",
		len(want), loss, wantLoss, loss-wantLoss, maxAbs, maxG, tol)
	if d := math.Abs(loss - wantLoss); d > 1e-5*math.Abs(wantLoss) {
		return cudagradcheck.Report{}, fmt.Errorf("loss %.9g, want %.9g", loss, wantLoss)
	}
	return cudagradcheck.Compare(got, want, tol)
}

// TestCUDATrainerGradNative checks every element of the device gradient
// against llamaF64.lossAndGrad on each model of llamaF64Cases.
func TestCUDATrainerGradNative(t *testing.T) {
	dev := newTrainNativeDevice(t)
	for i, tt := range llamaF64Cases {
		t.Run(tt.name, func(t *testing.T) {
			s, c := newCUDATrainServe(t, dev, i, "")
			r, err := checkCUDAGrad(t, s, c)
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("worst %v", r)
		})
	}
}

// cudaTrainMutants each change one behaviour of the training kernels. The
// gqa model has two query heads per KV head, so each is observable there.
var cudaTrainMutants = []struct {
	name, from, to string
	count          int // occurrences of from in the translation unit; all are replaced
}{
	{"gqa_head_map", "const int kh = h / GROUP;", "const int kh = h % KVH;", 2},
	{"attention_not_causal", "for (int u = 0; u <= i; ++u) acc += s[u]", "for (int u = 0; u < rows; ++u) acc += s[u]", 1},
	{"dq_no_softmax_term", "ds[u] = p * (dp - di) * SCALE;", "ds[u] = p * dp * SCALE;", 1},
	{"dkv_no_softmax_term", "dss[idx] = p * (dp - di) * SCALE;", "dss[idx] = p * dp * SCALE;", 1},
	{"rope_sign", "sn *= sign;", "sn *= -sign;", 2},
	{"embedding_bwd_overwrites", "atomicAdd(&dt_row[i], dy_row[i]);", "dt_row[i] = dy_row[i];", 1},
}

// TestCUDATrainerMutantsNative shows that the gradient check fails for
// each mutant.
func TestCUDATrainerMutantsNative(t *testing.T) {
	dev := newTrainNativeDevice(t)
	for _, m := range cudaTrainMutants {
		t.Run(m.name, func(t *testing.T) {
			cfg, _ := randomLlama(llamaF64Cases[0].cfg, false, false, 2)
			src, err := cudaTrainerSource(cfg)
			if err != nil {
				t.Fatal(err)
			}
			if n := strings.Count(src, m.from); n != m.count {
				t.Fatalf("%q occurs %d times, want %d", m.from, n, m.count)
			}
			s, c := newCUDATrainServe(t, dev, 0, strings.ReplaceAll(src, m.from, m.to))
			r, err := checkCUDAGrad(t, s, c)
			if err == nil {
				t.Fatalf("mutant passed: worst %v", r)
			}
			t.Logf("mutant rejected: %v", err)
		})
	}
}

// TestCUDATrainerAdamWNative checks the device optimizer, fed the device
// gradient, against the host one, and then device training steps against
// trainServe.trainStep's host steps.
func TestCUDATrainerAdamWNative(t *testing.T) {
	dev := newTrainNativeDevice(t)
	for _, i := range []int{0, 2} {
		t.Run(llamaF64Cases[i].name, func(t *testing.T) {
			s, c := newCUDATrainServe(t, dev, i, "")

			// The optimizer alone: one device step and one host step from
			// the same gradient.
			_, g, err := c.grad(cudaTrainTokens, cudaTrainTargets)
			if err != nil {
				t.Fatal(err)
			}
			want, m, v := clone32(s.master), clone32(s.m), clone32(s.v)
			if err := cudaoptim.StepAdamWMasterToBF16(want, g, m, v, make([]uint16, len(want)), 1, s.opt); err != nil {
				t.Fatal(err)
			}
			if err := c.opt.Step(c.stream); err != nil {
				t.Fatal(err)
			}
			got := make([]float32, len(want))
			if err := c.params.CopyToHost(got); err != nil {
				t.Fatal(err)
			}
			if r, err := cudagradcheck.Compare(got, f64s32(want), cudagradcheck.Tolerance{Atol: 1e-7, Rtol: 1e-6}); err != nil {
				t.Fatalf("device AdamW against host AdamW on one gradient: %v", err)
			} else {
				t.Logf("one optimizer step from one gradient: worst %v", r)
			}

			// Training steps: the device's float32 gradients against the
			// host's float64 ones, through AdamW.
			host, _ := newCUDATrainServe(t, dev, i, "")
			s, c = newCUDATrainServe(t, dev, i, "")
			for step := range cudaTrainSteps {
				he, hl, err := host.trainStep(cudaTrainTokens, cudaTrainTargets)
				if err != nil {
					t.Fatal(err)
				}
				de, dl, err := c.step(cudaTrainTokens, cudaTrainTargets)
				if err != nil {
					t.Fatal(err)
				}
				if he != de {
					t.Fatalf("step %d: device epoch %d, host %d", step, de, he)
				}
				var maxAbs float64
				for j, x := range s.master {
					maxAbs = max(maxAbs, math.Abs(float64(x)-float64(host.master[j])))
				}
				r, err := cudagradcheck.Compare(s.master, f64s32(host.master), cudaStepTol(step))
				t.Logf("step %d: epoch %d loss device %.9g host %.9g; weights max|diff| %.3g, worst %v",
					step, de, dl, hl, maxAbs, r)
				if err != nil {
					t.Fatalf("step %d: weights: %v", step, err)
				}
				if d := math.Abs(dl - hl); d > 1e-5*math.Abs(hl) {
					t.Fatalf("step %d: loss %.9g, host %.9g", step, dl, hl)
				}
			}
			_, _, snap := s.ring.AcquireSnapshot()
			for j := range snap {
				if snap[j] != s.master[j] {
					t.Fatalf("published epoch differs from the master weights at %d", j)
				}
			}
		})
	}
}

const cudaTrainSteps = 5

// cudaStepTol bounds how far the device weights may drift from the host's
// after step+1 steps. The optimizers agree bit for bit on one gradient, so
// the drift comes from the float32 gradient: AdamW normalizes it, and an
// element whose gradient is small next to its float32 error moves by a
// fraction of the learning rate. The bound allows 1e-3 of LR per step; on
// the GB10 the models used 0.3 of it at most, while a wrong step count or
// learning rate moves weights by about LR.
func cudaStepTol(step int) cudagradcheck.Tolerance {
	return cudagradcheck.Tolerance{Atol: float64(step+1) * 1e-3 * float64(trainServeOpt.LR)}
}

func f64s32(v []float32) []float64 {
	out := make([]float64, len(v))
	for i, x := range v {
		out[i] = float64(x)
	}
	return out
}
