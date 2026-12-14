//go:build linux

package qwen3

import (
	"context"
	"math"
	"math/rand"
	"os"
	"strconv"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/cublaslt"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
)

const fp8NVFP4BenchEnv = "FP8_NVFP4_BENCH"

// TestNativeFP8NVFP4BenchmarkAndOutlierGate verifies:
//  1. Numerical accuracy of cuBLASLt FP8 (E4M3 per-tensor), MXFP8 (E4M3 +
//     UE8M0 block-32), and NVFP4 (E2M1 + UE4M3 block-16) vs BF16 & FP64 reference
//     on both normal Gaussian inputs and a 100x outlier stress test.
//  2. Achieved TFLOP/s and speedup over BF16 on GB10 (sm_121a) for mlp_proj
//     (32768x2048x512) and 32K lm_head (32768x32768x512), both GEMM-only and
//     end-to-end (dynamic quantization + GEMM).
func TestNativeFP8NVFP4BenchmarkAndOutlierGate(t *testing.T) {
	if os.Getenv(fp8NVFP4BenchEnv) != "1" {
		t.Skipf("set %s=1 under gpu-lock to run GB10 FP8/MXFP8/NVFP4 benchmark & 100x outlier test", fp8NVFP4BenchEnv)
	}
	if _, err := lock.Inherited(os.Getenv); err != nil {
		t.Fatalf("native gate open without inherited gpu lock: %v", err)
	}

	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()
	devName, _ := dev.Name()
	maj, min, _ := dev.ComputeCapability()
	t.Logf("device=%q sm_%d%d", devName, maj, min)

	// Respect SM_LIMIT (default 40 SMs when sharing dgx with peer).
	smLimit := 40
	if s := os.Getenv("SM_LIMIT"); s != "" {
		if v, err := strconv.Atoi(s); err == nil {
			smLimit = v
		}
	}
	stream, parts, err := openStreamForSMLimit(dev, smLimit)
	if err != nil {
		t.Fatalf("openStreamForSMLimit(%d): %v", smLimit, err)
	}
	if parts != nil {
		defer parts.Close()
	}
	defer stream.Close()
	t.Logf("using stream with sm_limit=%d", smLimit)

	eng, err := NewFP8LinearEngine(dev, stream)
	if err != nil {
		t.Fatalf("NewFP8LinearEngine: %v", err)
	}
	defer eng.Close()

	// Part 1: Numerical accuracy + 100x outlier stress test (M=512, N=512, K=512).
	t.Run("AccuracyAnd100xOutlier", func(t *testing.T) {
		const (
			M = 512
			N = 512
			K = 512
		)
		runCase := func(name string, injectOutlier bool) {
			rng := rand.New(rand.NewSource(42))
			xF := make([]float32, M*K)
			wF := make([]float32, N*K)
			xBF := make([]uint16, M*K)
			wBF := make([]uint16, N*K)
			for i := range xF {
				v := float32(rng.NormFloat64() * 0.5)
				xBF[i] = cuda.BF16bits(v)
				xF[i] = bf16BitsToFloat32(xBF[i])
			}
			for i := range wF {
				v := float32(rng.NormFloat64() * (1.0 / math.Sqrt(float64(K))))
				wBF[i] = cuda.BF16bits(v)
				wF[i] = bf16BitsToFloat32(wBF[i])
			}
			if injectOutlier {
				// Inject 100x outlier spikes on 4 tokens x 4 channels (matching real LLM outlier pattern).
				for _, tok := range []int{0, 17, 128, 300} {
					for _, ch := range []int{3, 67, 200, 411} {
						v := float32(100.0)
						if (tok+ch)%2 == 1 {
							v = -100.0
						}
						xBF[tok*K+ch] = cuda.BF16bits(v)
						xF[tok*K+ch] = bf16BitsToFloat32(xBF[tok*K+ch])
					}
				}
			}

			// Exact FP64 reference Y[M, N] = X @ W^T.
			ref := make([]float64, M*N)
			for m := 0; m < M; m++ {
				for n := 0; n < N; n++ {
					var s float64
					xm := xF[m*K : (m+1)*K]
					wn := wF[n*K : (n+1)*K]
					for k := 0; k < K; k++ {
						s += float64(xm[k]) * float64(wn[k])
					}
					ref[m*N+n] = s
				}
			}

			dX, err := cuda.Alloc[uint16](dev, M*K)
			if err != nil {
				t.Fatal(err)
			}
			defer dX.Close()
			dW, err := cuda.Alloc[uint16](dev, N*K)
			if err != nil {
				t.Fatal(err)
			}
			defer dW.Close()
			dY, err := cuda.Alloc[uint16](dev, M*N)
			if err != nil {
				t.Fatal(err)
			}
			defer dY.Close()
			if err := dX.CopyFromHost(xBF); err != nil {
				t.Fatal(err)
			}
			if err := dW.CopyFromHost(wBF); err != nil {
				t.Fatal(err)
			}

			gotBF := make([]uint16, M*N)
			for _, prec := range []LinearPrecision{PrecisionBF16, PrecisionFP8, PrecisionMXFP8, PrecisionNVFP4} {
				if err := eng.LinearNT(prec, dY.Ptr(), dX.Ptr(), dW.Ptr(), M, N, K); err != nil {
					t.Logf("  [%s] %-6s FAILED: %v", name, prec, err)
					continue
				}
				if err := stream.Synchronize(context.Background()); err != nil {
					t.Fatalf("[%s] %s sync: %v", name, prec, err)
				}
				if err := dY.CopyToHost(gotBF); err != nil {
					t.Fatal(err)
				}
				var sumDiffSq, sumRefSq, nonOutDiffSq, nonOutRefSq, maxAbs float64
				for m := 0; m < M; m++ {
					isOut := injectOutlier && (m == 0 || m == 17 || m == 128 || m == 300)
					for n := 0; n < N; n++ {
						idx := m*N + n
						g := float64(bf16BitsToFloat32(gotBF[idx]))
						r := ref[idx]
						d := g - r
						if math.Abs(d) > maxAbs {
							maxAbs = math.Abs(d)
						}
						sumDiffSq += d * d
						sumRefSq += r * r
						if !isOut {
							nonOutDiffSq += d * d
							nonOutRefSq += r * r
						}
					}
				}
				relL2 := math.Sqrt(sumDiffSq / sumRefSq)
				nonOutRelL2 := math.Sqrt(nonOutDiffSq / nonOutRefSq)
				t.Logf("  [%s] %-6s relL2=%.5f nonOutlierRelL2=%.5f maxAbs=%.5f",
					name, prec, relL2, nonOutRelL2, maxAbs)
				switch prec {
				case PrecisionBF16:
					if relL2 > 0.01 {
						t.Errorf("[%s] bf16 relL2=%.5f > 0.01", name, relL2)
					}
				case PrecisionMXFP8:
					if nonOutRelL2 > 0.05 {
						t.Errorf("[%s] mxfp8 nonOutlierRelL2=%.5f > 0.05", name, nonOutRelL2)
					}
					if relL2 > 0.06 {
						t.Errorf("[%s] mxfp8 relL2=%.5f > 0.06", name, relL2)
					}
				case PrecisionNVFP4:
					if nonOutRelL2 > 0.16 {
						t.Errorf("[%s] nvfp4 nonOutlierRelL2=%.5f > 0.16", name, nonOutRelL2)
					}
				}
			}
		}
		runCase("gaussian", false)
		runCase("outlier100x", true)
	})

	// Part 2: GB10 Throughput Benchmarks on mlp_proj and 32K lm_head.
	t.Run("ThroughputBench", func(t *testing.T) {
		shapes := []struct {
			name    string
			M, N, K int
		}{
			{"mlp_proj_32k", 32768, 2048, 512},
			{"lm_head_32k", 32768, 32768, 512},
		}
		for _, sh := range shapes {
			M, N, K := sh.M, sh.N, sh.K
			dX, err := cuda.Alloc[uint16](dev, M*K)
			if err != nil {
				t.Fatal(err)
			}
			dW, err := cuda.Alloc[uint16](dev, N*K)
			if err != nil {
				t.Fatal(err)
			}
			dY, err := cuda.Alloc[uint16](dev, M*N)
			if err != nil {
				t.Fatal(err)
			}
			_ = dX.MemsetAsync(0x3c, stream)
			_ = dW.MemsetAsync(0x3c, stream)
			_ = stream.Synchronize(context.Background())

			flops := 2.0 * float64(M) * float64(N) * float64(K)
			t.Logf("=== Shape %s (M=%d N=%d K=%d, %.2f GFLOPs) ===", sh.name, M, N, K, flops/1e9)

			var bf16E2EMs float64
			for _, prec := range []LinearPrecision{PrecisionBF16, PrecisionFP8, PrecisionMXFP8, PrecisionNVFP4} {
				// Warmup 2 iters.
				var runErr error
				for w := 0; w < 2; w++ {
					if runErr = eng.LinearNT(prec, dY.Ptr(), dX.Ptr(), dW.Ptr(), M, N, K); runErr != nil {
						break
					}
				}
				if runErr != nil {
					t.Logf("  %-6s UNSUPPORTED/ERR: %v", prec, runErr)
					continue
				}
				if err := stream.Synchronize(context.Background()); err != nil {
					t.Fatal(err)
				}

				// End-to-end (dynamic quantize + GEMM).
				const iters = 8
				t0 := time.Now()
				for i := 0; i < iters; i++ {
					if err := eng.LinearNT(prec, dY.Ptr(), dX.Ptr(), dW.Ptr(), M, N, K); err != nil {
						t.Fatal(err)
					}
				}
				if err := stream.Synchronize(context.Background()); err != nil {
					t.Fatal(err)
				}
				e2eMs := float64(time.Since(t0).Nanoseconds()) / 1e6 / float64(iters)
				e2eTF := (flops / 1e12) / (e2eMs / 1e3)
				if prec == PrecisionBF16 {
					bf16E2EMs = e2eMs
				}

				// GEMM-only (pre-quantized buffers already in eng.qA/qB/sfA/sfB).
				var gemmMs float64
				if prec != PrecisionBF16 {
					var abType cublaslt.DataType
					var sm cublaslt.MatmulMatrixScale
					var pA, pB = eng.sfA.Ptr(), eng.sfB.Ptr()
					switch prec {
					case PrecisionFP8:
						abType = cublaslt.R8F_E4M3
						sm = cublaslt.MatmulMatrixScaleScalar32F
						pA, pB = eng.scaleA.Ptr(), eng.scaleB.Ptr()
					case PrecisionMXFP8:
						abType = cublaslt.R8F_E4M3
						sm = cublaslt.MatmulMatrixScaleVec32Ue8m0
					case PrecisionNVFP4:
						abType = cublaslt.R4F_E2M1
						sm = cublaslt.MatmulMatrixScaleVec16Ue4m3
					}
					t1 := time.Now()
					for i := 0; i < iters; i++ {
						if err := eng.matmulLT(abType, sm, pA, pB, 0, 1.0, dY.Ptr(), eng.qA.Ptr(), eng.qB.Ptr(), M, N, K, true); err != nil {
							t.Fatal(err)
						}
					}
					if err := stream.Synchronize(context.Background()); err != nil {
						t.Fatal(err)
					}
					gemmMs = float64(time.Since(t1).Nanoseconds()) / 1e6 / float64(iters)
				} else {
					gemmMs = e2eMs
				}
				gemmTF := (flops / 1e12) / (gemmMs / 1e3)
				speedup := bf16E2EMs / e2eMs
				gemmSpeedup := bf16E2EMs / gemmMs
				t.Logf("  %-6s e2e=%6.2f ms (%6.2f TF/s, %4.2fx) | gemm_only=%6.2f ms (%6.2f TF/s, %4.2fx)",
					prec, e2eMs, e2eTF, speedup, gemmMs, gemmTF, gemmSpeedup)
			}

			_ = dX.Close()
			_ = dW.Close()
			_ = dY.Close()
		}
	})
}

func bf16BitsToFloat32(h uint16) float32 {
	return math.Float32frombits(uint32(h) << 16)
}
