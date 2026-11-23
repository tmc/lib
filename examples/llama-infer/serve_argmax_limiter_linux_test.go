//go:build linux && !tpu

package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/limiter"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/stallmap"
)

// argmaxSplitCUDA is the change the limiter verdict on ServeArgmax points
// at: the same scan spread over many blocks of one row, combined by the last
// block to finish. It keeps ServeArgmax's tie rule, the lowest index wins.
// Grid: (chunks, rows). Block: 256.
const argmaxSplitCUDA = `
#define WARP 32
#define FULL 0xffffffffu
__device__ __forceinline__ void argmax_merge(float& best, int& index, float v, int i) {
    if (v > best || (v == best && i < index)) { best = v; index = i; }
}
__device__ __forceinline__ void argmax_block(float& best, int& index) {
    __shared__ float vals[WARP];
    __shared__ int idxs[WARP];
    #pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) {
        argmax_merge(best, index, __shfl_xor_sync(FULL, best, o), __shfl_xor_sync(FULL, index, o));
    }
    int lane = threadIdx.x % WARP, wid = threadIdx.x / WARP, nw = blockDim.x / WARP;
    if (lane == 0) { vals[wid] = best; idxs[wid] = index; }
    __syncthreads();
    if (wid == 0) {
        best = lane < nw ? vals[lane] : -3.402823466e+38f;
        index = lane < nw ? idxs[lane] : 0x7fffffff;
        #pragma unroll
        for (int o = WARP / 2; o > 0; o >>= 1) {
            argmax_merge(best, index, __shfl_xor_sync(FULL, best, o), __shfl_xor_sync(FULL, index, o));
        }
    }
    __syncthreads();
}
extern "C" __global__ void ServeArgmaxSplit(const float* __restrict__ logits, const float* __restrict__ w_scale,
        int* __restrict__ tokens, int vocab, float* __restrict__ part_val, int* __restrict__ part_idx,
        unsigned* __restrict__ done) {
    __shared__ bool last;
    int r = blockIdx.y, chunks = gridDim.x;
    const float* row = logits + (long long)r * vocab;
    int per = ((vocab + chunks - 1) / chunks + 3) & ~3;
    int lo = blockIdx.x * per, hi = min(vocab, lo + per);
    float best = -3.402823466e+38f;
    int index = 0x7fffffff;
    if (vocab % 4 == 0 && ((unsigned long long)row & 15u) == 0 &&
        (!w_scale || ((unsigned long long)w_scale & 15u) == 0)) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
        const float4* ws4 = reinterpret_cast<const float4*>(w_scale);
        for (int i = lo / 4 + threadIdx.x; i < hi / 4; i += blockDim.x) {
            float4 v = row4[i];
            if (w_scale) {
                float4 w = ws4[i];
                v.x *= w.x; v.y *= w.y; v.z *= w.z; v.w *= w.w;
            }
            argmax_merge(best, index, v.x, 4 * i);
            argmax_merge(best, index, v.y, 4 * i + 1);
            argmax_merge(best, index, v.z, 4 * i + 2);
            argmax_merge(best, index, v.w, 4 * i + 3);
        }
    } else {
        for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) {
            float v = row[i];
            if (w_scale) v *= w_scale[i];
            argmax_merge(best, index, v, i);
        }
    }
    argmax_block(best, index);
    if (threadIdx.x == 0) {
        part_val[r * chunks + blockIdx.x] = best;
        part_idx[r * chunks + blockIdx.x] = index;
        __threadfence();
        last = atomicAdd(&done[r], 1u) == (unsigned)(chunks - 1);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    best = -3.402823466e+38f;
    index = 0x7fffffff;
    for (int c = threadIdx.x; c < chunks; c += blockDim.x) {
        argmax_merge(best, index, ((volatile float*)part_val)[r * chunks + c], ((volatile int*)part_idx)[r * chunks + c]);
    }
    argmax_block(best, index);
    if (threadIdx.x == 0) {
        tokens[r] = index;
        done[r] = 0;
    }
}
`

// limiterOutEnv names the directory TestServeArgmaxLimiter records into.
// The test runs only when it is set, under gpu-lock.
const limiterOutEnv = "LIMITER_ARGMAX_OUT"

// TestServeArgmaxLimiter is the cudaprof limiter's proof on a real decode
// kernel. It diagnoses ServeArgmax at decode shape, records the verdict and
// the movement it predicts before the candidate runs, checks the candidate
// (ServeArgmaxSplit, the change the verdict recommends) against the
// reference, then diagnoses the candidate and compares the two.
func TestServeArgmaxLimiter(t *testing.T) {
	out := os.Getenv(limiterOutEnv)
	if out == "" {
		t.Skipf("set %s to a directory to run on a GPU", limiterOutEnv)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()
	sms, err := dev.Attribute(driver.DevAttrMultiprocessorCount)
	if err != nil {
		t.Fatal(err)
	}

	base, err := nvrtc.Compile(serveKernelsCUDA, nvrtc.WithName("serve.cu"), nvrtc.WithDeviceArch(dev),
		nvrtc.WithDefines("CUDAPROFILE_DISABLE=1"), nvrtc.WithLineInfo(), nvrtc.WithNoCache())
	if err != nil {
		t.Fatal(err)
	}
	baseMod, err := loadCUDAProgram(dev, base)
	if err != nil {
		t.Fatal(err)
	}
	defer baseMod.Close()
	var kernels serveKernels
	if err := cuda.Bind(baseMod, &kernels); err != nil {
		t.Fatal(err)
	}
	cand, err := nvrtc.Compile(argmaxSplitCUDA, nvrtc.WithName("argmax_split.cu"), nvrtc.WithDeviceArch(dev),
		nvrtc.WithLineInfo(), nvrtc.WithNoCache())
	if err != nil {
		t.Fatal(err)
	}
	candMod, err := loadCUDAProgram(dev, cand)
	if err != nil {
		t.Fatal(err)
	}
	defer candMod.Close()
	split, err := candMod.Function("ServeArgmaxSplit")
	if err != nil {
		t.Fatal(err)
	}

	const vocab = 128256 // Llama 3
	all, _ := serveArgmaxNormal(vocab)
	write := func(name string, v any) {
		data, err := json.MarshalIndent(v, "", "  ")
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(out, name), data, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	for _, rows := range []int{1, 8} {
		logits := all[:rows*vocab]
		want := serveArgmaxReference(logits, nil, vocab)
		chunks := 2 * sms
		var tok, done cuda.Slice[int32]
		var x, partVal cuda.Slice[float32]
		var partIdx cuda.Slice[int32]
		alloc := func() (err error) {
			if x, err = cuda.Alloc[float32](dev, len(logits)); err != nil {
				return err
			}
			if err = x.CopyFromHost(logits); err != nil {
				return err
			}
			if tok, err = cuda.Alloc[int32](dev, rows); err != nil {
				return err
			}
			if partVal, err = cuda.Alloc[float32](dev, rows*chunks); err != nil {
				return err
			}
			if partIdx, err = cuda.Alloc[int32](dev, rows*chunks); err != nil {
				return err
			}
			if done, err = cuda.Alloc[int32](dev, rows); err != nil {
				return err
			}
			return done.CopyFromHost(make([]int32, rows))
		}
		if err := dev.WithContext(alloc); err != nil {
			t.Fatal(err)
		}
		var noScale driver.DevicePtr
		baseKernel := limiter.Kernel{
			Name:   "ServeArgmax",
			Launch: limiter.Launch{Grid: [3]int{rows, 1, 1}, Block: [3]int{1024, 1, 1}},
			Run: func() error {
				return cuda.OwnedKernel(kernels.Argmax).Grid(uint32(rows), 1, 1).Block(1024, 1, 1).Launch(x, noScale, tok, int32(vocab))
			},
		}
		candKernel := limiter.Kernel{
			Name:   "ServeArgmaxSplit",
			Launch: limiter.Launch{Grid: [3]int{chunks, rows, 1}, Block: [3]int{256, 1, 1}},
			Run: func() error {
				return cuda.OwnedKernel(split).Grid(uint32(chunks), uint32(rows), 1).Block(256, 1, 1).Launch(x, noScale, tok, int32(vocab), partVal, partIdx, done)
			},
		}
		check := func(k limiter.Kernel) {
			got := make([]int32, rows)
			if err := dev.WithContext(func() error {
				if err := tok.CopyFromHost(make([]int32, rows)); err != nil {
					return err
				}
				if err := k.Run(); err != nil {
					return err
				}
				if err := driver.CtxSynchronize(); err != nil {
					return err
				}
				return tok.CopyToHost(got)
			}); err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(got, want) {
				t.Fatalf("%s rows=%d: got %v, want %v", k.Name, rows, got, want)
			}
		}
		check(baseKernel)
		check(candKernel)

		// Both kernels in one CollectAll per repeat: a kernel not PC sampled
		// before the range profiler first runs cannot be sampled after it.
		// The prediction below is derived from the baseline verdicts only;
		// earlier runs sealed the same prediction before any candidate
		// measurement.
		ks := []limiter.Kernel{baseKernel, candKernel}
		ins := make([][]*limiter.Input, len(ks))
		vs := make([][]*limiter.Verdict, len(ks))
		for rep := range 3 {
			got, err := limiter.CollectAll(dev, ks, limiter.Options{KeepPCs: rep == 0})
			if err != nil {
				t.Fatal(err)
			}
			for i, in := range got {
				in.Residency = "device"
				v, err := limiter.Diagnose(*in)
				if err != nil {
					t.Fatal(err)
				}
				t.Logf("%s rows=%d rep %d: %s (%.2f) kernel %.2f us, collect overhead %.0fx (%d passes, %d samples)",
					ks[i].Name, rows, rep, v.Limiter, v.Confidence, in.Cost.KernelNs/1e3, in.Cost.Overhead(), in.Cost.Passes, in.Cost.Samples)
				ins[i] = append(ins[i], in)
				vs[i] = append(vs[i], v)
			}
		}
		for i, k := range ks {
			write(fmt.Sprintf("%s-rows%d-inputs.json", k.Name, rows), ins[i])
			write(fmt.Sprintf("%s-rows%d-verdicts.json", k.Name, rows), vs[i])
		}
		before, after := vs[0], vs[1]

		pred := map[string]any{
			"kernel": "ServeArgmax", "rows": rows,
			"verdict": before[0].Limiter, "confidence": before[0].Confidence,
			"action": before[0].Actions[0].ID, "watch": before[0].Actions[0].Watch,
			"predicts": "the candidate relieves " + string(before[0].Limiter) + ": its score falls and duration drops beyond A/A noise",
		}
		data, _ := json.Marshal(pred)
		sum := sha256.Sum256(data)
		t.Logf("prediction rows=%d sha256 %s: %s", rows, hex.EncodeToString(sum[:]), data)
		write(fmt.Sprintf("prediction-rows%d.json", rows), pred)

		cmp, err := limiter.Compare(before, after)
		if err != nil {
			t.Fatal(err)
		}
		write(fmt.Sprintf("compare-rows%d.json", rows), cmp)
		t.Logf("compare rows=%d: %s -> %s, speedup %.2fx (duration moved %t, noise %.0f ns), base limiter score %.2f -> %.2f",
			rows, cmp.Base, cmp.Candidate, cmp.Speedup, cmp.Duration.Moved, cmp.Duration.Noise, cmp.BaseLimiter.Base, cmp.BaseLimiter.Candidate)

		if rows == 1 {
			stallMap(t, out, base.CUBIN(), "ServeArgmax")
		}
		dev.WithContext(func() error {
			x.Close()
			tok.Close()
			partVal.Close()
			partIdx.Close()
			done.Close()
			return nil
		})
	}
}

// stallMap disassembles the kernel with nvdisasm and joins the samples kept
// in the recorded inputs onto it.
func stallMap(t *testing.T, out string, cubin []byte, kernel string) {
	t.Helper()
	data, err := os.ReadFile(filepath.Join(out, kernel+"-rows1-inputs.json"))
	if err != nil {
		t.Fatal(err)
	}
	var ins []*limiter.Input
	if err := json.Unmarshal(data, &ins); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(out, "serve.cubin"), cubin, 0o644); err != nil {
		t.Fatal(err)
	}
	res, err := (sass.Disassembler{}).Disassemble(context.Background(), cubin, sass.Options{SourceLines: true})
	if err != nil {
		t.Logf("nvdisasm: %v; no stall map", err)
		return
	}
	dis, err := sass.ParseString(string(res.Stdout))
	if err != nil {
		t.Fatal(err)
	}
	i := slices.IndexFunc(dis.Functions, func(f *sass.Function) bool { return f.Name == kernel })
	if i < 0 {
		t.Fatalf("no %s in disassembly", kernel)
	}
	m, err := stallmap.Build(kernel, ins[0].PCs, dis.Functions[i], cubin)
	if err != nil {
		t.Fatal(err)
	}
	m.Device, m.Arch = ins[0].Device, ins[0].Arch
	if c := ins[0].Cost; c != nil {
		m.Launches, m.GPUTimeNs = c.SampledLaunches, c.SampledKernelNs*float64(c.SampledLaunches)
	}
	m.AddSource("serve.cu", []byte(serveKernelsCUDA))
	data, err = json.MarshalIndent(m, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(out, kernel+"-stallmap.json"), data, 0o644); err != nil {
		t.Fatal(err)
	}
	for _, l := range m.Hot(5) {
		t.Logf("hot %s:%d %d samples, top %s", l.File, l.Line, l.Samples, l.Top)
	}
}
