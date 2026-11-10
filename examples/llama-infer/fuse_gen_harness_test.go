//go:build !tpu

package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudahostemu"
	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
)

var (
	fuseGenHarnessOut     = flag.String("fusegen.harness", "", "write the native FP8 epilogue harness (CUDA C++ for nvcc) to this file")
	fuseGenHarnessCluster = flag.Bool("fusegen.cluster", false, "with -fusegen.harness, generate the cluster schedule (sm_90 and later)")
)

// fuseGenHarnessUnfused are the serve.cu kernels of the unfused sequences the
// harness times against: RMSNorm or SwiGLU to BF16, then per-row FP8
// quantization.
var fuseGenHarnessUnfused = []string{
	"__device__ __forceinline__ bf16 tobf(",
	"__device__ __forceinline__ unsigned pack_bf2(",
	"__device__ __forceinline__ float smooth_w(",
	`extern "C" __global__ void ServeRMSNorm(`,
	`extern "C" __global__ void ServeSwiGLU(`,
	`extern "C" __global__ void ServeQuantRowsBF16ToFP8(`,
}

// fuseGenHarnessMain runs three arms for each epilogue at Llama-3.2-1B widths:
// U, the unfused serve.cu sequence; S, serve.cu's fused kernel; and G, the
// kernel egraph and cudalower generate. It checks G against S as
// TestFuseGenAddRMSNormFP8 does, then times G against U, G against S, and G
// against itself (the noise floor) in ABBA pairs.
//
// Usage: harness [rows [pairs [iters]]]. It exits 1 if parity fails.
const fuseGenHarnessMain = `
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <vector>
#include <algorithm>
#if defined(EG_HOST_EMU)
#include <chrono>
// The emulator has no events: time on the host clock. Launches are synchronous.
typedef std::chrono::steady_clock::time_point* cudaEvent_t;
static cudaError_t cudaEventCreate(cudaEvent_t* e) { *e = new std::chrono::steady_clock::time_point(); return cudaSuccess; }
static cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t = nullptr) { *e = std::chrono::steady_clock::now(); return cudaSuccess; }
static cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
static cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t a, cudaEvent_t b) { *ms = std::chrono::duration<float, std::milli>(*b - *a).count(); return cudaSuccess; }
static cudaError_t cudaEventDestroy(cudaEvent_t e) { delete e; return cudaSuccess; }
#endif

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(2); } } while (0)

extern "C" __global__ void lane15_add(float* __restrict__ x, const float* __restrict__ r, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += r[i];
}

static unsigned long long lane15_seed = 15;
static float lane15_normal() {
    // Box-Muller over a 64-bit LCG; deterministic across hosts.
    auto u = [] { lane15_seed = lane15_seed * 6364136223846793005ull + 1442695040888963407ull; return ((lane15_seed >> 11) + 0.5) / 9007199254740992.0; };
    return (float)(sqrt(-2 * log(u())) * cos(6.283185307179586 * u()));
}

template <class T> static T* upload(const std::vector<T>& v) {
    T* p; CK(cudaMalloc((void**)&p, v.size() * sizeof(T)));
    CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
template <class T> static T* alloc(size_t n) { T* p; CK(cudaMalloc((void**)&p, n * sizeof(T))); return p; }
template <class T> static std::vector<T> download(const T* p, size_t n) {
    std::vector<T> v(n); CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v;
}
static unsigned short host_bf16(float f) { unsigned u; memcpy(&u, &f, 4); u += 0x7fffu + ((u >> 16) & 1u); return (unsigned short)(u >> 16); }

static int parity(const char* name, int d, const std::vector<unsigned char>& g, const std::vector<unsigned char>& s,
    const std::vector<float>& gs, const std::vector<float>& ss, const std::vector<float>* gx, const std::vector<float>* sx) {
    double max_scale = 0, max_x = 0;
    int off = 0, far = 0;
    for (size_t r = 0; r < ss.size(); r++) max_scale = fmax(max_scale, fabs(gs[r] - ss[r]) / ss[r]);
    for (size_t i = 0; i < s.size(); i++) {
        if (g[i] == s[i]) continue;
        off++;
        if ((g[i] & 0x80) != (s[i] & 0x80) || abs((int)(g[i] & 0x7f) - (int)(s[i] & 0x7f)) > 1) far++;
    }
    if (gx) for (size_t i = 0; i < sx->size(); i++) max_x = fmax(max_x, fabs((*gx)[i] - (*sx)[i]) / fmax(fabs((*sx)[i]), 1e-30));
    bool ok = max_scale <= 1e-6 && far == 0 && off * 1000 <= (int)s.size() && max_x <= 1e-6;
    printf("parity %s rows=%d codes_off=%d/%zu codes_far=%d max_scale_rel=%.3g max_residual_rel=%.3g %s\n",
        name, (int)ss.size(), off, s.size(), far, max_scale, max_x, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

template <class F> static double time_us(F f, int iters) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    f();
    CK(cudaEventRecord(a, 0));
    for (int i = 0; i < iters; i++) f();
    CK(cudaEventRecord(b, 0));
    CK(cudaEventSynchronize(b));
    float ms; CK(cudaEventElapsedTime(&ms, a, b));
    CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
    return 1000.0 * ms / iters;
}

// abba times arms a and b in pairs ordered a b b a and reports the median
// per-launch time of each, the median per-pair ratio b/a, how many pairs b
// won, and the two-sided sign-test p of that count.
template <class A, class B> static void abba(const char* name, const char* an, A a, const char* bn, B b, int rows, int pairs, int iters) {
    std::vector<double> ta, tb, ratio;
    int bwins = 0;
    for (int p = 0; p < pairs; p++) {
        double a1 = time_us(a, iters), b1 = time_us(b, iters), b2 = time_us(b, iters), a2 = time_us(a, iters);
        double ma = (a1 + a2) / 2, mb = (b1 + b2) / 2;
        ta.push_back(ma); tb.push_back(mb); ratio.push_back(mb / ma);
        if (mb < ma) bwins++;
    }
    auto median = [](std::vector<double> v) { std::sort(v.begin(), v.end()); size_t n = v.size(); return n % 2 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2; };
    int k = std::min(bwins, pairs - bwins);
    double tail = 0, c = 1;
    for (int i = 0; i <= k; i++) { tail += c; c = c * (pairs - i) / (i + 1); }
    double pv = std::min(1.0, 2 * tail / pow(2.0, pairs));
    printf("abba %s rows=%d a=%s b=%s pairs=%d iters=%d median_a_us=%.3f median_b_us=%.3f median_b_over_a=%.4f b_faster=%d/%d sign_p=%.3g\n",
        name, rows, an, bn, pairs, iters, median(ta), median(tb), median(ratio), bwins, pairs, pv);
}

int main(int argc, char** argv) {
    const int H = 2048, I = 8192;
    const float eps = 1e-5f;
    int rows = argc > 1 ? atoi(argv[1]) : 1, pairs = argc > 2 ? atoi(argv[2]) : 20, iters = argc > 3 ? atoi(argv[3]) : 200;
    if (rows <= 0 || pairs <= 0 || iters <= 0) { fprintf(stderr, "usage: harness [rows [pairs [iters]]]\n"); return 2; }
    std::vector<float> hx(rows * H), hres(rows * H), hw(H), hgu((size_t)rows * 2 * I);
    for (auto& v : hx) v = lane15_normal();
    for (auto& v : hres) v = 2 * lane15_normal();
    for (auto& v : hgu) v = 3 * lane15_normal();
    std::vector<unsigned short> hwb(H);
    for (int i = 0; i < H; i++) hwb[i] = host_bf16(0.5f * lane15_normal());
    float *x0 = upload(hx), *res = upload(hres), *gu = upload(hgu);
    unsigned short* w = upload(hwb);
    float *ones_r = upload(std::vector<float>(rows, 1.0f)), *ones_h = upload(std::vector<float>(H, 1.0f)), *ones_2i = upload(std::vector<float>(2 * I, 1.0f));
    float *x = alloc<float>(rows * H), *x_out = alloc<float>(rows * H), *scale = alloc<float>(rows), *gscale = alloc<float>(rows);
    unsigned char *codes = alloc<unsigned char>((size_t)rows * I), *gcodes = alloc<unsigned char>((size_t)rows * I);
    unsigned short* mid = alloc<unsigned short>((size_t)rows * I);
    int fail = 0;

    // quant_fp8(rmsnorm(x + res, w, eps)).
    auto norm_s = [&] { EG_LAUNCH(ServeRMSNormFP8, dim3(rows), dim3(H / 8), 0, 0, x, (const int*)nullptr, (const int*)nullptr, res, ones_r, ones_h, w, 0.0f, codes, scale, H, eps); };
    auto norm_g = [&] { gen_add_rmsnorm_fp8_launch(rows, x, res, w, x_out, gcodes, gscale, 0); };
    auto norm_u = [&] {
        EG_LAUNCH(lane15_add, dim3((rows * H + 255) / 256), dim3(256), 0, 0, x, res, rows * H);
        EG_LAUNCH(ServeRMSNorm, dim3(rows), dim3(H / 8), 0, 0, x, (const int*)nullptr, w, mid, H, eps);
        EG_LAUNCH(ServeQuantRowsBF16ToFP8, dim3(rows), dim3(256), 0, 0, mid, (const int*)nullptr, (const unsigned short*)nullptr, 0.0f, codes, scale, H, 1.0f);
    };
    CK(cudaMemcpy(x, x0, rows * H * sizeof(float), cudaMemcpyDeviceToDevice));
    norm_s();
    gen_add_rmsnorm_fp8_launch(rows, x0, res, w, x_out, gcodes, gscale, 0);
    CK(cudaDeviceSynchronize());
    {
        auto gx = download(x_out, rows * H), sx = download(x, rows * H);
        fail |= parity("add_rmsnorm_fp8", H, download(gcodes, rows * H), download(codes, rows * H), download(gscale, rows), download(scale, rows), &gx, &sx);
    }

    // quant_fp8(swiglu(gu)).
    unsigned sw_threads = I > 16 * 512 ? 1024 : 512;
    auto act_s = [&] { EG_LAUNCH(ServeSwiGLUFP8, dim3(rows), dim3(sw_threads), 0, 0, gu, (const int*)nullptr, ones_r, ones_2i, codes, scale, I); };
    auto act_g = [&] { gen_swiglu_fp8_launch(rows, gu, gcodes, gscale, 0); };
    auto act_u = [&] {
        EG_LAUNCH(ServeSwiGLU, dim3((I / 4 + 255) / 256, rows), dim3(256), 0, 0, gu, mid, I);
        EG_LAUNCH(ServeQuantRowsBF16ToFP8, dim3(rows), dim3(256), 0, 0, mid, (const int*)nullptr, (const unsigned short*)nullptr, 0.0f, codes, scale, I, 1.0f);
    };
    act_s();
    act_g();
    CK(cudaDeviceSynchronize());
    fail |= parity("swiglu_fp8", I, download(gcodes, (size_t)rows * I), download(codes, (size_t)rows * I), download(gscale, rows), download(scale, rows), nullptr, nullptr);
    if (fail) return 1;

    abba("add_rmsnorm_fp8", "unfused", norm_u, "generated", norm_g, rows, pairs, iters);
    abba("add_rmsnorm_fp8", "serve", norm_s, "generated", norm_g, rows, pairs, iters);
    abba("add_rmsnorm_fp8", "generated", norm_g, "generated", norm_g, rows, pairs, iters);
    abba("swiglu_fp8", "unfused", act_u, "generated", act_g, rows, pairs, iters);
    abba("swiglu_fp8", "serve", act_s, "generated", act_g, rows, pairs, iters);
    abba("swiglu_fp8", "generated", act_g, "generated", act_g, rows, pairs, iters);
    CK(cudaGetLastError());
    return 0;
}
`

// fuseGenHarnessSource returns the native harness: the serve.cu kernels, the
// generated kernels and fuseGenHarnessMain, one nvcc translation unit. With
// cluster, the generated launchers split rows <= cudalower.ClusterMaxRows
// over 8-CTA clusters, which needs sm_90 or later.
func fuseGenHarnessSource(t *testing.T, cluster bool) string {
	t.Helper()
	src, err := os.ReadFile("serve.cu")
	if err != nil {
		t.Fatal(err)
	}
	var b strings.Builder
	b.WriteString("// Lane 15 native harness, written by TestFuseGenNativeHarness. Do not edit.\n")
	b.WriteString(cudalower.Prelude)
	b.WriteString(serveFP8Source(t))
	for _, sig := range fuseGenHarnessUnfused {
		f, err := cutCUDAFunc(string(src), sig)
		if err != nil {
			t.Fatal(err)
		}
		b.WriteString(f)
		b.WriteString("\n")
	}
	norm := newRMSNormFP8Inputs(t, false).generated
	act, err := cudalower.SwiGLUFP8("gen_swiglu_fp8", llama1BInter, false)
	if err != nil {
		t.Fatal(err)
	}
	for _, k := range []cudalower.RowKernel{norm, act} {
		k.Cluster = cluster
		s, err := k.CUDA()
		if err != nil {
			t.Fatal(err)
		}
		l, err := k.Launcher()
		if err != nil {
			t.Fatal(err)
		}
		b.WriteString(s)
		b.WriteString(l)
	}
	b.WriteString(fuseGenHarnessMain)
	return b.String()
}

// TestFuseGenNativeHarness runs the native harness under cudahostemu at two
// rows, one pair and one iteration, in the plain and cluster schedules, which
// checks its parity path and that every arm launches, and writes it to
// -fusegen.harness when set.
func TestFuseGenNativeHarness(t *testing.T) {
	if *fuseGenHarnessOut != "" {
		if err := os.WriteFile(*fuseGenHarnessOut, []byte(fuseGenHarnessSource(t, *fuseGenHarnessCluster)), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	cxx, err := cudahostemu.Compiler()
	if err != nil {
		t.Skipf("cudahostemu: %v", err)
	}
	for _, cluster := range []bool{false, true} {
		t.Run(fmt.Sprintf("cluster%t", cluster), func(t *testing.T) {
			src := fuseGenHarnessSource(t, cluster)
			dir := t.TempDir()
			if err := cudahostemu.WriteHeaders(dir); err != nil {
				t.Fatal(err)
			}
			cc, bin := filepath.Join(dir, "harness.cc"), filepath.Join(dir, "harness")
			if err := os.WriteFile(cc, []byte("#include \""+cudahostemu.Header+"\"\n"+src), 0o644); err != nil {
				t.Fatal(err)
			}
			if out, err := exec.Command(cxx, "-std=c++20", "-O1", "-w", "-pthread", "-I", dir, "-o", bin, cc).CombinedOutput(); err != nil {
				t.Fatalf("compile harness: %v\n%s", err, out)
			}
			out, err := exec.CommandContext(context.Background(), bin, "2", "1", "1").CombinedOutput()
			if err != nil {
				t.Fatalf("harness: %v\n%s", err, out)
			}
			t.Logf("%s", out)
			for _, re := range []string{
				`(?m)^parity add_rmsnorm_fp8 rows=2 codes_off=0/4096 .* PASS$`,
				`(?m)^parity swiglu_fp8 rows=2 codes_off=0/16384 .* PASS$`,
			} {
				if !regexp.MustCompile(re).Match(out) {
					t.Errorf("harness output does not match %s", re)
				}
			}
			if n := strings.Count(string(out), "\nabba "); n != 6 {
				t.Errorf("harness reported %d ABBA comparisons, want 6", n)
			}
		})
	}
}
