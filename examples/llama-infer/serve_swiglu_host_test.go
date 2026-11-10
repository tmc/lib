//go:build !tpu

package main

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

// The tests in this file run ServeSwiGLUFP8 from serve.cu on the CPU. The
// kernel's source text is cut out of serve.cu and compiled as C++ beside
// shims for the CUDA built-ins it uses, and each block runs as blockDim
// threads with a real barrier, so the code under test is the code the GPU
// compiles, not a transcription of it. Without __CUDA_ARCH__ the fp8
// rounding is tofp8 rather than cvt.rn.satfinite; both paths of the kernel
// share it, so comparing the paths to each other is exact.

// serveSwiGLUHostFuncs are the serve.cu definitions the harness needs, by
// the text that starts each one.
var serveSwiGLUHostFuncs = []string{
	"__device__ __forceinline__ fp8 tofp8(",
	"__device__ __forceinline__ unsigned short pack_fp8x2(",
	"__device__ __forceinline__ unsigned pack_fp8x4(",
	"__device__ __forceinline__ float4 swiglu_fp8_4(",
	"__device__ __forceinline__ void swiglu_fp8_wide(",
	`extern "C" __global__ void ServeSwiGLUFP8(`,
}

const serveSwiGLUHostPrelude = `#include <math.h>
#include <float.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

#define __device__
#define __forceinline__ inline
#define __global__
#define __restrict__ __restrict
#define __shared__
#define WARP 32
#define SERVE_IKET_BEGIN(id)
#define SERVE_IKET_END()
#define SERVE_IKET_SUB_BEGIN(id)
#define SERVE_IKET_SUB_END()
#define SERVE_IKET_SUB_PAYLOAD(id, val)
#define SERVE_PDL_WAIT()
#define SERVE_PDL_LAUNCH_DEPENDENTS()
#define SERVE_RESTRICT __restrict__
#define SERVE_LDG(p) __ldg(p)
#define SERVE_PDL_PREFETCH(p)

struct float4 { float x, y, z, w; };
struct dim3 { unsigned x, y, z; };
static thread_local dim3 threadIdx;
static dim3 blockIdx, blockDim;

static inline unsigned __float_as_uint(float f) { unsigned u; memcpy(&u, &f, 4); return u; }
static inline float __uint_as_float(unsigned u) { float f; memcpy(&f, &u, 4); return f; }

// barrier is a reusable barrier for the threads of one block.
struct barrier {
    std::mutex mu;
    std::condition_variable cv;
    unsigned n = 0, waiting = 0, gen = 0;
    void wait() {
        std::unique_lock<std::mutex> l(mu);
        unsigned g = gen;
        if (++waiting == n) { waiting = 0; gen++; cv.notify_all(); return; }
        cv.wait(l, [&] { return gen != g; });
    }
};
static barrier bar;
static std::vector<float> lanes;

// block_max is the reduction of serve.cu's block_max: every thread gets the
// largest v of the block.
static float block_max(float v, float*) {
    lanes[threadIdx.x] = v;
    bar.wait();
    float m = -3.402823466e+38f;
    for (float x : lanes) m = fmaxf(m, x);
    bar.wait();
    return m;
}

typedef unsigned char fp8;
`

const serveSwiGLUHostMain = `
template <typename T> static void readAll(T* p, size_t n) {
    if (fread(p, sizeof(T), n, stdin) != n) { fprintf(stderr, "short input\n"); exit(2); }
}

// main reads rows, inter and the block size, then gu, slots, x_scale and
// w_scale, runs one block per row, and writes the fp8 rows and the scales.
int main() {
    int32_t hdr[3];
    readAll(hdr, 3);
    int rows = hdr[0], inter = hdr[1], block = hdr[2];
    std::vector<float> gu((size_t)rows * 2 * inter), xs(rows), ws(2 * (size_t)inter), scale(rows);
    std::vector<int32_t> slots(rows);
    std::vector<unsigned char> out((size_t)rows * inter);
    readAll(gu.data(), gu.size());
    readAll(slots.data(), slots.size());
    readAll(xs.data(), xs.size());
    readAll(ws.data(), ws.size());
    blockDim = dim3{(unsigned)block, 1, 1};
    bar.n = block;
    lanes.assign(block, 0.0f);
    for (int r = 0; r < rows; r++) {
        blockIdx = dim3{(unsigned)r, 0, 0};
        std::vector<std::thread> ts;
        for (int t = 0; t < block; t++) {
            ts.emplace_back([&, t] {
                threadIdx = dim3{(unsigned)t, 0, 0};
                ServeSwiGLUFP8(gu.data(), (const int*)slots.data(), xs.data(), ws.data(), out.data(), scale.data(), inter);
            });
        }
        for (auto& th : ts) th.join();
    }
    fwrite(out.data(), 1, out.size(), stdout);
    fwrite(scale.data(), sizeof(float), scale.size(), stdout);
    return 0;
}
`

// cutCUDAFunc returns the definition in src that starts with sig, through
// the brace that closes its body.
func cutCUDAFunc(src, sig string) (string, error) {
	i := strings.Index(src, sig)
	if i < 0 {
		return "", fmt.Errorf("serve.cu has no %q", sig)
	}
	open := strings.IndexByte(src[i:], '{')
	if open < 0 {
		return "", fmt.Errorf("%q has no body", sig)
	}
	depth := 0
	for j := i + open; j < len(src); j++ {
		switch src[j] {
		case '{':
			depth++
		case '}':
			depth--
			if depth == 0 {
				return src[i : j+1], nil
			}
		}
	}
	return "", fmt.Errorf("%q: unbalanced braces", sig)
}

// buildServeSwiGLUHost compiles the harness and returns the binary's path.
func buildServeSwiGLUHost(t *testing.T) string {
	t.Helper()
	cxx, err := exec.LookPath("clang++")
	if err != nil {
		cxx, err = exec.LookPath("g++")
	}
	if err != nil {
		t.Skip("no C++ compiler; host run of ServeSwiGLUFP8 skipped")
	}
	src, err := os.ReadFile("serve.cu")
	if err != nil {
		t.Fatal(err)
	}
	var b strings.Builder
	b.WriteString(serveSwiGLUHostPrelude)
	for _, sig := range serveSwiGLUHostFuncs {
		f, err := cutCUDAFunc(string(src), sig)
		if err != nil {
			t.Fatal(err)
		}
		b.WriteString(f)
		b.WriteString("\n\n")
	}
	b.WriteString(serveSwiGLUHostMain)
	dir := t.TempDir()
	cc := filepath.Join(dir, "swiglu.cc")
	if err := os.WriteFile(cc, []byte(b.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	bin := filepath.Join(dir, "swiglu")
	if out, err := exec.Command(cxx, "-std=c++17", "-O1", "-pthread", "-o", bin, cc).CombinedOutput(); err != nil {
		t.Fatalf("compile ServeSwiGLUFP8 for the host: %v\n%s", err, out)
	}
	return bin
}

// swigluInput is one launch's inputs.
type swigluInput struct {
	rows, inter int
	gu          []float32
	slots       []int32
	xScale      []float32
	wScale      []float32
}

func newSwiGLUInput(rows, inter int, seed uint64) swigluInput {
	rng := rand.New(rand.NewPCG(seed, 1))
	in := swigluInput{rows: rows, inter: inter,
		gu:     make([]float32, rows*2*inter),
		slots:  make([]int32, rows),
		xScale: make([]float32, rows),
		wScale: make([]float32, 2*inter)}
	for i := range in.gu {
		in.gu[i] = float32(rng.NormFloat64() * 40)
	}
	for r := range in.xScale {
		in.xScale[r] = 0.01 + 0.02*float32(rng.Float64())
		in.slots[r] = int32(r)
	}
	for i := range in.wScale {
		in.wScale[i] = 0.002 + 0.004*float32(rng.Float64())
	}
	return in
}

// runSwiGLUHost runs the harness with block threads per row and returns the
// fp8 rows and their scales.
func runSwiGLUHost(t *testing.T, bin string, in swigluInput, block int) ([]byte, []float32) {
	t.Helper()
	var stdin bytes.Buffer
	for _, v := range []any{[]int32{int32(in.rows), int32(in.inter), int32(block)}, in.gu, in.slots, in.xScale, in.wScale} {
		if err := binary.Write(&stdin, binary.LittleEndian, v); err != nil {
			t.Fatal(err)
		}
	}
	cmd := exec.Command(bin)
	cmd.Stdin = &stdin
	out, err := cmd.Output()
	if err != nil {
		t.Fatalf("run harness (block %d): %v", block, err)
	}
	if want := in.rows*in.inter + 4*in.rows; len(out) != want {
		t.Fatalf("harness wrote %d bytes, want %d", len(out), want)
	}
	q := out[:in.rows*in.inter]
	scales := make([]float32, in.rows)
	if err := binary.Read(bytes.NewReader(out[len(q):]), binary.LittleEndian, scales); err != nil {
		t.Fatal(err)
	}
	return q, scales
}

// checkSwiGLUReference compares the dequantized rows with silu(g)*u
// computed in float64. An e4m3 value carries three mantissa bits, so each
// value is within 1/16 of itself plus half the smallest subnormal step.
func checkSwiGLUReference(t *testing.T, in swigluInput, q []byte, scales []float32) {
	t.Helper()
	n := in.inter
	for r := 0; r < in.rows; r++ {
		if in.slots[r] < 0 {
			continue
		}
		sx := float64(in.xScale[r])
		bad := 0
		for c := 0; c < n; c++ {
			g := float64(in.gu[r*2*n+c]) * sx * float64(in.wScale[c])
			u := float64(in.gu[r*2*n+n+c]) * sx * float64(in.wScale[n+c])
			want := g / (1 + math.Exp(-g)) * u
			got := float64(fp8E4M3Value(q[r*n+c])) * float64(scales[r])
			if math.Abs(got-want) > math.Abs(want)/16+float64(scales[r])/1024 {
				if bad++; bad <= 3 {
					t.Errorf("row %d col %d: dequantized %g, want %g", r, c, got, want)
				}
			}
		}
		if bad > 3 {
			t.Errorf("row %d: %d of %d values outside fp8 rounding", r, bad, n)
		}
	}
}

// TestServeSwiGLUFP8WidePathMatchesRegisterPath runs rows that fit the
// kernel's registers once with enough threads to hold them and again with
// too few, which takes the two-pass path, and requires the same bytes.
func TestServeSwiGLUFP8WidePathMatchesRegisterPath(t *testing.T) {
	bin := buildServeSwiGLUHost(t)
	for _, tc := range []struct {
		inter, held, wide int
	}{
		{inter: 128, held: 8, wide: 4},  // 32 quads: 8 threads hold 4 each, 4 threads would need 8
		{inter: 256, held: 16, wide: 1}, // one thread computing 64 quads twice
		{inter: 132, held: 9, wide: 2},  // a width that is not a power of two
	} {
		t.Run(fmt.Sprint(tc.inter), func(t *testing.T) {
			if n4 := tc.inter / 4; n4 > 4*tc.held || n4 <= 4*tc.wide {
				t.Fatalf("inter %d: block %d must hold the row and block %d must not", tc.inter, tc.held, tc.wide)
			}
			in := newSwiGLUInput(3, tc.inter, uint64(tc.inter))
			in.slots[1] = -1 // a padding row stores zeros on both paths
			heldQ, heldS := runSwiGLUHost(t, bin, in, tc.held)
			wideQ, wideS := runSwiGLUHost(t, bin, in, tc.wide)
			if !bytes.Equal(heldQ, wideQ) {
				t.Errorf("fp8 rows differ between the register path (block %d) and the wide path (block %d)", tc.held, tc.wide)
			}
			for r := range heldS {
				if math.Float32bits(heldS[r]) != math.Float32bits(wideS[r]) {
					t.Errorf("row %d scale: register path %g, wide path %g", r, heldS[r], wideS[r])
				}
			}
			if heldS[1] != 0 || bytes.Count(heldQ[tc.inter:2*tc.inter], []byte{0}) != tc.inter {
				t.Errorf("padding row: scale %g, want 0 and zero bytes", heldS[1])
			}
			checkSwiGLUReference(t, in, heldQ, heldS)
		})
	}
}

// TestServeSwiGLUFP8Llama70BWidth runs the 28672-wide intermediate row of
// Llama 3.x 70B at the 1024 threads serveSwiGLUFP8Threads launches it with.
// The register path holds 16384 values at that block size, which is the
// limit newServeStep used to enforce.
func TestServeSwiGLUFP8Llama70BWidth(t *testing.T) {
	if testing.Short() {
		t.Skip("runs 1024 threads per row")
	}
	bin := buildServeSwiGLUHost(t)
	const inter = 28672
	block := int(serveSwiGLUFP8Threads(inter))
	if block != 1024 || inter/4 <= 4*block {
		t.Fatalf("serveSwiGLUFP8Threads(%d) = %d; the test needs the wide path at 1024 threads", inter, block)
	}
	in := newSwiGLUInput(2, inter, 70)
	q, s := runSwiGLUHost(t, bin, in, block)
	checkSwiGLUReference(t, in, q, s)
	q2, s2 := runSwiGLUHost(t, bin, in, 256)
	if !bytes.Equal(q, q2) || s[0] != s2[0] || s[1] != s2[1] {
		t.Error("fp8 rows depend on the block size")
	}
}
