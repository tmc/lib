package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/nvidia/x/host/eval"
)

// forwardDigest runs Forward over tokens from position 0 on synthetic
// weights and hashes the bits of every step's logits.
func forwardDigest(cfg *ModelConfig, tokens []int32) string {
	w := GenerateDeterministicWeights(cfg)
	kv := NewKVCacheState(cfg.NumHiddenLayers, cfg.MaxSeqLen, cfg.NumKeyValueHeads*cfg.HeadDim())
	h := sha256.New()
	for pos, tok := range tokens {
		for _, v := range Forward(w, cfg, kv, tok, pos) {
			h.Write(binary.LittleEndian.AppendUint32(nil, math.Float32bits(v)))
		}
	}
	return fmt.Sprintf("%x", h.Sum(nil))
}

// llamaShapes are configurations whose query width is the hidden width, as
// in every Llama the engine served before Qwen3. Their digests were taken
// from Forward before head_dim, QK-norm and tied embeddings became facts,
// and retaken when RopeInvFreq began rounding like transformers (package
// rope); the reference must reproduce them bit for bit.
var llamaShapes = []struct {
	name   string
	cfg    func() ModelConfig
	digest string
}{
	{"default", DefaultModelConfig, "7aa3be2daa72da3432a785534ca99001d6c39cc6031c91bca84d9ff876e2f5e2"},
	{"explicit head_dim", func() ModelConfig {
		c := DefaultModelConfig()
		c.HiddenSize, c.NumAttentionHeads, c.NumKeyValueHeads, c.ExplicitHeadDim = 128, 8, 2, 16
		return c
	}, "e58f79a723e3bb134dfd0285e6046b270078a3e2479de1ab09e170b33067eab2"},
}

func TestForwardLlamaShapesUnchanged(t *testing.T) {
	for _, tt := range llamaShapes {
		t.Run(tt.name, func(t *testing.T) {
			cfg := tt.cfg()
			if got := forwardDigest(&cfg, []int32{1, 7, 42, 3, 200}); got != tt.digest {
				t.Errorf("logits digest %s, want %s", got, tt.digest)
			}
		})
	}
}

// TestQwen3HFLogits runs the host reference Forward on a Qwen3-0.6B
// checkpoint, the directory in LLAMA_INFER_QWEN3_DIR, and compares its
// logits with float32 eager Transformers on the same checkpoint
// (testdata/qwen3_0.6b_hf_logits.json, from qwen3_0.6b_hf_logits.py). It is
// the oracle for QK-norm placement and the query width: neither is visible
// in synthetic weights' logits alone.
func TestQwen3HFLogits(t *testing.T) {
	dir := os.Getenv("LLAMA_INFER_QWEN3_DIR")
	if dir == "" {
		t.Skip("LLAMA_INFER_QWEN3_DIR is not set")
	}
	f, err := os.Open("testdata/qwen3_0.6b_hf_logits.json")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	golden, err := eval.ReadHFLogits(f)
	if err != nil {
		t.Fatal(err)
	}
	w, cfg, err := LoadModel(dir)
	if err != nil {
		t.Fatal(err)
	}
	if !cfg.QKNorm || cfg.QDim() == cfg.HiddenSize {
		t.Fatalf("%s: qk_norm %v, q width %d, hidden %d; want a Qwen3-0.6B checkpoint", dir, cfg.QKNorm, cfg.QDim(), cfg.HiddenSize)
	}
	kv := NewKVCacheState(cfg.NumHiddenLayers, len(golden.Tokens), cfg.NumKeyValueHeads*cfg.HeadDim())
	const tol = 2e-3 // float32 against float32, different summation orders
	var worst float64
	for _, step := range golden.Steps {
		logits := Forward(w, cfg, kv, golden.Tokens[step.Pos], step.Pos)
		if got := sampleArgmax(logits); got != step.Argmax {
			t.Errorf("position %d: argmax %d, want %d", step.Pos, got, step.Argmax)
		}
		for i, want := range step.Logits {
			d := math.Abs(float64(logits[i] - want))
			worst = max(worst, d)
			if d > tol*(1+math.Abs(float64(want))) {
				t.Errorf("position %d token %d: logit %g, want %g", step.Pos, i, logits[i], want)
			}
		}
	}
	t.Logf("%d positions, max |logit - hf| = %.3g", len(golden.Steps), worst)
}

// qwen3Tiny has Qwen3's facts at a size a test can write: a query width
// (2 heads of 4) twice the hidden size, QK-norm, tied embeddings, and no
// projection bias.
func qwen3Tiny() ModelConfig {
	f := false
	return ModelConfig{
		ModelType: "qwen3", HiddenSize: 4, IntermediateSize: 8, NumHiddenLayers: 2,
		NumAttentionHeads: 2, NumKeyValueHeads: 1, ExplicitHeadDim: 4, VocabSize: 16,
		RmsNormEps: 1e-6, RopeTheta: 1e6, MaxSeqLen: 8, TieWordEmbeddings: true,
		AttentionBias: &f, QKNorm: true,
	}
}

// The checkpoint, not config.json, says the model has QK-norm. Both the
// host reference loader and the retained loader load and audit it.
func TestLoadQKNormCheckpoint(t *testing.T) {
	model := qwen3Tiny()
	dir := writeTestCheckpoint(t, "BF16", model)
	w, cfg, err := LoadModel(dir)
	if err != nil {
		t.Fatal(err)
	}
	if !cfg.QKNorm || cfg.QDim() != 8 {
		t.Fatalf("qk_norm %v, q width %d; want true, 8", cfg.QKNorm, cfg.QDim())
	}
	if l := w.Layers[1]; len(l.QNorm) != 4 || len(l.KNorm) != 4 {
		t.Fatalf("layer 1 q_norm %d, k_norm %d entries; want 4", len(l.QNorm), len(l.KNorm))
	}
	if &w.LMHead[0] != &w.EmbedTokens[0] {
		t.Fatal("tied output head is not the embedding table")
	}
	if s := GenerateDeterministicWeights(cfg); &s.LMHead[0] != &s.EmbedTokens[0] {
		t.Fatal("tied synthetic output head is not the embedding table")
	}
	kv := NewKVCacheState(cfg.NumHiddenLayers, cfg.MaxSeqLen, cfg.NumKeyValueHeads*cfg.HeadDim())
	for pos, tok := range []int32{3, 1, 9} {
		for i, v := range Forward(w, cfg, kv, tok, pos) {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("position %d logit %d = %g", pos, i, v)
			}
		}
	}
	retained, rCfg, err := LoadRetainedModel(dir)
	if err != nil {
		t.Fatalf("LoadRetainedModel: %v", err)
	}
	if !rCfg.QKNorm {
		t.Fatal("LoadRetainedModel: QKNorm = false, want true")
	}
	if l := retained.Layers[1]; l.QNorm == nil || l.KNorm == nil || l.QNorm.Elems() != 4 || l.KNorm.Elems() != 4 {
		t.Fatalf("retained layer 1 q_norm/k_norm = %v/%v, want 4 elements", l.QNorm, l.KNorm)
	}
}

// QK-norm makes attention independent of the scale of the query and key
// projections, since each head is RMS-normalized before RoPE. Scaling W_Q
// and W_K leaves the logits unchanged with QK-norm and changes them
// without it.
func TestForwardQKNormScaleInvariant(t *testing.T) {
	for _, qkNorm := range []bool{true, false} {
		t.Run(fmt.Sprint("qk_norm=", qkNorm), func(t *testing.T) {
			cfg := qwen3Tiny()
			cfg.HiddenSize, cfg.NumAttentionHeads, cfg.NumKeyValueHeads, cfg.ExplicitHeadDim = 16, 4, 2, 8
			cfg.VocabSize, cfg.IntermediateSize, cfg.QKNorm = 32, 32, qkNorm
			run := func(scale float32) []float32 {
				w := GenerateDeterministicWeights(&cfg)
				for i := range w.Layers {
					for _, m := range [][]float32{w.Layers[i].WQ, w.Layers[i].WK} {
						for j := range m {
							m[j] *= scale
						}
					}
				}
				kv := NewKVCacheState(cfg.NumHiddenLayers, cfg.MaxSeqLen, cfg.NumKeyValueHeads*cfg.HeadDim())
				var logits []float32
				for pos, tok := range []int32{3, 1, 9, 30} {
					logits = Forward(w, &cfg, kv, tok, pos)
				}
				return logits
			}
			base, scaled := run(1), run(40)
			var worst float64
			for i := range base {
				worst = max(worst, math.Abs(float64(base[i]-scaled[i])))
			}
			if qkNorm && worst > 1e-4 {
				t.Errorf("scaling W_Q and W_K moved logits by %g with qk_norm", worst)
			}
			if !qkNorm && worst < 1e-3 {
				t.Errorf("scaling W_Q and W_K moved logits by only %g without qk_norm; the test cannot see QK-norm", worst)
			}
		})
	}
}

// An untied checkpoint's output head is its lm_head, never the embedding.
func TestLoadUntiedCheckpoint(t *testing.T) {
	model := qwen3Tiny()
	model.TieWordEmbeddings = false
	w, _, err := LoadModel(writeTestCheckpoint(t, "F32", model))
	if err != nil {
		t.Fatal(err)
	}
	if &w.LMHead[0] == &w.EmbedTokens[0] {
		t.Fatal("untied output head is the embedding table")
	}
	if len(w.LMHead) != model.VocabSize*model.HiddenSize {
		t.Fatalf("lm_head has %d entries, want %d", len(w.LMHead), model.VocabSize*model.HiddenSize)
	}
}

const serveQKNormHostPrelude = `#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

#define __device__
#define __forceinline__ inline
#define __global__
#define __restrict__ __restrict
#define WARP 32
#define FULL 0xffffffffu
#define MEGA_WARP 32
#define MEGA_FULL 0xffffffffu
#define SERVE_IKET_BEGIN(id)
#define SERVE_IKET_END()
#define SERVE_IKET_SUB_BEGIN(id)
#define SERVE_IKET_SUB_END()
#define SERVE_IKET_SUB_PAYLOAD(id, val)
#define SERVE_PDL_WAIT()
#define SERVE_PDL_LAUNCH_DEPENDENTS()
#define SERVE_PDL_PREFETCH(p)
#define SERVE_RESTRICT __restrict__
#define SERVE_LDG(p) (*(p))

typedef unsigned short bf16;
typedef unsigned short mega_bf16;

struct dim3 { unsigned x, y, z; };
static thread_local dim3 threadIdx;
static dim3 blockIdx, blockDim;

static inline unsigned __float_as_uint(float f) { unsigned u; memcpy(&u, &f, 4); return u; }
static inline float __uint_as_float(unsigned u) { float f; memcpy(&f, &u, 4); return f; }
static inline float rsqrtf(float x) { return 1.0f / sqrtf(x); }
static inline float __fmul_rn(float a, float b) { return a * b; }
static inline float __fadd_rn(float a, float b) { return a + b; }
static inline void sincospif(float a, float* s, float* c) {
    double rad = (double)a * 3.14159265358979323846;
    *s = (float)sin(rad);
    *c = (float)cos(rad);
}
#if defined(__APPLE__)
static inline void sincosf(float a, float* s, float* c) {
    *s = sinf(a);
    *c = cosf(a);
}
#endif

struct warp_barrier {
    std::mutex mu;
    std::condition_variable cv;
    unsigned n = 32, waiting = 0, gen = 0;
    void wait() {
        std::unique_lock<std::mutex> l(mu);
        unsigned g = gen;
        if (++waiting == n) { waiting = 0; gen++; cv.notify_all(); return; }
        cv.wait(l, [&] { return gen != g; });
    }
};
static warp_barrier wbar;
static float wlanes[32];

static inline float __shfl_xor_sync(unsigned, float v, int mask) {
    unsigned lane = threadIdx.x % 32;
    wlanes[lane] = v;
    wbar.wait();
    float out = wlanes[lane ^ mask];
    wbar.wait();
    return out;
}
`

const serveQKNormHostMain = `
template <typename T> static void readAll(T* p, size_t n) {
    if (fread(p, sizeof(T), n, stdin) != n) { fprintf(stderr, "short input\n"); exit(2); }
}

int main() {
    int32_t hdr[7];
    readAll(hdr, 7);
    int mode = hdr[0], rows = hdr[1], q_heads = hdr[2], kv_heads = hdr[3], head_dim = hdr[4], max_seq = hdr[5], has_norm = hdr[6];
    float eps = 1e-6f;
    readAll(&eps, 1);
    int qkv_dim = (q_heads + 2 * kv_heads) * head_dim;
    int kv_dim = kv_heads * head_dim;
    std::vector<float> qkv((size_t)rows * qkv_dim), inv_freq(head_dim / 2);
    std::vector<int32_t> slots(rows), pos(rows);
    std::vector<bf16> q_norm(head_dim), k_norm(head_dim);
    std::vector<bf16> k_cache((size_t)rows * max_seq * kv_dim, 0), v_cache((size_t)rows * max_seq * kv_dim, 0);
    readAll(qkv.data(), qkv.size());
    readAll(inv_freq.data(), inv_freq.size());
    readAll(slots.data(), slots.size());
    readAll(pos.data(), pos.size());
    readAll(q_norm.data(), q_norm.size());
    readAll(k_norm.data(), k_norm.size());

    const bf16* qn = has_norm ? q_norm.data() : nullptr;
    const bf16* kn = has_norm ? k_norm.data() : nullptr;
    blockDim = dim3{32, 1, 1};
    for (int r = 0; r < rows; r++) {
        blockIdx = dim3{(unsigned)r, 0, 0};
        std::vector<std::thread> ts;
        for (int t = 0; t < 32; t++) {
            ts.emplace_back([&, r, t] {
                threadIdx = dim3{(unsigned)t, 0, 0};
                if (mode == 0) {
                    ServeRoPEStore(qkv.data(), inv_freq.data(), (const int*)slots.data(), (const int*)pos.data(),
                        nullptr, nullptr, qn, kn, nullptr, eps, k_cache.data(), v_cache.data(),
                        q_heads, kv_heads, head_dim, max_seq, 0, 1);
                } else if (slots[r] >= 0) {
                    long long base = ((long long)slots[r] * max_seq + pos[r]) * kv_dim;
                    serve_mega_rope_kv(qkv.data() + (long long)r * qkv_dim, inv_freq.data(), qn, kn, nullptr, eps,
                        k_cache.data() + base, v_cache.data() + base, pos[r], q_heads, kv_heads, head_dim);
                }
            });
        }
        for (auto& th : ts) th.join();
    }
    fwrite(qkv.data(), sizeof(float), qkv.size(), stdout);
    fwrite(k_cache.data(), sizeof(bf16), k_cache.size(), stdout);
    fwrite(v_cache.data(), sizeof(bf16), v_cache.size(), stdout);
    return 0;
}
`

func buildServeQKNormHost(t *testing.T) string {
	t.Helper()
	cxx, err := exec.LookPath("clang++")
	if err != nil {
		cxx, err = exec.LookPath("g++")
	}
	if err != nil {
		t.Skip("no C++ compiler; host run of ServeRoPEStore skipped")
	}
	serveCU, err := os.ReadFile("serve.cu")
	if err != nil {
		t.Fatal(err)
	}
	megaSrc, err := os.ReadFile("megakernel_decode_source.go")
	if err != nil {
		t.Fatal(err)
	}
	var b strings.Builder
	b.WriteString(serveQKNormHostPrelude)
	for _, sig := range []string{
		"__device__ __forceinline__ float bf(",
		"__device__ __forceinline__ bf16 tobf(",
		"__device__ __forceinline__ float rope_turns(",
		"__device__ __forceinline__ void sincos_2pi(",
		"__device__ __forceinline__ float warp_sum(",
		`extern "C" __global__ void ServeRoPEStore(`,
	} {
		fn, err := cutCUDAFunc(string(serveCU), sig)
		if err != nil {
			t.Fatal(err)
		}
		b.WriteString(fn)
		b.WriteString("\n\n")
	}
	for _, sig := range []string{
		"__device__ __forceinline__ float mega_bf(",
		"__device__ __forceinline__ mega_bf16 mega_tobf(",
		"__device__ __forceinline__ float mega_warp_sum(",
		"__device__ __forceinline__ void serve_mega_rope_kv(",
	} {
		fn, err := cutCUDAFunc(string(megaSrc), sig)
		if err != nil {
			t.Fatal(err)
		}
		b.WriteString(fn)
		b.WriteString("\n\n")
	}
	b.WriteString(serveQKNormHostMain)
	dir := t.TempDir()
	cc := filepath.Join(dir, "qknorm_rope.cc")
	if err := os.WriteFile(cc, []byte(b.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	bin := filepath.Join(dir, "qknorm_rope")
	if out, err := exec.Command(cxx, "-std=c++17", "-O1", "-pthread", "-o", bin, cc).CombinedOutput(); err != nil {
		t.Fatalf("compile ServeRoPEStore/serve_mega_rope_kv for host: %v\n%s", err, out)
	}
	return bin
}

// TestServeQKNormRoPEHostParity compiles ServeRoPEStore (from serve.cu) and
// serve_mega_rope_kv (from megakernel_decode_cuda.go) on the host and checks
// their per-head RMSNorm + half-split RoPE + KV cache writes against the CPU
// reference (headRMSNorm + applyRoPE) at HeadDim=128 and HeadDim=64, plus
// mutant checks when QNorm/KNorm are omitted or zeroed.
func TestServeQKNormRoPEHostParity(t *testing.T) {
	bin := buildServeQKNormHost(t)
	for _, headDim := range []int{128, 64} {
		t.Run(fmt.Sprintf("head_dim=%d", headDim), func(t *testing.T) {
			const (
				rows    = 4
				qHeads  = 16
				kvHeads = 8
				maxSeq  = 32
				eps     = float32(1e-6)
				theta   = 1000000.0
			)
			qDim := qHeads * headDim
			kvDim := kvHeads * headDim
			qkvDim := qDim + 2*kvDim
			qkvIn := make([]float32, rows*qkvDim)
			for i := range qkvIn {
				qkvIn[i] = float32(math.Sin(float64(i*13+7))) * 2.5
			}
			invFreq := make([]float32, headDim/2)
			for i := range invFreq {
				invFreq[i] = float32(1.0 / math.Pow(theta, float64(2*i)/float64(headDim)))
			}
			slots := []int32{0, 1, -1, 2}
			pos := []int32{0, 7, 3, 31}
			qNormBF16 := make([]uint16, headDim)
			kNormBF16 := make([]uint16, headDim)
			qNormF32 := make([]float32, headDim)
			kNormF32 := make([]float32, headDim)
			for i := 0; i < headDim; i++ {
				qf := 0.5 + 1.25*float32(math.Cos(float64(i*5+1)))
				kf := 0.6 + 1.15*float32(math.Sin(float64(i*11+3)))
				qNormBF16[i] = float32ToBfloat16(qf)
				kNormBF16[i] = float32ToBfloat16(kf)
				qNormF32[i] = bfloat16ToFloat32(qNormBF16[i])
				kNormF32[i] = bfloat16ToFloat32(kNormBF16[i])
			}

			// Compute CPU reference using headRMSNorm + applyRoPE.
			wantQKV := append([]float32(nil), qkvIn...)
			wantKCache := make([]uint16, rows*maxSeq*kvDim)
			wantVCache := make([]uint16, rows*maxSeq*kvDim)
			for r := 0; r < rows; r++ {
				if slots[r] < 0 {
					continue
				}
				row := wantQKV[r*qkvDim : (r+1)*qkvDim]
				q := row[:qDim]
				k := append([]float32(nil), row[qDim:qDim+kvDim]...)
				v := row[qDim+kvDim:]
				headRMSNorm(q, qHeads, headDim, qNormF32, eps)
				headRMSNorm(k, kvHeads, headDim, kNormF32, eps)
				applyRoPE(q, int(pos[r]), qHeads, headDim, invFreq)
				applyRoPE(k, int(pos[r]), kvHeads, headDim, invFreq)
				base := (int(slots[r])*maxSeq + int(pos[r])) * kvDim
				for i := 0; i < kvDim; i++ {
					wantKCache[base+i] = float32ToBfloat16(k[i])
					wantVCache[base+i] = float32ToBfloat16(v[i])
				}
			}

			runKernel := func(mode int32, hasNorm int32, qn, kn []uint16) ([]float32, []uint16, []uint16) {
				var stdin bytes.Buffer
				hdr := []int32{mode, rows, qHeads, kvHeads, int32(headDim), maxSeq, hasNorm}
				for _, v := range []any{hdr, eps, qkvIn, invFreq, slots, pos, qn, kn} {
					if err := binary.Write(&stdin, binary.LittleEndian, v); err != nil {
						t.Fatal(err)
					}
				}
				cmd := exec.Command(bin)
				cmd.Stdin = &stdin
				out, err := cmd.Output()
				if err != nil {
					t.Fatalf("run kernel mode=%d: %v", mode, err)
				}
				gotQKV := make([]float32, len(qkvIn))
				gotK := make([]uint16, len(wantKCache))
				gotV := make([]uint16, len(wantVCache))
				rd := bytes.NewReader(out)
				for _, dst := range []any{gotQKV, gotK, gotV} {
					if err := binary.Read(rd, binary.LittleEndian, dst); err != nil {
						t.Fatal(err)
					}
				}
				return gotQKV, gotK, gotV
			}

			for _, tc := range []struct {
				name string
				mode int32
			}{
				{"ServeRoPEStore", 0},
				{"serve_mega_rope_kv", 1},
			} {
				gotQKV, gotK, gotV := runKernel(tc.mode, 1, qNormBF16, kNormBF16)
				for r := 0; r < rows; r++ {
					if slots[r] < 0 {
						continue
					}
					for i := 0; i < qDim; i++ {
						got := gotQKV[r*qkvDim+i]
						want := wantQKV[r*qkvDim+i]
						if diff := math.Abs(float64(got - want)); diff > 2e-5 {
							t.Fatalf("%s row %d q[%d] = %g, want %g (diff %g)", tc.name, r, i, got, want, diff)
						}
					}
					base := (int(slots[r])*maxSeq + int(pos[r])) * kvDim
					for i := 0; i < kvDim; i++ {
						gotKF := bfloat16ToFloat32(gotK[base+i])
						wantKF := bfloat16ToFloat32(wantKCache[base+i])
						if diff := math.Abs(float64(gotKF - wantKF)); diff > 2e-2 {
							t.Fatalf("%s row %d k_cache[%d] = %g, want %g", tc.name, r, i, gotKF, wantKF)
						}
						if gotV[base+i] != wantVCache[base+i] {
							t.Fatalf("%s row %d v_cache[%d] = %#x, want %#x", tc.name, r, i, gotV[base+i], wantVCache[base+i])
						}
					}
				}

				// Mutant 1: omitting q_norm/k_norm (nullptr) must change Q and K.
				noNormQKV, noNormK, _ := runKernel(tc.mode, 0, qNormBF16, kNormBF16)
				var qDiff, kDiff float64
				for i := 0; i < qDim; i++ {
					qDiff = max(qDiff, math.Abs(float64(gotQKV[i]-noNormQKV[i])))
				}
				for i := 0; i < kvDim; i++ {
					kDiff = max(kDiff, math.Abs(float64(bfloat16ToFloat32(gotK[i])-bfloat16ToFloat32(noNormK[i]))))
				}
				if qDiff < 1e-2 || kDiff < 1e-2 {
					t.Fatalf("%s omitting q_norm/k_norm moved Q by %g, K by %g; want > 1e-2", tc.name, qDiff, kDiff)
				}

				// Mutant 2: zeroing q_norm/k_norm must zero rotated Q and K.
				zeroNorm := make([]uint16, headDim)
				zeroQKV, zeroK, _ := runKernel(tc.mode, 1, zeroNorm, zeroNorm)
				for i := 0; i < qDim; i++ {
					if zeroQKV[i] != 0 {
						t.Fatalf("%s zero q_norm left q[%d] = %g, want 0", tc.name, i, zeroQKV[i])
					}
				}
				for i := 0; i < kvDim; i++ {
					if bfloat16ToFloat32(zeroK[i]) != 0 {
						t.Fatalf("%s zero k_norm left k_cache[%d] = %g, want 0", tc.name, i, bfloat16ToFloat32(zeroK[i]))
					}
				}
			}
		})
	}
}

// TestQKNormMutantChangesLogitsAndTokens verifies on synthetic Qwen3 fixtures
// with HeadDim=128 and HeadDim=64 that omitting QKNorm or zeroing QNorm/KNorm
// changes both the output logits and the greedy decoded token trajectory.
func TestQKNormMutantChangesLogitsAndTokens(t *testing.T) {
	for _, headDim := range []int{128, 64} {
		t.Run(fmt.Sprintf("head_dim=%d", headDim), func(t *testing.T) {
			f := false
			cfg := ModelConfig{
				ModelType:         "qwen3",
				HiddenSize:        64,
				IntermediateSize:  128,
				NumHiddenLayers:   2,
				NumAttentionHeads: 4,
				NumKeyValueHeads:  2,
				ExplicitHeadDim:   headDim,
				VocabSize:         48,
				RmsNormEps:        1e-6,
				RopeTheta:         1e6,
				MaxSeqLen:         16,
				TieWordEmbeddings: true,
				AttentionBias:     &f,
				QKNorm:            true,
			}
			makeWeights := func() *ModelWeights {
				w := GenerateDeterministicWeights(&cfg)
				for l := range w.Layers {
					for i := 0; i < headDim; i++ {
						w.Layers[l].QNorm[i] = 1.0 + 6.0*float32(i%3)
						w.Layers[l].KNorm[i] = 1.0 + 6.0*float32((i+1)%3)
					}
					for i := range w.Layers[l].WV {
						w.Layers[l].WV[i] *= 20.0
					}
					for i := range w.Layers[l].WO {
						w.Layers[l].WO[i] *= 20.0
					}
				}
				return w
			}
			prompt := []int32{3, 11, 27, 41}
			runSeq := func(c ModelConfig, w *ModelWeights) ([]int32, []float32) {
				kv := NewKVCacheState(c.NumHiddenLayers, c.MaxSeqLen, c.NumKeyValueHeads*c.HeadDim())
				var logits []float32
				for pos, tok := range prompt {
					logits = Forward(w, &c, kv, tok, pos)
				}
				tok := sampleArgmax(logits)
				tokens := make([]int32, 4)
				for i := range tokens {
					tokens[i] = tok
					logits = Forward(w, &c, kv, tok, len(prompt)+i)
					tok = sampleArgmax(logits)
				}
				return tokens, logits
			}

			baseTokens, baseLogits := runSeq(cfg, makeWeights())

			noNormCfg := cfg
			noNormCfg.QKNorm = false
			noNormTokens, noNormLogits := runSeq(noNormCfg, makeWeights())

			zeroW := makeWeights()
			for l := range zeroW.Layers {
				clear(zeroW.Layers[l].QNorm)
				clear(zeroW.Layers[l].KNorm)
			}
			zeroTokens, zeroLogits := runSeq(cfg, zeroW)

			maxDiff := func(a, b []float32) float64 {
				var d float64
				for i := range a {
					d = max(d, math.Abs(float64(a[i]-b[i])))
				}
				return d
			}
			if d := maxDiff(baseLogits, noNormLogits); d < 1e-3 {
				t.Errorf("omitting QKNorm changed logits by only %g", d)
			}
			if d := maxDiff(baseLogits, zeroLogits); d < 1e-3 {
				t.Errorf("zeroing QNorm/KNorm changed logits by only %g", d)
			}
			sameNoNorm, sameZero := true, true
			for i := range baseTokens {
				if baseTokens[i] != noNormTokens[i] {
					sameNoNorm = false
				}
				if baseTokens[i] != zeroTokens[i] {
					sameZero = false
				}
			}
			if sameNoNorm {
				t.Errorf("omitting QKNorm left greedy token trajectory unchanged: %v", baseTokens)
			}
			if sameZero {
				t.Errorf("zeroing QNorm/KNorm left greedy token trajectory unchanged: %v", baseTokens)
			}
		})
	}
}

func TestLoadModelConfigAddBOSToken(t *testing.T) {
	const baseConfig = `{
		"model_type": "qwen3",
		"hidden_size": 64,
		"intermediate_size": 128,
		"num_hidden_layers": 2,
		"num_attention_heads": 4,
		"num_key_value_heads": 2,
		"head_dim": 16,
		"vocab_size": 256,
		"rms_norm_eps": 1e-6,
		"rope_theta": 1000000,
		"bos_token_id": 151643,
		"eos_token_id": 151645
	}`
	tests := []struct {
		name      string
		tokConfig string
		wantBOS   int32
	}{
		{"absent tokenizer_config", "", 151643},
		{"add_bos_token false", `{"add_bos_token": false}`, 0},
		{"add_bos_token true", `{"add_bos_token": true}`, 151643},
		{"add_bos_token null", `{"add_bos_token": null}`, 151643},
		{"add_bos_token omitted", `{"bos_token": "<|begin_of_text|>"}`, 151643},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dir := t.TempDir()
			if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(baseConfig), 0600); err != nil {
				t.Fatal(err)
			}
			if tt.tokConfig != "" {
				if err := os.WriteFile(filepath.Join(dir, "tokenizer_config.json"), []byte(tt.tokConfig), 0600); err != nil {
					t.Fatal(err)
				}
			}
			cfg, err := LoadModelConfig(dir)
			if err != nil {
				t.Fatalf("LoadModelConfig: %v", err)
			}
			if cfg.BOSTokenID != tt.wantBOS {
				t.Fatalf("BOSTokenID = %d, want %d", cfg.BOSTokenID, tt.wantBOS)
			}
			// Verify prefillTokens honors the resolved BOSTokenID.
			tokens, err := prefillTokens(Config{BOSTokenID: cfg.BOSTokenID}, NewByteTokenizer(), &continuousbatch.State{Prompt: "hi"})
			if err != nil {
				t.Fatalf("prefillTokens: %v", err)
			}
			wantFirst := int32('h')
			wantLen := 2
			if tt.wantBOS != 0 {
				wantFirst = tt.wantBOS
				wantLen = 3
			}
			if len(tokens) != wantLen || tokens[0] != wantFirst {
				t.Fatalf("prefillTokens = %v, want len=%d first=%d", tokens, wantLen, wantFirst)
			}
		})
	}
}
