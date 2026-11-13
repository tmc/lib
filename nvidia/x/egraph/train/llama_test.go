package train

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudadtype"
	"github.com/tmc/lib/nvidia/x/cudagradcheck"
)

// A llamaFixture runs one descriptor's kernels on fixed inputs and checks
// their outputs against float64 references. The same fixture runs under
// cudahostemu here and on the device in TestTrainNativeLlamaKernels.
type llamaFixture struct {
	name     string
	src      string // CUDA(), without Prelude
	launcher string // Launcher()
	call     string // the emulator's launch statement
	bufs     []fixtureBuf
	kernels  []fixtureKernel // device launches, in order
	check    func(out map[string][]float32) error
}

// A fixtureBuf is a kernel buffer: f32 or i32 holds its initial contents.
type fixtureBuf struct {
	name string
	f32  []float32
	i32  []int32
}

// A fixtureKernel is one device launch. Each arg is a buffer name or an
// int32 or float32 scalar.
type fixtureKernel struct {
	name        string
	grid, block [3]int
	args        []any
}

// llamaKernelMutants are one-line changes, one per behaviour of the
// kernels, that the fixture checks must reject.
var llamaKernelMutants = []struct{ name, fixture, from, to string }{
	{"rmsnorm_sum_not_mean", "rmsnorm", "rsqrtf(ss * INV_COLS + EPS)", "rsqrtf(ss + EPS)"},
	{"swiglu_no_sigmoid", "swiglu", "g / (1.0f + expf(-g))", "g"},
	{"embedding_row_by_position", "embedding", "Table[(size_t)id * COLS + i]", "Table[(size_t)r * COLS + i]"},
	{"embedding_bwd_overwrites", "embedding_bwd", "atomicAdd(&dt_row[i], dy_row[i]);", "dt_row[i] = dy_row[i];"},
	{"rope_sign", "rope", "sn *= sign;", "sn *= -sign;"},
	{"rope_position_off_by_one", "rope", "(float)r * InvFreq[d]", "(float)(r + 1) * InvFreq[d]"},
	{"gqa_head_map", "attention", "const int kh = h / GROUP;", "const int kh = h % KVH;"},
	{"attention_not_causal", "attention", "for (int u = 0; u <= i; ++u) acc", "for (int u = 0; u < rows; ++u) acc"},
	{"dq_no_softmax_term", "attention_bwd", "ds[u] = p * (dp - di) * SCALE;", "ds[u] = p * dp * SCALE;"},
	{"dkv_no_softmax_term", "attention_bwd", "dss[idx] = p * (dp - di) * SCALE;", "dss[idx] = p * dp * SCALE;"},
	{"dkv_one_group_head", "attention_bwd", "idx < GROUP * n; ++idx", "idx < n; ++idx"},
}

// mutate returns f with from replaced by to in its kernel source; from
// must occur exactly once, so a mutant cannot silently apply nowhere.
func (f llamaFixture) mutate(from, to string) (llamaFixture, error) {
	if n := strings.Count(f.src, from); n != 1 {
		return f, fmt.Errorf("mutant: %q occurs %d times in %s, want 1", from, n, f.name)
	}
	f.src = strings.Replace(f.src, from, to, 1)
	return f, nil
}

func fixtureByName(fs []llamaFixture, name string) (llamaFixture, bool) {
	for _, f := range fs {
		if f.name == name {
			return f, true
		}
	}
	return llamaFixture{}, false
}

// tol32 is the float32 tolerance for values that sum k terms, scaled by the
// largest reference magnitude.
func tol32(k int, want []float64) cudagradcheck.Tolerance {
	var m float64
	for _, w := range want {
		m = max(m, math.Abs(w))
	}
	return cudagradcheck.Accumulated(cudagradcheck.Float32Roundoff, k, m)
}

func checkAll(checks ...func() error) error {
	var errs []error
	for _, c := range checks {
		errs = append(errs, c())
	}
	return errors.Join(errs...)
}

func compareOut(name string, got []float32, want []float64, tol cudagradcheck.Tolerance) func() error {
	return func() error {
		if _, err := cudagradcheck.Compare(got, want, tol); err != nil {
			return fmt.Errorf("%s: %w", name, err)
		}
		return nil
	}
}

func f32s(v []float64) []float32 {
	out := make([]float32, len(v))
	for i, x := range v {
		out[i] = float32(x)
	}
	return out
}

func f64s(v []float32) []float64 {
	out := make([]float64, len(v))
	for i, x := range v {
		out[i] = float64(x)
	}
	return out
}

func nanBuf(n int) []float32 {
	v := make([]float32, n)
	for i := range v {
		v[i] = float32(math.NaN())
	}
	return v
}

// Shapes of the attention fixtures: grouped heads, a head dim that is not
// a power of two, and fewer rows than MaxSeq.
const (
	fixHeads, fixKVHeads, fixHeadDim, fixMaxSeq, fixRows = 4, 2, 6, 8, 7
	fixRopeBase                                          = 10000.0
)

func llamaFixtures(t testing.TB) []llamaFixture {
	t.Helper()
	rng := rand.New(rand.NewPCG(11, 12))
	rnd := func(n int, scale float64) []float64 { return f64s(f32s(randVals(rng, n, scale))) }
	must := func(s string, err error) string {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
		return s
	}
	var fs []llamaFixture

	{
		const rows, cols = 5, 40
		k := RMSNorm{Name: "fix_rmsnorm", Cols: cols, Eps: 1e-5, DType: cudadtype.F32, Threads: 32}
		x, w := rnd(rows*cols, 1), rnd(cols, 1)
		want := make([]float64, rows*cols)
		for r := range rows {
			var ss float64
			for _, v := range x[r*cols : (r+1)*cols] {
				ss += v * v
			}
			inv := 1 / math.Sqrt(ss/cols+1e-5)
			for c := range cols {
				want[r*cols+c] = x[r*cols+c] * inv * w[c]
			}
		}
		fs = append(fs, llamaFixture{
			name: "rmsnorm", src: must(k.CUDA()), launcher: must(k.Launcher()),
			call:    fmt.Sprintf("fix_rmsnorm_launch(Y, X, W, %d, 0)", rows),
			bufs:    []fixtureBuf{{name: "Y", f32: nanBuf(rows * cols)}, {name: "X", f32: f32s(x)}, {name: "W", f32: f32s(w)}},
			kernels: []fixtureKernel{{"fix_rmsnorm", [3]int{rows, 1, 1}, [3]int{32, 1, 1}, []any{"Y", "X", "W", int32(rows)}}},
			check: func(out map[string][]float32) error {
				return compareOut("Y", out["Y"], want, tol32(cols, want))()
			},
		})
	}
	{
		const rows, cols = 4, 24
		k := SwiGLU{Name: "fix_swiglu", Cols: cols, DType: cudadtype.F32, Threads: 32}
		gu := rnd(rows*2*cols, 2)
		want := make([]float64, rows*cols)
		for r := range rows {
			for c := range cols {
				g, u := gu[r*2*cols+c], gu[r*2*cols+cols+c]
				want[r*cols+c] = g / (1 + math.Exp(-g)) * u
			}
		}
		fs = append(fs, llamaFixture{
			name: "swiglu", src: must(k.CUDA()), launcher: must(k.Launcher()),
			call:    fmt.Sprintf("fix_swiglu_launch(Y, GateUp, %d, 0)", rows),
			bufs:    []fixtureBuf{{name: "Y", f32: nanBuf(rows * cols)}, {name: "GateUp", f32: f32s(gu)}},
			kernels: []fixtureKernel{{"fix_swiglu", [3]int{rows, 1, 1}, [3]int{32, 1, 1}, []any{"Y", "GateUp", int32(rows)}}},
			check: func(out map[string][]float32) error {
				return compareOut("Y", out["Y"], want, tol32(4, want))()
			},
		})
	}
	// Token 1 repeats, so the backward must accumulate; id 99 is out of
	// range: a NaN row forward, skipped backward.
	ids := []int32{3, 1, 4, 1, 5, 99}
	const vocab, ecols = 7, 20
	{
		k := Embedding{Name: "fix_embed", Cols: ecols, Threads: 32}
		table := rnd(vocab*ecols, 1)
		fs = append(fs, llamaFixture{
			name: "embedding", src: must(k.CUDA()), launcher: must(k.Launcher()),
			call:    fmt.Sprintf("fix_embed_launch(Y, Table, ids, %d, %d, 0)", len(ids), vocab),
			bufs:    []fixtureBuf{{name: "Y", f32: make([]float32, len(ids)*ecols)}, {name: "Table", f32: f32s(table)}, {name: "ids", i32: ids}},
			kernels: []fixtureKernel{{"fix_embed", [3]int{len(ids), 1, 1}, [3]int{32, 1, 1}, []any{"Y", "Table", "ids", int32(len(ids)), int32(vocab)}}},
			check: func(out map[string][]float32) error {
				y := out["Y"]
				for r, id := range ids {
					for c := range ecols {
						got := y[r*ecols+c]
						if id < 0 || id >= vocab {
							if !math.IsNaN(float64(got)) {
								return fmt.Errorf("Y[%d,%d] = %v for id %d, want NaN", r, c, got, id)
							}
							continue
						}
						if want := float32(table[int(id)*ecols+c]); got != want {
							return fmt.Errorf("Y[%d,%d] = %v, want %v", r, c, got, want)
						}
					}
				}
				return nil
			},
		})
	}
	{
		k := EmbeddingBackward{Name: "fix_embed_bwd", Cols: ecols, Threads: 32}
		dy := rnd(len(ids)*ecols, 1)
		want := make([]float64, vocab*ecols)
		for r, id := range ids {
			if id >= 0 && id < vocab {
				for c := range ecols {
					want[int(id)*ecols+c] += dy[r*ecols+c]
				}
			}
		}
		fs = append(fs, llamaFixture{
			name: "embedding_bwd", src: must(k.CUDA()), launcher: must(k.Launcher()),
			call:    fmt.Sprintf("fix_embed_bwd_launch(dTable, dY, ids, %d, %d, 0)", len(ids), vocab),
			bufs:    []fixtureBuf{{name: "dTable", f32: make([]float32, vocab*ecols)}, {name: "dY", f32: f32s(dy)}, {name: "ids", i32: ids}},
			kernels: []fixtureKernel{{"fix_embed_bwd", [3]int{len(ids), 1, 1}, [3]int{32, 1, 1}, []any{"dTable", "dY", "ids", int32(len(ids)), int32(vocab)}}},
			check: func(out map[string][]float32) error {
				return compareOut("dTable", out["dTable"], want, tol32(2, want))()
			},
		})
	}
	invFreq := make([]float32, fixHeadDim/2)
	for i := range invFreq {
		invFreq[i] = float32(math.Pow(fixRopeBase, -2*float64(i)/fixHeadDim))
	}
	pos := make([]int, fixRows)
	for i := range pos {
		pos[i] = i
	}
	for _, sign := range []float32{1, -1} {
		k := RoPE{Name: "fix_rope", Heads: fixHeads, HeadDim: fixHeadDim, Threads: 32}
		x := rnd(fixRows*fixHeads*fixHeadDim, 1)
		want := cudagradcheck.RoPE(x, pos, fixHeads, fixHeadDim, fixRopeBase)
		name := "rope"
		if sign < 0 {
			want = cudagradcheck.RoPEBackward(x, pos, fixHeads, fixHeadDim, fixRopeBase)
			name = "rope_inverse"
		}
		fs = append(fs, llamaFixture{
			name: name, src: must(k.CUDA()), launcher: must(k.Launcher()),
			call:    fmt.Sprintf("fix_rope_launch(X, InvFreq, %d, %.1ff, 0)", fixRows, sign),
			bufs:    []fixtureBuf{{name: "X", f32: f32s(x)}, {name: "InvFreq", f32: invFreq}},
			kernels: []fixtureKernel{{"fix_rope", [3]int{fixRows, 1, 1}, [3]int{32, 1, 1}, []any{"X", "InvFreq", int32(fixRows), sign}}},
			check: func(out map[string][]float32) error {
				// The angle r*InvFreq[d] rounds to float32: about 1e-6
				// at r = 7, which bounds the error.
				return compareOut("X", out["X"], want, cudagradcheck.Tolerance{Atol: 4e-6, Rtol: 4e-6})()
			},
		})
	}

	// Attention: per-head references from cudagradcheck.
	const H, KV, D, T = fixHeads, fixKVHeads, fixHeadDim, fixRows
	q, kk, v, dout := rnd(T*H*D, 1), rnd(T*KV*D, 1), rnd(T*KV*D, 1), rnd(T*H*D, 1)
	head := func(x []float64, heads, h int) []float64 {
		out := make([]float64, 0, T*D)
		for i := range T {
			out = append(out, x[(i*heads+h)*D:(i*heads+h+1)*D]...)
		}
		return out
	}
	scatter := func(dst, src []float64, heads, h int) {
		for i := range T {
			for d := range D {
				dst[(i*heads+h)*D+d] += src[i*D+d]
			}
		}
	}
	scale := 1 / math.Sqrt(D)
	wantO, wantLSE := make([]float64, T*H*D), make([]float64, T*H)
	wantDQ, wantDK, wantDV := make([]float64, T*H*D), make([]float64, T*KV*D), make([]float64, T*KV*D)
	for h := range H {
		kh := h / (H / KV)
		qh, kh_, vh, doh := head(q, H, h), head(kk, KV, kh), head(v, KV, kh), head(dout, H, h)
		o, lse := cudagradcheck.Attention(qh, kh_, vh, T, T, D, scale, cudagradcheck.Causal)
		scatter(wantO, o, H, h)
		for i := range T {
			wantLSE[i*H+h] = lse[i]
		}
		dq, dk, dv := cudagradcheck.AttentionBackward(qh, kh_, vh, doh, T, T, D, scale, cudagradcheck.Causal)
		scatter(wantDQ, dq, H, h)
		scatter(wantDK, dk, KV, kh)
		scatter(wantDV, dv, KV, kh)
	}
	attn := CausalGQAAttention{Name: "fix_attn", Heads: H, KVHeads: KV, HeadDim: D, MaxSeq: fixMaxSeq, Threads: 32}
	fs = append(fs, llamaFixture{
		name: "attention", src: must(attn.CUDA()), launcher: must(attn.Launcher()),
		call: fmt.Sprintf("fix_attn_launch(O, LSE, Q, K, V, %d, 0)", T),
		bufs: []fixtureBuf{{name: "O", f32: nanBuf(T * H * D)}, {name: "LSE", f32: nanBuf(T * H)},
			{name: "Q", f32: f32s(q)}, {name: "K", f32: f32s(kk)}, {name: "V", f32: f32s(v)}},
		kernels: []fixtureKernel{{"fix_attn", [3]int{T, H, 1}, [3]int{32, 1, 1}, []any{"O", "LSE", "Q", "K", "V", int32(T)}}},
		check: func(out map[string][]float32) error {
			return checkAll(
				compareOut("O", out["O"], wantO, tol32(T*D, wantO)),
				compareOut("LSE", out["LSE"], wantLSE, tol32(T*D, wantLSE)))
		},
	})
	// The backward reads the reference O and LSE, so it is checked on its own.
	bwd := CausalGQAAttentionBackward{Name: "fix_attn_bwd", Heads: H, KVHeads: KV, HeadDim: D, MaxSeq: fixMaxSeq, Threads: 32}
	in := []any{"Q", "K", "V", "O", "LSE", "dO", int32(T)}
	fs = append(fs, llamaFixture{
		name: "attention_bwd", src: must(bwd.CUDA()), launcher: must(bwd.Launcher()),
		call: fmt.Sprintf("fix_attn_bwd_launch(dQ, dK, dV, Q, K, V, O, LSE, dO, %d, 0)", T),
		bufs: []fixtureBuf{{name: "dQ", f32: nanBuf(T * H * D)}, {name: "dK", f32: nanBuf(T * KV * D)}, {name: "dV", f32: nanBuf(T * KV * D)},
			{name: "Q", f32: f32s(q)}, {name: "K", f32: f32s(kk)}, {name: "V", f32: f32s(v)},
			{name: "O", f32: f32s(wantO)}, {name: "LSE", f32: f32s(wantLSE)}, {name: "dO", f32: f32s(dout)}},
		kernels: []fixtureKernel{
			{"fix_attn_bwd_dq", [3]int{T, H, 1}, [3]int{32, 1, 1}, append([]any{"dQ"}, in...)},
			{"fix_attn_bwd_dkv", [3]int{T, KV, 1}, [3]int{32, 1, 1}, append([]any{"dK", "dV"}, in...)},
		},
		check: func(out map[string][]float32) error {
			k := T * D * H / KV
			return checkAll(
				compareOut("dQ", out["dQ"], wantDQ, tol32(k, wantDQ)),
				compareOut("dK", out["dK"], wantDK, tol32(k, wantDK)),
				compareOut("dV", out["dV"], wantDV, tol32(k, wantDV)))
		},
	})
	return fs
}

// runFixtureEmu runs f's launcher under cudahostemu and returns every
// float32 buffer.
func runFixtureEmu(t *testing.T, f llamaFixture) map[string][]float32 {
	t.Helper()
	var bufs []emuBuf
	for _, b := range f.bufs {
		if b.i32 != nil {
			bufs = append(bufs, emuBuf{b.name, "int", i32Bytes(b.i32)})
		} else {
			bufs = append(bufs, emuBuf{b.name, "float", f32Bytes(b.f32)})
		}
	}
	res := runEmu(t, f.src+"\n"+f.launcher, f.call, bufs...)
	out := make(map[string][]float32)
	for _, b := range f.bufs {
		if b.i32 == nil {
			out[b.name] = bytesF32(res[b.name])
		}
	}
	return out
}

func TestLlamaKernelsEmu(t *testing.T) {
	fs := llamaFixtures(t)
	for _, f := range fs {
		t.Run(f.name, func(t *testing.T) {
			if err := f.check(runFixtureEmu(t, f)); err != nil {
				t.Fatal(err)
			}
		})
	}
	for _, m := range llamaKernelMutants {
		t.Run("mutant_"+m.name, func(t *testing.T) {
			f, ok := fixtureByName(fs, m.fixture)
			if !ok {
				t.Fatalf("no fixture %s", m.fixture)
			}
			f, err := f.mutate(m.from, m.to)
			if err != nil {
				t.Fatal(err)
			}
			err = f.check(runFixtureEmu(t, f))
			if err == nil {
				t.Fatal("mutant passed the check")
			}
			t.Logf("rejected: %v", err)
		})
	}
}

func TestLlamaKernelValidation(t *testing.T) {
	for _, k := range []source{
		RMSNorm{Name: "1bad", Cols: 8},
		RMSNorm{Cols: 0},
		RMSNorm{Cols: 8, Eps: -1},
		RMSNorm{Cols: 8, DType: cudadtype.E4M3},
		SwiGLU{Cols: 0},
		SwiGLU{Cols: 8, Threads: 40},
		Embedding{Cols: 0},
		Embedding{Cols: 8, DType: cudadtype.BF16},
		EmbeddingBackward{Name: "bad name", Cols: 8},
		RoPE{Heads: 2, HeadDim: 7},
		RoPE{Heads: 0, HeadDim: 8},
		RoPE{Heads: 2, HeadDim: 8, DType: cudadtype.F16},
		CausalGQAAttention{Heads: 3, KVHeads: 2, HeadDim: 8, MaxSeq: 8},
		CausalGQAAttention{Heads: 4, KVHeads: 0, HeadDim: 8, MaxSeq: 8},
		CausalGQAAttention{Heads: 4, KVHeads: 2, HeadDim: 0, MaxSeq: 8},
		CausalGQAAttention{Heads: 4, KVHeads: 2, HeadDim: 8, MaxSeq: 0},
		CausalGQAAttention{Heads: 64, KVHeads: 1, HeadDim: 8, MaxSeq: 1024},
		CausalGQAAttention{Heads: 4, KVHeads: 2, HeadDim: 8, MaxSeq: 8, Scale: float32(math.NaN())},
		CausalGQAAttentionBackward{Heads: 4, KVHeads: 2, HeadDim: 8, MaxSeq: 8, DType: cudadtype.BF16},
	} {
		if _, err := k.CUDA(); err == nil {
			t.Errorf("%T %+v: CUDA: no error", k, k)
		}
		if _, err := k.Launcher(); err == nil {
			t.Errorf("%T %+v: Launcher: no error", k, k)
		}
	}
}

// TestLlamaKernelsBF16 runs the two forwards that take every dtype their
// backward does in bfloat16.
func TestLlamaKernelsBF16(t *testing.T) {
	const rows, cols = 3, 64
	rng := rand.New(rand.NewPCG(5, 6))
	x := quantizeSlice(cudadtype.BF16, randVals(rng, rows*2*cols, 1))
	w := quantizeSlice(cudadtype.BF16, randVals(rng, cols, 1))
	for _, tc := range []struct {
		name string
		k    source
		call string
		bufs []emuBuf
		want func() []float64
	}{
		{"rmsnorm", RMSNorm{Name: "bf_rms", Cols: cols, Threads: 32}, fmt.Sprintf("bf_rms_launch(Y, X, W, %d, 0)", rows),
			[]emuBuf{{"Y", "__nv_bfloat16", poison(2 * rows * cols)}, {"X", "__nv_bfloat16", bf16Bytes(x[:rows*cols])}, {"W", "__nv_bfloat16", bf16Bytes(w)}},
			func() []float64 {
				out := make([]float64, rows*cols)
				for r := range rows {
					var ss float64
					for _, v := range x[r*cols : (r+1)*cols] {
						ss += v * v
					}
					for c := range cols {
						out[r*cols+c] = x[r*cols+c] / math.Sqrt(ss/cols+1e-5) * w[c]
					}
				}
				return out
			}},
		{"swiglu", SwiGLU{Name: "bf_swiglu", Cols: cols, Threads: 32}, fmt.Sprintf("bf_swiglu_launch(Y, GateUp, %d, 0)", rows),
			[]emuBuf{{"Y", "__nv_bfloat16", poison(2 * rows * cols)}, {"GateUp", "__nv_bfloat16", bf16Bytes(x)}},
			func() []float64 {
				out := make([]float64, rows*cols)
				for r := range rows {
					for c := range cols {
						g := x[r*2*cols+c]
						out[r*cols+c] = g / (1 + math.Exp(-g)) * x[r*2*cols+cols+c]
					}
				}
				return out
			}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			src, err := emit(tc.k)
			if err != nil {
				t.Fatal(err)
			}
			res := runEmu(t, strings.TrimPrefix(src, Prelude), tc.call, tc.bufs...)
			got := decodeBwdBuf(cudadtype.BF16, res["Y"])
			if _, err := cudagradcheck.Compare(f32s(got), tc.want(), gradTol(cudadtype.BF16)); err != nil {
				t.Fatal(err)
			}
		})
	}
}

func bf16Bytes(v []float64) []byte {
	_, b := encodeBwdBuf(cudadtype.BF16, v)
	return b
}
