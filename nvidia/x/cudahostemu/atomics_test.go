package cudahostemu_test

import (
	"fmt"
	"math"
	"regexp"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudahostemu"
)

// TestAtomicsSequentiallyConsistent runs the store-buffering litmus test:
// two threads each store 1 to their own word with atomicExch and then read
// the other's with atomicAdd(p, 0). In a sequentially consistent execution
// one store precedes both reads, so the two threads never both read 0;
// every weaker model, starting with a store buffer, allows it. The emulator
// takes one lock around every atomic, so the outcome must never appear.
// That is stronger than what a device promises, so a kernel that is correct
// only under this ordering passes here and may fail on a GPU.
//
// The two threads meet at the start of each round by spinning on a pair of
// progress counters, so that both are in the round when the stores and
// reads happen. Without that they rarely overlap, since one thread runs
// many rounds while the other is descheduled, and no model could fail.
func TestAtomicsSequentiallyConsistent(t *testing.T) {
	const src = `
__global__ void sb(unsigned int* x, unsigned int* y, unsigned int* r, unsigned int* at, int rounds) {
    const int me = threadIdx.x;
    unsigned int* mine = me ? y : x;
    unsigned int* theirs = me ? x : y;
    for (int k = 0; k < rounds; ++k) {
        const int slot = blockIdx.x * rounds + k;
        atomicAdd(&at[2 * blockIdx.x + me], 1u);
        while (atomicAdd(&at[2 * blockIdx.x + 1 - me], 0u) <= (unsigned int)k) __nanosleep(1000);
        atomicExch(&mine[slot], 1u);
        r[2 * slot + me] = atomicAdd(&theirs[slot], 0u);
    }
}`
	const blocks, rounds = 2, 500
	n := blocks * rounds
	out, err := emu(t, cudahostemu.Program{
		Source: src,
		Launch: fmt.Sprintf("eg_emu_launch(dim3(%d), dim3(2), 0, sb, x, y, r, at, %d)", blocks, rounds),
		Buffers: []cudahostemu.Buffer{
			{Name: "x", CType: "unsigned int", Data: make([]byte, 4*n)},
			{Name: "y", CType: "unsigned int", Data: make([]byte, 4*n)},
			{Name: "r", CType: "unsigned int", Data: cudahostemu.Poison(8 * n)},
			{Name: "at", CType: "unsigned int", Data: make([]byte, 8*blocks)},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	r := words(out["r"])
	var seen [2][2]int
	for i := range n {
		a, b := r[2*i], r[2*i+1]
		if a > 1 || b > 1 {
			t.Fatalf("round %d read (%d, %d), want 0 or 1", i, a, b)
		}
		seen[a][b]++
	}
	t.Logf("outcomes over %d rounds: (0,1) %d, (1,0) %d, (1,1) %d, (0,0) %d", n, seen[0][1], seen[1][0], seen[1][1], seen[0][0])
	if seen[0][0] != 0 {
		t.Errorf("%d of %d rounds had both threads read 0: atomics are not sequentially consistent", seen[0][0], n)
	}
}

// TestAtomicReadModifyWrite checks that each atomic is one indivisible
// read-modify-write when every thread of a grid runs at once: no update is
// lost and the old values returned are consistent with one total order.
func TestAtomicReadModifyWrite(t *testing.T) {
	const src = `
__global__ void rmw(unsigned int* w, unsigned int* old, float* sum, int* lo, int* hi) {
    const unsigned int n = gridDim.x * blockDim.x, id = blockIdx.x * blockDim.x + threadIdx.x;
    old[id] = atomicAdd(&w[0], 1u);
    old[n + id] = atomicExch(&w[1], id + 1u);
    old[2 * n + id] = atomicCAS(&w[2], 0u, id + 1u) == 0u;
    atomicAdd(sum, 1.0f);
    atomicMin(lo, (int)id - 7);
    atomicMax(hi, (int)id - 7);
}`
	const blocks, threads = 4, 64
	const n = blocks * threads
	out, err := emu(t, cudahostemu.Program{
		Source:   src,
		Schedule: cudahostemu.Schedule{Concurrent: true, Points: true, Seed: 1},
		Launch:   fmt.Sprintf("eg_emu_launch(dim3(%d), dim3(%d), 0, rmw, w, old, sum, lo, hi)", blocks, threads),
		Buffers: []cudahostemu.Buffer{
			{Name: "w", CType: "unsigned int", Data: make([]byte, 12)},
			{Name: "old", CType: "unsigned int", Data: cudahostemu.Poison(4 * 3 * n)},
			{Name: "sum", CType: "float", Data: make([]byte, 4)},
			{Name: "lo", CType: "int", Data: make([]byte, 4)},
			{Name: "hi", CType: "int", Data: make([]byte, 4)},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	w, old := words(out["w"]), words(out["old"])
	all := make([]uint32, n+1)
	for i := range all {
		all[i] = uint32(i)
	}

	tickets := slices.Clone(old[:n])
	slices.Sort(tickets)
	if !slices.Equal(tickets, all[:n]) || w[0] != n {
		t.Errorf("atomicAdd: final %d, old values are not 0..%d once each", w[0], n-1)
	}
	// Every value stored by atomicExch, and the initial 0, is returned to
	// exactly one later exchange or is the final value.
	chain := append(slices.Clone(old[n:2*n]), w[1])
	slices.Sort(chain)
	if !slices.Equal(chain, all) {
		t.Errorf("atomicExch: old values and the final one are not 0..%d once each", n)
	}
	winners := 0
	for id, won := range old[2*n:] {
		if won == 1 {
			winners++
			if w[2] != uint32(id+1) {
				t.Errorf("atomicCAS: thread %d won but the word holds %d", id, w[2])
			}
		}
	}
	if winners != 1 {
		t.Errorf("atomicCAS: %d threads swapped the zero word, want 1", winners)
	}
	if got := math.Float32frombits(words(out["sum"])[0]); got != n {
		t.Errorf("atomicAdd(float): sum %v, want %d", got, n)
	}
	if lo, hi := int32(words(out["lo"])[0]), int32(words(out["hi"])[0]); lo != -7 || hi != n-8 {
		t.Errorf("atomicMin, atomicMax = %d, %d, want -7, %d", lo, hi, n-8)
	}
}

// TestHostLanguage checks the constructs that the emulator leaves to the
// host compiler or defines as plain functions: device function calls,
// templates and recursion, unsigned wraparound, volatile, __popc, the
// round-to-nearest intrinsics (which must not be fused into an FMA, unlike
// fmaf), __float2int_rn's ties and BF16 conversion's ties.
func TestHostLanguage(t *testing.T) {
	const src = `
template <class T> __device__ __forceinline__ T twice(T v) { return v + v; }
__device__ int depth(int n) { return n == 0 ? 0 : 1 + depth(n - 1); }

__global__ void lang(const float* f, const unsigned int* u, float* fo, unsigned int* uo) {
    if (threadIdx.x != 0) return;
    volatile unsigned int v = u[0];
    uo[0] = twice(u[0]);
    uo[1] = (unsigned int)depth(5);
    uo[2] = u[1] + u[2];
    uo[3] = (unsigned int)__popc(u[3]);
    v = v + 1u;
    uo[4] = v;
    uo[5] = (unsigned int)__float2int_rn(f[4]);
    uo[6] = (unsigned int)__float2int_rn(f[5]);
    fo[0] = __fadd_rn(__fmul_rn(f[0], f[1]), f[2]);
    fo[1] = fmaf(f[0], f[1], f[2]);
    fo[2] = __fsqrt_rn(f[3]);
    fo[3] = __bfloat162float(__float2bfloat16_rn(f[6]));
    fo[4] = twice(f[3]);
}`
	// a*a is 1 + 2^-11 + 2^-24, which rounds to 1 + 2^-11, so the rounded
	// product plus c is 0 and the fused one is 2^-24.
	a := float32(1 + 1.0/4096)
	c := -float32(1 + 1.0/2048)
	f := []float32{a, a, c, 2.25, 2.5, 3.5, 1 + 3.0/256}
	u := []uint32{21, 0xffffffff, 2, 0xf0f01}
	fb := make([]uint32, len(f))
	for i, v := range f {
		fb[i] = math.Float32bits(v)
	}
	out, err := emu(t, cudahostemu.Program{
		Source: src,
		Launch: "eg_emu_launch(dim3(1), dim3(2), 0, lang, f, u, fo, uo)",
		Buffers: []cudahostemu.Buffer{
			{Name: "f", CType: "float", Data: bytesOf(fb)},
			{Name: "u", CType: "unsigned int", Data: bytesOf(u)},
			{Name: "fo", CType: "float", Data: cudahostemu.Poison(4 * 5)},
			{Name: "uo", CType: "unsigned int", Data: cudahostemu.Poison(4 * 7)},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if got, want := words(out["uo"]), []uint32{42, 5, 1, 9, 22, 2, 4}; !slices.Equal(got, want) {
		t.Errorf("integers = %v, want %v (template call, recursion, wraparound, __popc, volatile, __float2int_rn(2.5), (3.5))", got, want)
	}
	var fo []float32
	for _, b := range words(out["fo"]) {
		fo = append(fo, math.Float32frombits(b))
	}
	if want := []float32{0, 1.0 / (1 << 24), 1.5, 1 + 4.0/256, 4.5}; !slices.Equal(fo, want) {
		t.Errorf("floats = %v, want %v (__fadd_rn(__fmul_rn), fmaf, __fsqrt_rn, bf16 round trip, template call)", fo, want)
	}
}

// TestUndeclaredIntrinsics checks that the CUDA built-ins the header does
// not define fail to compile, each by name, instead of running as
// something else.
func TestUndeclaredIntrinsics(t *testing.T) {
	uses := []struct{ name, stmt string }{
		{"atomicSub", "atomicSub(p, 1u);"},
		{"atomicXor", "atomicXor(p, 1u);"},
		{"atomicInc", "atomicInc(p, 1u);"},
		{"atomicDec", "atomicDec(p, 1u);"},
		{"__threadfence_system", "__threadfence_system();"},
		{"__clz", "p[0] = __clz((int)p[1]);"},
		{"__ffs", "p[0] = __ffs((int)p[1]);"},
		{"__brev", "p[0] = __brev(p[1]);"},
		{"__activemask", "p[0] = __activemask();"},
		{"__match_any_sync", "p[0] = __match_any_sync(~0u, p[1]);"},
		{"__shfl", "p[0] = __shfl(p[1], 0);"},
		{"__float2half", "p[0] = sizeof(__float2half(1.0f));"},
	}
	var src strings.Builder
	src.WriteString("__global__ void k(unsigned int* p) {\n")
	for _, u := range uses {
		src.WriteString("    " + u.stmt + "\n")
	}
	src.WriteString("}\n")
	_, err := emu(t, cudahostemu.Program{
		Source:  src.String(),
		Flags:   []string{"-fmax-errors=0"},
		Launch:  "eg_emu_launch(dim3(1), dim3(1), 0, k, p)",
		Buffers: []cudahostemu.Buffer{{Name: "p", CType: "unsigned int", Data: make([]byte, 8)}},
	})
	if err == nil {
		t.Fatal("compiled a kernel that uses undefined built-ins")
	}
	for _, u := range uses {
		// An error line that quotes the name, however the compiler quotes.
		if !regexp.MustCompile(`error.*\W` + u.name + `\W`).MatchString(err.Error()) {
			t.Errorf("no compile error names %s", u.name)
		}
	}
	if t.Failed() {
		t.Log(err)
	}
}
