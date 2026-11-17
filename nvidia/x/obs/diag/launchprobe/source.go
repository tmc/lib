package launchprobe

import (
	"fmt"
	"math/rand/v2"
	"strings"
)

// Kernel names in [Source].
const (
	LayerA  = "launch_layer_a"
	LayerB  = "launch_layer_b"
	Persist = "launch_persist"
)

// Flags of the kernels' flags argument.
const (
	TriggerEarly = 1 << iota // griddepcontrol.launch_dependents on landing
	TriggerLate              // griddepcontrol.launch_dependents after the piece
	GridWait                 // griddepcontrol.wait before the piece
	FlagWait                 // poll done[piece] until every block of the previous piece signaled
	Signal                   // fence and add one to done[piece+1] after the piece
	SameCode                 // Persist: run code block A in every piece, not A and B in turn
)

// Words is the number of 64-bit words a block writes per piece: the
// %globaltimer time it landed, started the piece, finished the piece's
// code block and ended the piece; its SM number plus one; and the polls
// its wait took, with [TimedOut] set if the wait hit its bound.
const Words = 6

// TimedOut marks a polls word whose wait gave up.
const TimedOut = 1 << 63

const prelude = `
typedef unsigned int u32;
typedef unsigned long long u64;

static __device__ __forceinline__ u64 now() {
    u64 t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
static __device__ __forceinline__ u32 smid() {
    u32 r;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(r));
    return r;
}
static __device__ __forceinline__ u32 ld_acquire(const u32* p) {
    u32 v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

// Every wait is bounded by maxspin polls. A block that gives up runs its
// piece anyway and says so in its polls word, so a chain always ends.
#define ENTER \
    u64 land = now(); \
    if (flags & 1) asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); \
    if (flags & 4) asm volatile("griddepcontrol.wait;" ::: "memory"); \
    u64 polls = 0; \
    if (flags & 8) { \
        while (ld_acquire(done + piece) < gridDim.x && polls < maxspin) polls++; \
        if (polls == maxspin) polls |= 1ull << 63; \
    } \
    u64 start = now();

#define LEAVE \
    u64 code = now(); \
    while (now() - code < span) {} \
    u64 end = now(); \
    u64* s = stamps + ((u64)piece * gridDim.x + blockIdx.x) * 6; \
    s[0] = land; s[1] = start; s[2] = code; s[3] = end; s[4] = smid() + 1; s[5] = polls; \
    sink[blockIdx.x] = v0 ^ v1 ^ v2 ^ v3; \
    if (flags & 16) { __threadfence(); atomicAdd(done + piece + 1, 1u); } \
    if (flags & 2) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

#define SEED \
    u32 v0 = piece + blockIdx.x * 0x9e3779b9u, v1 = piece ^ 0x85ebca6bu, v2 = piece + 0xc2b2ae35u, v3 = ~piece;
`

// Source returns the source of the probe's three kernels. Each layer
// kernel runs one piece and the persistent kernel runs pieces of them:
//
//	void launch_layer_a(u64* stamps, u32* done, u32* sink, u32 piece, u32 span, u32 flags, u32 maxspin)
//	void launch_layer_b(the same)
//	void launch_persist(u64* stamps, u32* done, u32* sink, u32 pieces, u32 span, u32 flags, u32 maxspin)
//
// Thread 0 of each block does the work; the other threads return. A piece
// is: land, wait as flags say, run a straight-line code block of stmts
// statements once, spin until span nanoseconds of %globaltimer have passed
// since the code block, write [Words] words at
// stamps[(piece*grid+block)*Words], and signal as flags say. Layer A and
// layer B differ only in their code block, which has the same length and
// different constants; the persistent kernel holds both and runs A in
// even pieces and B in odd ones. With stmts zero there is no code block.
//
// done must hold pieces+1 words, done[0] the grid size and the rest zero.
func Source(stmts int) string {
	var w strings.Builder
	w.WriteString(prelude)
	a, b := block(1, stmts), block(2, stmts)
	for _, k := range []struct{ name, code string }{{LayerA, a}, {LayerB, b}} {
		fmt.Fprintf(&w, `
extern "C" __global__ void %s(u64* stamps, u32* done, u32* sink, u32 piece, u32 span, u32 flags, u32 maxspin) {
    if (threadIdx.x != 0) return;
    ENTER
    SEED
%s    LEAVE
}
`, k.name, k.code)
	}
	fmt.Fprintf(&w, `
extern "C" __global__ void %s(u64* stamps, u32* done, u32* sink, u32 pieces, u32 span, u32 flags, u32 maxspin) {
    if (threadIdx.x != 0) return;
#pragma unroll 1
    for (u32 piece = 0; piece < pieces; piece++) {
        ENTER
        SEED
        if ((piece & 1) == 0 || (flags & 32)) {
%s        } else {
%s        }
        LEAVE
    }
}
`, Persist, a, b)
	return w.String()
}

// block returns n statements over v0..v3 drawn from seed. Statement i is
//
//	v[i%4] = (v[i%4] ^ (v[(i+1)%4] >> shift)) * mul + v[(i+2)%4]
//
// with its own shift and odd multiplier, so no two are alike and none
// folds into its neighbor. It is the block of the instruction-cache probe.
func block(seed uint64, n int) string {
	r := rand.New(rand.NewPCG(seed, 0x6c61756e))
	var w strings.Builder
	for i := range n {
		fmt.Fprintf(&w, "v%d = (v%d ^ (v%d >> %d)) * %du + v%d;\n",
			i%4, i%4, (i+1)%4, 1+r.IntN(31), r.Uint32()|1, (i+2)%4)
	}
	return w.String()
}
