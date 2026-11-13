package icacheprobe

import (
	"bytes"
	"fmt"
	"math/rand/v2"
	"strings"

	"github.com/tmc/lib/nvidia/x/elfinspect"
)

// A Block is a straight-line sequence of statements over four 32-bit
// variables. Statement i computes
//
//	v[i%4] = (v[i%4] ^ (v[(i+1)%4] >> shift)) * mul + v[(i+2)%4]
//
// with its own shift and odd multiplier, so no two statements are alike
// and none can be folded into its neighbor.
type Block struct {
	stmts []stmt
}

type stmt struct {
	shift uint8
	mul   uint32
}

// NewBlock returns a block of n statements drawn from seed.
func NewBlock(seed uint64, n int) Block {
	r := rand.New(rand.NewPCG(seed, 0x69636163))
	s := make([]stmt, n)
	for i := range s {
		s[i] = stmt{shift: uint8(1 + r.IntN(31)), mul: r.Uint32() | 1}
	}
	return Block{s}
}

// Len returns the number of statements.
func (b Block) Len() int { return len(b.stmts) }

// Run applies the block once to v.
func (b Block) Run(v *[4]uint32) {
	for i, s := range b.stmts {
		v[i%4] = (v[i%4]^(v[(i+1)%4]>>s.shift))*s.mul + v[(i+2)%4]
	}
}

// source writes the block as CUDA statements over v0..v3.
func (b Block) source(w *strings.Builder) {
	for i, s := range b.stmts {
		fmt.Fprintf(w, "v%d = (v%d ^ (v%d >> %d)) * %du + v%d;\n", i%4, i%4, (i+1)%4, s.shift, s.mul, (i+2)%4)
	}
}

// Modes of the pair kernel.
const (
	ModeA    = 1 // run block A each pass
	ModeB    = 2 // run block B each pass
	ModeBoth = 3 // run A then B each pass
	// The split modes run A on some SMs and B on the others, so the
	// kernel holds both and no SM executes more than one. They differ in
	// which SMs run B: those with an odd number, those whose number has
	// bit 1 set, or the upper half.
	ModeSplitOdd  = 4
	ModeSplitBit1 = 5
	ModeSplitHalf = 6
	// ModeMap runs A on SM t, B on SM u and the mode rest (which may be
	// 0, nothing) on every other SM, t, u and rest being kernel arguments.
	ModeMap = 7
	// ModePDL is added to another mode.
	ModePDL = 8
)

// MapMode returns the mode SM number sm runs under ModeMap.
func MapMode(sm, t, u, rest int) int {
	switch sm {
	case t:
		return ModeA
	case u:
		return ModeB
	}
	return rest
}

// SplitMode returns ModeA or ModeB, whichever SM number sm of sms runs
// under the given mode, or mode itself if it is not a split mode.
func SplitMode(mode, sm, sms int) int {
	b := false
	switch mode {
	default:
		return mode
	case ModeSplitOdd:
		b = sm&1 != 0
	case ModeSplitBit1:
		b = sm&2 != 0
	case ModeSplitHalf:
		b = sm >= sms/2
	}
	if b {
		return ModeB
	}
	return ModeA
}

// OutWords is the number of 64-bit words the pair kernel writes per block.
const OutWords = 6

// PairKernel is the name of the kernel in PairSource.
const PairKernel = "icache_pair"

const prelude = `
#define NOW(t) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t))
#define CLK(t) asm volatile("mov.u64 %0, %%clock64;" : "=l"(t))
#define SMID(t) asm volatile("mov.u32 %0, %%smid;" : "=r"(t))
`

// PairSource returns the source of a kernel holding blocks a and b.
//
//	void icache_pair(unsigned long long* out, unsigned seed, int mode, int warm, int passes, int t, int u, int rest)
//
// With ModePDL added to mode the kernel first releases a launch that
// depends on it programmatically, so the two can be resident together.
// Each thread runs warm+passes passes of the blocks mode selects, which
// under a split mode depends on the SM, taking the grid to have one block
// per SM; t, u and rest matter only under ModeMap. Thread 0
// of block x writes out[4x..4x+3]: the %globaltimer nanoseconds and
// %clock64 cycles spent in the last passes passes, the SM number plus one,
// the final state, (v0^v1)<<32 | (v2^v3), which State predicts, and the
// %globaltimer readings at the start and end of those passes.
func PairSource(a, b Block) string {
	var w strings.Builder
	w.WriteString(prelude)
	w.WriteString(`
extern "C" __global__ void icache_pair(unsigned long long* out, unsigned seed, int mode, int warm, int passes, int t, int u, int rest) {
    unsigned v0 = seed + blockIdx.x * 0x9e3779b9u + threadIdx.x, v1 = seed ^ 0x85ebca6bu, v2 = seed + 0xc2b2ae35u, v3 = ~seed;
    unsigned long long t0 = 0, t1, c0 = 0, c1;
    unsigned sm;
    if (mode & 8) {
        asm volatile("griddepcontrol.launch_dependents;");
        mode &= 7;
    }
    if (mode == 7) {
        SMID(sm);
        mode = (int)sm == t ? 1 : (int)sm == u ? 2 : rest;
    } else if (mode >= 4) {
        SMID(sm);
        mode = 1 + (mode == 4 ? sm & 1 : mode == 5 ? (sm >> 1) & 1 : sm >= gridDim.x / 2);
    }
#pragma unroll 1
    for (int p = 0; p < warm + passes; ++p) {
        if (p == warm) { NOW(t0); CLK(c0); }
        if (mode & 1) {
`)
	a.source(&w)
	w.WriteString("        }\n        if (mode & 2) {\n")
	b.source(&w)
	w.WriteString(`        }
    }
    NOW(t1); CLK(c1); SMID(sm);
    if (threadIdx.x == 0) {
        out[blockIdx.x * 6 + 0] = t1 - t0;
        out[blockIdx.x * 6 + 1] = c1 - c0;
        out[blockIdx.x * 6 + 2] = sm + 1;
        out[blockIdx.x * 6 + 3] = ((unsigned long long)(v0 ^ v1) << 32) | (v2 ^ v3);
        out[blockIdx.x * 6 + 4] = t0;
        out[blockIdx.x * 6 + 5] = t1;
    }
}
`)
	return w.String()
}

// State returns the final-state word thread 0 of the given block writes
// after n passes of the pair kernel in mode ModeA, ModeB or ModeBoth.
func State(a, b Block, seed uint32, block, mode, n int) uint64 {
	v := [4]uint32{seed + uint32(block)*0x9e3779b9, seed ^ 0x85ebca6b, seed + 0xc2b2ae35, ^seed}
	for range n {
		if mode&ModeA != 0 {
			a.Run(&v)
		}
		if mode&ModeB != 0 {
			b.Run(&v)
		}
	}
	return uint64(v[0]^v[1])<<32 | uint64(v[2]^v[3])
}

// CodeBytes returns the size of the kernel's machine code in a CUBIN: the
// size of its .text.<kernel> section.
func CodeBytes(cubin []byte, kernel string) (int, error) {
	f, err := elfinspect.OpenCubin(bytes.NewReader(cubin))
	if err != nil {
		return 0, fmt.Errorf("parse cubin: %w", err)
	}
	s := f.Section(".text." + kernel)
	if s == nil {
		return 0, fmt.Errorf("cubin has no .text.%s section", kernel)
	}
	return int(s.Size), nil
}

// DryKernel is the name of the kernel in DrySource, and DryMaxThreads the
// largest block it can run.
const (
	DryKernel     = "icache_dry"
	DryMaxThreads = 512
)

// DrySource returns the source of a kernel that times one pass of block x
// after block d has run, with or without a dry pass of x first.
//
//	void icache_dry(unsigned long long* out, unsigned seed, int disturb, int first, int commit, int reps)
//
// Each of reps repetitions runs d if disturb is set, then a two-pass loop
// over x starting at pass first. Each pass loads its inputs from shared
// memory through a volatile pointer; only pass commit, which must be 1,
// stores its results back, and it is timed from its first instruction.
// So pass 0 is a dry pass: the same instructions and loads, no outputs.
// The loop is not unrolled, and the compiler cannot tell which pass
// commits, so it can neither copy the block nor drop the dry pass.
// The output words are those of PairSource, except that the time is the
// sum over the real passes and the second word is the nanoseconds the
// whole kernel took. The state is that of the pair kernel with a = d,
// b = x after reps passes in ModeBoth (ModeB without disturb).
func DrySource(d, x Block) string {
	var w strings.Builder
	w.WriteString(prelude)
	fmt.Fprintf(&w, "#define DRY_MAX_THREADS %d\n", DryMaxThreads)
	w.WriteString(`
extern "C" __global__ void icache_dry(unsigned long long* out, unsigned seed, int disturb, int first, int commit, int reps) {
    unsigned v0 = seed + blockIdx.x * 0x9e3779b9u + threadIdx.x, v1 = seed ^ 0x85ebca6bu, v2 = seed + 0xc2b2ae35u, v3 = ~seed;
    unsigned long long t0 = 0, t1, begin, ns = 0;
    unsigned sm;
    __shared__ unsigned state[4 * DRY_MAX_THREADS];
    volatile unsigned* in = state + 4 * threadIdx.x;
    NOW(begin);
#pragma unroll 1
    for (int rep = 0; rep < reps; ++rep) {
        if (disturb) {
`)
	d.source(&w)
	w.WriteString(`        }
        in[0] = v0; in[1] = v1; in[2] = v2; in[3] = v3;
#pragma unroll 1
        for (int pass = first; pass < 2; ++pass) {
            if (pass == commit) NOW(t0);
            v0 = in[0]; v1 = in[1]; v2 = in[2]; v3 = in[3];
`)
	x.source(&w)
	w.WriteString(`            if (pass == commit) { in[0] = v0; in[1] = v1; in[2] = v2; in[3] = v3; }
        }
        NOW(t1);
        v0 = in[0]; v1 = in[1]; v2 = in[2]; v3 = in[3];
        ns += t1 - t0;
    }
    SMID(sm);
    if (threadIdx.x == 0) {
        out[blockIdx.x * 6 + 0] = ns;
        out[blockIdx.x * 6 + 1] = t1 - begin;
        out[blockIdx.x * 6 + 2] = sm + 1;
        out[blockIdx.x * 6 + 3] = ((unsigned long long)(v0 ^ v1) << 32) | (v2 ^ v3);
    }
}
`)
	return w.String()
}

// Loop describes the kernel of LoopSource: a loop of Iters iterations over
// a shared-memory array, each applying the statements of Body to one
// element per thread and carrying nothing to the next iteration.
type Loop struct {
	Iters    int
	Body     Block // only its shifts and multipliers are used
	Unrolled bool
}

// LoopKernel is the name of the kernel in LoopSource, and LoopThreads the
// block size it requires.
const (
	LoopKernel  = "icache_loop"
	LoopThreads = 128
)

// LoopSource returns the source of a kernel holding block a and the loop.
//
//	void icache_loop(unsigned long long* out, unsigned* data, unsigned seed, int mode, int warm, int passes)
//
// It is the pair kernel with the loop in the place of block b. After the
// last pass each block copies its Iters*LoopThreads elements to data,
// which LoopData predicts.
func LoopSource(a Block, l Loop) string {
	var w strings.Builder
	w.WriteString(prelude)
	unroll := "#pragma unroll 1"
	if l.Unrolled {
		unroll = "#pragma unroll"
	}
	fmt.Fprintf(&w, `
extern "C" __global__ void icache_loop(unsigned long long* out, unsigned* data, unsigned seed, int mode, int warm, int passes) {
    __shared__ unsigned buf[%[1]d * %[2]d];
    unsigned v0 = seed + blockIdx.x * 0x9e3779b9u + threadIdx.x, v1 = seed ^ 0x85ebca6bu, v2 = seed + 0xc2b2ae35u, v3 = ~seed;
    unsigned long long t0 = 0, t1, c0 = 0, c1;
    unsigned sm;
#pragma unroll 1
    for (int i = 0; i < %[1]d; ++i)
        buf[i * %[2]d + threadIdx.x] = seed + (blockIdx.x * %[1]d * %[2]d + i * %[2]d + threadIdx.x) * 0x9e3779b9u;
#pragma unroll 1
    for (int p = 0; p < warm + passes; ++p) {
        if (p == warm) { NOW(t0); CLK(c0); }
        if (mode & 1) {
`, l.Iters, LoopThreads)
	a.source(&w)
	fmt.Fprintf(&w, `        }
        if (mode & 2) {
%s
            for (int i = 0; i < %d; ++i) {
                unsigned x = buf[i * %d + threadIdx.x];
`, unroll, l.Iters, LoopThreads)
	for _, s := range l.Body.stmts {
		fmt.Fprintf(&w, "x = (x ^ (x >> %d)) * %du;\n", s.shift, s.mul)
	}
	fmt.Fprintf(&w, `                buf[i * %[2]d + threadIdx.x] = x;
            }
        }
    }
    NOW(t1); CLK(c1); SMID(sm);
#pragma unroll 1
    for (int i = 0; i < %[1]d; ++i)
        data[(blockIdx.x * %[1]d + i) * %[2]d + threadIdx.x] = buf[i * %[2]d + threadIdx.x];
    if (threadIdx.x == 0) {
        out[blockIdx.x * 6 + 0] = t1 - t0;
        out[blockIdx.x * 6 + 1] = c1 - c0;
        out[blockIdx.x * 6 + 2] = sm + 1;
        out[blockIdx.x * 6 + 3] = ((unsigned long long)(v0 ^ v1) << 32) | (v2 ^ v3);
    }
}
`, l.Iters, LoopThreads)
	return w.String()
}

// LoopData returns the elements the given block copies out after n passes
// of the loop.
func LoopData(l Loop, seed uint32, block, n int) []uint32 {
	per := l.Iters * LoopThreads
	out := make([]uint32, per)
	for i := range out {
		x := seed + uint32(block*per+i)*0x9e3779b9
		for range n {
			for _, s := range l.Body.stmts {
				x = (x ^ (x >> s.shift)) * s.mul
			}
		}
		out[i] = x
	}
	return out
}
