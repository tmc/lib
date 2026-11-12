package prefetchprobe

import (
	"fmt"
	"math/rand/v2"
	"strings"
)

// A Spelling is one way to write a 16-byte global load that asks for a
// cache policy. Load is a C statement that sets the uint4 v from the
// pointer p; it may use policy, an evict_first descriptor. A Wide
// spelling loads 32 bytes instead, the only width the assembler takes an
// L2 eviction priority on: its Load sets the four 64-bit words q0..q3.
type Spelling struct {
	Name     string
	Restrict bool // the kernel's pointer is const and __restrict__
	Load     string
	Wide     bool
}

func asmWide(qual string) string {
	return fmt.Sprintf(`asm volatile("ld.global%s.v4.b64 {%%0, %%1, %%2, %%3}, [%%4];" : "=l"(q0), "=l"(q1), "=l"(q2), "=l"(q3) : "l"(p));`, qual)
}

func asmLoad(qual, tail string) string {
	args := `"l"(p)`
	if tail != "" {
		args += `, "l"(policy)`
	}
	return fmt.Sprintf(`asm volatile("ld.global%s.v4.u32 {%%0, %%1, %%2, %%3}, [%%4]%s;" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : %s);`, qual, tail, args)
}

// Spellings lists the loads the device test compiles, disassembles and
// times. The first is the control: a plain load through a pointer the
// compiler may not assume is read-only.
var Spellings = []Spelling{
	{Name: "plain", Load: "v = *p;"},
	{Name: "plain-restrict", Restrict: true, Load: "v = *p;"},
	{Name: "ldcs", Restrict: true, Load: "v = __ldcs(p);"},
	{Name: "ldcg", Restrict: true, Load: "v = __ldcg(p);"},
	{Name: "ldca", Restrict: true, Load: "v = __ldca(p);"},
	{Name: "ldlu", Restrict: true, Load: "v = __ldlu(p);"},
	{Name: "ldcv", Restrict: true, Load: "v = __ldcv(p);"},
	{Name: "ldg", Restrict: true, Load: "v = __ldg(p);"},
	{Name: "asm", Restrict: true, Load: asmLoad("", "")},
	{Name: "asm-nc", Restrict: true, Load: asmLoad(".nc", "")},
	{Name: "asm-cs", Restrict: true, Load: asmLoad(".cs", "")},
	{Name: "asm-cs-nc", Restrict: true, Load: asmLoad(".cs.nc", "")},
	{Name: "asm-l2-evict-first", Restrict: true, Load: asmLoad(".L2::evict_first", "")},
	{Name: "asm-nc-l2-evict-first", Restrict: true, Load: asmLoad(".nc.L2::evict_first", "")},
	{Name: "asm-l1-no-allocate", Restrict: true, Load: asmLoad(".L1::no_allocate", "")},
	{Name: "asm-l1-no-allocate-l2-evict-first", Restrict: true, Load: asmLoad(".L1::no_allocate.L2::evict_first", "")},
	{Name: "policy-evict-first", Restrict: true, Load: asmLoad(".L2::cache_hint", ", %5")},
	{Name: "policy-nc-evict-first", Restrict: true, Load: asmLoad(".nc.L2::cache_hint", ", %5")},
	{Name: "wide", Restrict: true, Load: asmWide(""), Wide: true},
	{Name: "wide-nc", Restrict: true, Load: asmWide(".nc"), Wide: true},
	{Name: "wide-l2-evict-first", Restrict: true, Load: asmWide(".L2::evict_first"), Wide: true},
	{Name: "wide-nc-l2-evict-first", Restrict: true, Load: asmWide(".nc.L2::evict_first"), Wide: true},
	{Name: "wide-l1-no-allocate-l2-evict-first", Restrict: true, Load: asmWide(".L1::no_allocate.L2::evict_first"), Wide: true},
}

// SpellKernel is the name of the kernel in SpellSource.
const SpellKernel = "pf_spell"

// SpellSource returns the source of a kernel that streams a region
// through s.
//
//	void pf_spell(const uint4* w, unsigned long long vecs, unsigned long long* stamps, unsigned* sums)
//
// Block k reads vecs 16-byte vectors starting k*vecs in, in groups of
// four, thread t taking the groups whose number is t mod 256. Thread 0 writes
// stamps[4k..4k+2], the %globaltimer before and after and the SM number
// plus one, and sums[k], the sum of the block's words.
func SpellSource(s Spelling) string {
	ptr := "const uint4*"
	if s.Restrict {
		ptr = "const uint4* __restrict__"
	}
	narrow, wide := s.Load, ""
	if s.Wide {
		narrow, wide = "v = *p;", s.Load
	}
	return fmt.Sprintf(`
typedef unsigned long long u64;
typedef unsigned int u32;

static __device__ __forceinline__ uint4 pf_spell_load(%[1]s p, u64 policy) {
    uint4 v;
    %[2]s
    return v;
}

// pf_spell_group returns the sum of the 16 words at p.
static __device__ __forceinline__ u32 pf_spell_group(%[1]s p, u64 policy) {
#if %[4]d
    u32 acc = 0;
    for (int i = 0; i < 2; i++, p += 2) {
        u64 q0, q1, q2, q3;
        %[5]s
        const u64 s = (q0 & 0xffffffffu) + (q0 >> 32) + (q1 & 0xffffffffu) + (q1 >> 32) +
                      (q2 & 0xffffffffu) + (q2 >> 32) + (q3 & 0xffffffffu) + (q3 >> 32);
        acc += (u32)s;
    }
    return acc;
#else
    const uint4 a = pf_spell_load(p, policy);
    const uint4 b = pf_spell_load(p + 1, policy);
    const uint4 c = pf_spell_load(p + 2, policy);
    const uint4 d = pf_spell_load(p + 3, policy);
    return a.x + a.y + a.z + a.w + b.x + b.y + b.z + b.w + c.x + c.y + c.z + c.w + d.x + d.y + d.z + d.w;
#endif
}

extern "C" __global__ void pf_spell(%[1]s w, u64 vecs, u64* stamps, u32* sums) {
    __shared__ u32 total;
    u64 t0, t1, policy = 0;
    const float all = 1.0f;
    if (threadIdx.x == 0) total = 0;
    __syncthreads();
    asm volatile("mov.u64 %%0, %%%%globaltimer;" : "=l"(t0));
    if (%[3]d) asm volatile("createpolicy.fractional.L2::evict_first.b64 %%0, %%1;" : "=l"(policy) : "f"(all));
    %[1]s base = w + blockIdx.x * vecs;
    u32 acc = 0;
    for (u64 g = threadIdx.x; g < vecs / 4; g += 256)
        acc += pf_spell_group(base + 4 * g, policy);
    atomicAdd(&total, acc);
    __syncthreads();
    asm volatile("mov.u64 %%0, %%%%globaltimer;" : "=l"(t1));
    if (threadIdx.x == 0) {
        u32 sm;
        asm volatile("mov.u32 %%0, %%%%smid;" : "=r"(sm));
        stamps[blockIdx.x * 4 + 0] = t0;
        stamps[blockIdx.x * 4 + 1] = t1;
        stamps[blockIdx.x * 4 + 2] = sm + 1;
        sums[blockIdx.x] = total;
    }
}
`, ptr, narrow, b2i(strings.Contains(s.Load, "policy")), b2i(s.Wide), wide)
}

func b2i(b bool) int {
	if b {
		return 1
	}
	return 0
}

// SumAll returns the sum of every word of r, with sms blocks and a
// buffer filled with seed: what the blocks' sums of pf_spell add up to.
func SumAll(seed uint32, r Region, sms int) uint32 {
	var s uint32
	first := r.Off * sms * Tile / 4
	for i := first; i < first+r.Tiles*sms*Tile/4; i++ {
		s += uint32(i)*2654435761 + seed
	}
	return s
}

// CodeKernel is the name of the kernel in CodeSource.
const CodeKernel = "pf_code"

// A codeStmt is one statement of the code kernel:
//
//	v[i%4] = (v[i%4] ^ (v[(i+1)%4] >> shift)) * mul + v[(i+2)%4]
type codeStmt struct {
	shift uint8
	mul   uint32
}

func codeStmts(n int) []codeStmt {
	r := rand.New(rand.NewPCG(uint64(n), 0x70667063))
	s := make([]codeStmt, n)
	for i := range s {
		s[i] = codeStmt{shift: uint8(1 + r.IntN(31)), mul: r.Uint32() | 1}
	}
	return s
}

// CodeSource returns the source of a kernel that is n distinct
// straight-line statements long and runs them twice.
//
//	void pf_code(unsigned long long* out, unsigned seed)
//
// Thread 0 of block k writes out[4k..4k+3]: the %globaltimer nanoseconds
// of the first pass and of the second, the SM number plus one, and the
// final state, which CodeState predicts. The first pass fetches the code;
// the second finds it where the first left it.
func CodeSource(n int) string {
	var w strings.Builder
	w.WriteString(`
#define NOW(t) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t))
extern "C" __global__ void pf_code(unsigned long long* out, unsigned seed) {
    unsigned v0 = seed + blockIdx.x * 0x9e3779b9u + threadIdx.x, v1 = seed ^ 0x85ebca6bu, v2 = seed + 0xc2b2ae35u, v3 = ~seed;
    unsigned long long t0, t1 = 0, t2;
    unsigned sm;
    NOW(t0);
#pragma unroll 1
    for (int p = 0; p < 2; ++p) {
        if (p == 1) NOW(t1);
`)
	for i, s := range codeStmts(n) {
		fmt.Fprintf(&w, "v%d = (v%d ^ (v%d >> %d)) * %du + v%d;\n", i%4, i%4, (i+1)%4, s.shift, s.mul, (i+2)%4)
	}
	w.WriteString(`    }
    NOW(t2);
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    if (threadIdx.x == 0) {
        out[blockIdx.x * 4 + 0] = t1 - t0;
        out[blockIdx.x * 4 + 1] = t2 - t1;
        out[blockIdx.x * 4 + 2] = sm + 1;
        out[blockIdx.x * 4 + 3] = ((unsigned long long)(v0 ^ v1) << 32) | (v2 ^ v3);
    }
}
`)
	return w.String()
}

// CodeState returns the state word thread 0 of the given block writes.
func CodeState(n int, seed uint32, block int) uint64 {
	v := [4]uint32{seed + uint32(block)*0x9e3779b9, seed ^ 0x85ebca6b, seed + 0xc2b2ae35, ^seed}
	stmts := codeStmts(n)
	for range 2 {
		for i, s := range stmts {
			v[i%4] = (v[i%4]^(v[(i+1)%4]>>s.shift))*s.mul + v[(i+2)%4]
		}
	}
	return uint64(v[0]^v[1])<<32 | uint64(v[2]^v[3])
}
