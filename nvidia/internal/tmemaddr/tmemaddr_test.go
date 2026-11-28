package tmemaddr

import (
	"strings"
	"testing"
)

func TestCheckCUDA(t *testing.T) {
	const ld = `
EG_DEV float ld(int warp, int lane, uint32_t col) {
    uint32_t bits;
    const uint32_t taddr = ADDR;
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];\n"
                 "tcgen05.wait::ld.sync.aligned;"
                 : "=r"(bits) : "r"(taddr) : "memory");
    return __uint_as_float(bits);
}
__global__ void k(float* out) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    out[tid] = ld(warp, lane, 0);
}
`
	tests := []struct {
		name string
		addr string
		bad  bool
	}{
		{"warp base", "((uint32_t)(32 * (warp & 3)) << 16) | (col & 0xffffu)", false},
		{"row", "((uint32_t)(32 * (warp & 3) + lane) << 16) | (col & 0xffffu)", true},
		{"lane only", "(uint32_t)lane << 16", true},
		{"thread index", "(threadIdx.x << 16) | col", true},
		{"thread index masked", "((threadIdx.x & ~31u) << 16) | col", false},
		{"thread index divided", "((threadIdx.x / 32) << 21) | col", false},
		{"low seven bits", "((uint32_t)((32 * warp + lane) & 0x7f) << 16) | col", true},
		{"quadrant bits", "((uint32_t)((32 * warp + lane) & 0x60) << 16) | col", false},
		{"broadcast", "__shfl_sync(0xffffffffu, (uint32_t)lane << 16, 0)", false},
		{"shuffle", "__shfl_sync(0xffffffffu, (uint32_t)lane << 16, lane ^ 1)", true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			n, bad, err := CheckCUDA(strings.Replace(ld, "ADDR", tt.addr, 1))
			if err != nil {
				t.Fatal(err)
			}
			if n != 1 {
				t.Fatalf("checked %d sites, want 1", n)
			}
			if got := len(bad) > 0; got != tt.bad {
				t.Errorf("address %s: lane-dependent = %v, want %v (%v)", tt.addr, got, tt.bad, bad)
			}
		})
	}
}

// TestCheckCUDAParams checks that a lane-dependent argument taints the
// callee's parameter, and a lane-dependent return value its caller's
// variable.
func TestCheckCUDAParams(t *testing.T) {
	tests := []struct {
		name string
		src  string
		bad  bool
	}{
		{"param", `
EG_DEV void st(uint32_t taddr, uint32_t v) {
    asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0], {%1};" :: "r"(taddr), "r"(v) : "memory");
}
__global__ void k() {
    const int row = threadIdx.x;
    st((uint32_t)row << 16, 0);
}`, true},
		{"param base", `
EG_DEV void st(uint32_t taddr, uint32_t v) {
    asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0], {%1};" :: "r"(taddr), "r"(v) : "memory");
}
__global__ void k() {
    const int row = threadIdx.x;
    st((uint32_t)(row & ~31) << 16, row);
}`, false},
		{"return", `
EG_DEV uint32_t lane_row() { return threadIdx.x % 32; }
__global__ void k() {
    uint32_t r[4];
    for (int c = 0; c < 4; ++c) {
        const uint32_t a = (lane_row() << 16) + c;
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];" : "=r"(r[c]) : "r"(a));
    }
}`, true},
		{"laneid", `
__global__ void k() {
    uint32_t lane, v = 0;
    asm("mov.u32 %0, %%laneid;" : "=r"(lane));
    asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0], {%1};" :: "r"(lane << 16), "r"(v));
}`, true},
		{"for loop", `
__global__ void k() {
    uint32_t v;
    for (int i = threadIdx.x; i < 128; i += 128) {
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];" : "=r"(v) : "r"(i));
    }
}`, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			n, bad, err := CheckCUDA(tt.src)
			if err != nil {
				t.Fatal(err)
			}
			if n != 1 {
				t.Fatalf("checked %d sites, want 1", n)
			}
			if got := len(bad) > 0; got != tt.bad {
				t.Errorf("lane-dependent = %v, want %v (%v)", got, tt.bad, bad)
			}
		})
	}
}

func TestCheckCUDANoAddress(t *testing.T) {
	src := `__global__ void k() { uint32_t v; asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%%r1];" : "=r"(v)); }`
	if _, _, err := CheckCUDA(src); err == nil {
		t.Error("CheckCUDA accepted a tcgen05.ld without a [%N] address operand")
	}
}

func TestCheckPTX(t *testing.T) {
	const prog = `
.visible .entry k(
	.param .u64 p
)
{
	.reg .b32 %r<8>;
	.reg .b32 %x<4>;
	mov.u32 %r1, %tid.x;
	DERIVE
	ld.shared.b32 %r3, [slot];
L1:
	add.u32 %r4, %r3, %r2;
	tcgen05.ld.sync.aligned.32x32b.x2.b32 {%x0, %x1}, [%r4];
	tcgen05.wait::ld.sync.aligned;
	ret;
}
`
	tests := []struct {
		name   string
		derive string
		bad    bool
	}{
		{"warp base", "shr.u32 %r5, %r1, 5;\n\tshl.b32 %r2, %r5, 21;", false},
		{"row", "shl.b32 %r2, %r1, 16;", true},
		{"masked", "and.b32 %r5, %r1, -32;\n\tshl.b32 %r2, %r5, 16;", false},
		{"low seven bits", "and.b32 %r5, %r1, 127;\n\tshl.b32 %r2, %r5, 16;", true},
		{"laneid", "mov.u32 %r5, %laneid;\n\tshl.b32 %r2, %r5, 16;", true},
		{"broadcast", "shl.b32 %r5, %r1, 16;\n\tshfl.sync.idx.b32 %r2|%p1, %r5, 0, 31, -1;", false},
		{"guarded", "@%p1 shl.b32 %r2, %r1, 16;", true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			n, bad := CheckPTX(strings.Replace(prog, "DERIVE", tt.derive, 1))
			if n != 1 {
				t.Fatalf("checked %d sites, want 1", n)
			}
			if got := len(bad) > 0; got != tt.bad {
				t.Errorf("lane-dependent = %v, want %v (%v)", got, tt.bad, bad)
			}
		})
	}
}

// TestCheckCUDAScopes checks that a lane-dependent value in one block, or
// stored into an array, does not taint a variable of the same name in
// another block or the array's address.
func TestCheckCUDAScopes(t *testing.T) {
	src := `
__global__ void k(const uint32_t* in, uint32_t* slot_mem) {
    const uint32_t tid = threadIdx.x, warp = tid >> 5;
    uint32_t* slot = slot_mem;
    for (uint32_t i = tid; i < 128; i += 128) {
        const uint32_t col = i % 32;
        slot[i] = in[col];
    }
    const uint32_t tm = *slot;
    for (uint32_t col = 0; col < 64; col += 16) {
        uint32_t v = 0;
        asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0], {%1};" :: "r"(((warp * 32u) << 16) | (tm + col)), "r"(v));
    }
}`
	n, bad, err := CheckCUDA(src)
	if err != nil {
		t.Fatal(err)
	}
	if n != 1 || len(bad) != 0 {
		t.Errorf("CheckCUDA = %d sites, lane-dependent %v; want 1 site, none lane-dependent", n, bad)
	}
}
