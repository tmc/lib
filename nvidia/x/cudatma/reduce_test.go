package cudatma

import (
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudasass"
	"github.com/tmc/lib/nvidia/x/internal/cudatest"
)

func TestTMAReduceSpecFormatPTX(t *testing.T) {
	evictFirst := &L2CachePolicySpec{PrimaryPolicy: L2EvictFirst, Fraction: 1}
	tests := []struct {
		name string
		spec TMAReduceSpec
		want string
	}{
		{
			name: "2d add f32",
			spec: TMAReduceSpec{Target: TargetSM90a, Rank: 2, Op: TMAReduceAdd, Type: TMAReduceF32},
			want: "cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];",
		},
		{
			name: "1d xor b32",
			spec: TMAReduceSpec{Target: TargetSM121a, Rank: 1, Op: TMAReduceXor, Type: TMAReduceB32},
			want: "cp.reduce.async.bulk.tensor.1d.global.shared::cta.xor.tile.bulk_group [%0, {%1}], [%2];",
		},
		{
			name: "5d max bf16 with cache hint",
			spec: TMAReduceSpec{Target: TargetSM100a, Rank: 5, Op: TMAReduceMax, Type: TMAReduceBF16, L2Policy: evictFirst},
			want: "cp.reduce.async.bulk.tensor.5d.global.shared::cta.max.tile.bulk_group.L2::cache_hint [%0, {%1, %2, %3, %4, %5}], [%6], %7;",
		},
		{
			name: "3d inc u32",
			spec: TMAReduceSpec{Target: TargetSM120a, Rank: 3, Op: TMAReduceInc, Type: TMAReduceU32},
			want: "cp.reduce.async.bulk.tensor.3d.global.shared::cta.inc.tile.bulk_group [%0, {%1, %2, %3}], [%4];",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := tt.spec.FormatPTX()
			if err != nil {
				t.Fatalf("FormatPTX: %v", err)
			}
			if got != tt.want {
				t.Errorf("FormatPTX =\n%s\nwant\n%s", got, tt.want)
			}
		})
	}
}

func TestTMAReduceSpecValidate(t *testing.T) {
	tests := []struct {
		name string
		spec TMAReduceSpec
		ok   bool
	}{
		{"add f16", TMAReduceSpec{Target: TargetSM90a, Rank: 2, Op: TMAReduceAdd, Type: TMAReduceF16}, true},
		{"add s64 refused", TMAReduceSpec{Target: TargetSM90a, Rank: 2, Op: TMAReduceAdd, Type: TMAReduceS64}, false},
		{"min s64", TMAReduceSpec{Target: TargetSM90a, Rank: 2, Op: TMAReduceMin, Type: TMAReduceS64}, true},
		{"min f32 refused", TMAReduceSpec{Target: TargetSM90a, Rank: 2, Op: TMAReduceMin, Type: TMAReduceF32}, false},
		{"max f32 refused", TMAReduceSpec{Target: TargetSM90a, Rank: 2, Op: TMAReduceMax, Type: TMAReduceF32}, false},
		{"inc s32 refused", TMAReduceSpec{Target: TargetSM90a, Rank: 2, Op: TMAReduceInc, Type: TMAReduceS32}, false},
		{"dec u32", TMAReduceSpec{Target: TargetSM90a, Rank: 2, Op: TMAReduceDec, Type: TMAReduceU32}, true},
		{"and b64", TMAReduceSpec{Target: TargetSM90a, Rank: 2, Op: TMAReduceAnd, Type: TMAReduceB64}, true},
		{"or u32 refused", TMAReduceSpec{Target: TargetSM90a, Rank: 2, Op: TMAReduceOr, Type: TMAReduceU32}, false},
		{"unknown op", TMAReduceSpec{Target: TargetSM90a, Rank: 2, Op: "mul", Type: TMAReduceF32}, false},
		{"rank 0", TMAReduceSpec{Target: TargetSM90a, Rank: 0, Op: TMAReduceAdd, Type: TMAReduceF32}, false},
		{"rank 6", TMAReduceSpec{Target: TargetSM90a, Rank: 6, Op: TMAReduceAdd, Type: TMAReduceF32}, false},
		{"sm_89 refused", TMAReduceSpec{Target: "sm_89", Rank: 2, Op: TMAReduceAdd, Type: TMAReduceF32}, false},
		{"bad policy", TMAReduceSpec{Target: TargetSM90a, Rank: 2, Op: TMAReduceAdd, Type: TMAReduceF32, L2Policy: &L2CachePolicySpec{}}, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := tt.spec.Validate()
			if (err == nil) != tt.ok {
				t.Errorf("Validate() = %v, want ok=%v", err, tt.ok)
			}
		})
	}
}

// tmaReduceFixture returns a CUDA source with one kernel that issues every
// reduction at every rank, with and without a cache hint, through the inline-asm
// templates FormatPTX returns.
func tmaReduceFixture(t *testing.T, target string) string {
	t.Helper()
	var b strings.Builder
	b.WriteString(`#include <cuda.h>
#include <cstdint>

extern "C" __global__ void tma_reduce(const __grid_constant__ CUtensorMap tmap) {
  __shared__ alignas(128) unsigned char tile[1024];
  uint32_t src = static_cast<uint32_t>(__cvta_generic_to_shared(tile));
  uint64_t policy = 0;
  int c = threadIdx.x;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
`)
	ops := []TMAReduceOp{TMAReduceAdd, TMAReduceMin, TMAReduceMax, TMAReduceInc, TMAReduceDec, TMAReduceAnd, TMAReduceOr, TMAReduceXor}
	hint := &L2CachePolicySpec{PrimaryPolicy: L2EvictFirst, Fraction: 1}
	for _, op := range ops {
		for rank := 1; rank <= MaxRank; rank++ {
			for _, p := range []*L2CachePolicySpec{nil, hint} {
				s := TMAReduceSpec{Target: target, Rank: rank, Op: op, Type: tmaReduceTypes[op][0], L2Policy: p}
				asm, err := s.FormatPTX()
				if err != nil {
					t.Fatalf("%+v: %v", s, err)
				}
				operands := []string{`"l"(&tmap)`}
				for range rank {
					operands = append(operands, `"r"(c)`)
				}
				operands = append(operands, `"r"(src)`)
				if p != nil {
					operands = append(operands, `"l"(policy)`)
				}
				fmt.Fprintf(&b, "  asm volatile(%q :: %s : \"memory\");\n", asm, strings.Join(operands, ", "))
			}
		}
	}
	b.WriteString("  asm volatile(\"cp.async.bulk.commit_group;\" ::: \"memory\");\n")
	b.WriteString("  asm volatile(\"cp.async.bulk.wait_group.read 0;\" ::: \"memory\");\n}\n")
	return b.String()
}

// TestCompileTMAReduceFixture requires ptxas to accept every form FormatPTX
// emits across sm_90a, sm_100a and sm_121a and lower each to UTMAREDG. The
// string tests above pin the text; only the assembler can say the text is an
// instruction.
func TestCompileTMAReduceFixture(t *testing.T) {
	for _, target := range []string{TargetSM90a, TargetSM100a, TargetSM121a} {
		t.Run(target, func(t *testing.T) {
			src := tmaReduceFixture(t, target)
			nvcc := nvccOrSkip(t)
			cudatest.SkipUnlessTarget(t, nvcc, target)
			compileFixture(t, nvcc, target, src, "-c")
			cubin := compileFixture(t, nvcc, target, src, "-cubin")
			d, err := cudasass.DisassembleCUBIN([]byte(cubin))
			if err != nil {
				t.Skipf("nvdisasm: %v", err)
			}
			var got int
			for _, f := range d.Functions {
				got += f.Summary().Count("UTMAREDG")
			}
			const want = 8 * MaxRank * 2
			if got != want {
				t.Errorf("%s: %d UTMAREDG, want %d", target, got, want)
			}
		})
	}
}
