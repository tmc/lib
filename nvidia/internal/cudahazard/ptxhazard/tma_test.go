package ptxhazard

import (
	"strings"
	"testing"
)

// TestTMARange checks tma-range on clean-room kernels written from the
// DeepGEMM #492 and #514 reports: a masked grouped GEMM stores each
// BLOCK_M-row tile of group g at row g*shape_m + m_block*BLOCK_M of a
// tensor map that flattens every group into one dimension.
func TestTMARange(t *testing.T) {
	const kernel = `.version 8.3
.target sm_90a
.address_size 64
.visible .entry store(.param .u32 shape_m, .param .u32 groups, .param .align 64 .b8 tmap[128]) {
.reg .pred %p<2>;
.reg .b32 %r<16>;
.reg .b64 %rd<4>;
ld.param.u32 %r0, [shape_m];
ld.param.u32 %r1, [groups];
mov.u64 %rd0, tmap;
mov.u32 %r2, %ctaid.x;
mov.u32 %r3, %tid.x;
mov.u32 %r4, 0;
loop:
shl.b32 %r5, %r3, 6;
COORD
OP
add.s32 %r4, %r4, 1;
setp.lt.u32 %p1, %r4, %r1;
@%p1 bra loop;
ret;
}
`
	const (
		store  = "cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%rd0, {%r5, %r7}], [%r8];"
		reduce = "cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%rd0, {%r5, %r7}], [%r8];"
		load   = "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%r8], [%rd0, {%r5, %r7}], [%r9];"
	)
	for _, tt := range []struct {
		name, coord, op string
		want            string
	}{
		// #514: row = group*shape_m + (m_block << 7).
		{"masked", "shl.b32 %r6, %r2, 7;\nmad.lo.s32 %r7, %r4, %r0, %r6;", store, "p0%128==0"},
		// #492: the tile is stored in 16-row slices.
		{"sliced", "shl.b32 %r6, %r2, 8;\nmad.lo.s32 %r10, %r4, %r0, %r6;\nshl.b32 %r11, %r3, 4;\nadd.s32 %r7, %r10, %r11;", store, "p0%256==0"},
		{"mul-add", "mul.lo.s32 %r6, %r2, 128;\nmul.lo.s32 %r10, %r4, %r0;\nadd.s32 %r7, %r10, %r6;", store, "p0%128==0"},
		{"reduce", "shl.b32 %r6, %r2, 7;\nmad.lo.s32 %r7, %r4, %r0, %r6;", reduce, "p0%128==0"},
		// The contiguous layout stores at m_block*BLOCK_M of one
		// segment: the tensor map clips at its extent.
		{"contiguous", "shl.b32 %r7, %r2, 7;", store, ""},
		// A load reads past the group into rows the epilogue drops.
		{"load", "shl.b32 %r6, %r2, 7;\nmad.lo.s32 %r7, %r4, %r0, %r6;", load, ""},
		// A segment base with no tile inside it.
		{"no-tile", "mul.lo.s32 %r7, %r4, %r0;", store, ""},
		// The segment length is computed, not a parameter.
		{"computed-length", "shl.b32 %r6, %r2, 7;\nmad.lo.s32 %r7, %r4, %r3, %r6;", store, ""},
	} {
		t.Run(tt.name, func(t *testing.T) {
			src := strings.NewReplacer("COORD", tt.coord, "OP", tt.op).Replace(kernel)
			findings, err := CheckPTX([]byte(src))
			if err != nil {
				t.Fatal(err)
			}
			var got []string
			for _, f := range findings {
				if f.Rule == ruleTMA {
					got = append(got, f.Message)
				}
			}
			switch {
			case tt.want == "" && len(got) != 0:
				t.Errorf("findings %q, want none", got)
			case tt.want != "" && (len(got) != 1 || !strings.Contains(strings.ReplaceAll(got[0], " ", ""), tt.want)):
				t.Errorf("findings %q, want one containing %q", got, tt.want)
			}
		})
	}
}
