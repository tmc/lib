package ptxaddr

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// The fixtures in testdata/extent are clean-room kernels written from
// two bug descriptions: a paged-attention block table read past its row
// (our BatchedPagedAttentionDecode), and the FlashAttention-2 split-KV
// combine kernel storing lse under a tile bound only (issue 3190). Each
// .ptx is nvcc 13.0 -ptx -arch=sm_121 output of the .cu beside it.
func TestCheckExtent(t *testing.T) {
	for _, tt := range []struct {
		file      string
		row, tile []int // lines of row-extent and tile-only-guard findings
	}{
		{"rowread_bad", []int{52}, nil},
		{"rowread_good", nil, nil},
		{"rowread_positive", []int{55}, []int{67}},
		// The width check only sets an error flag, so it guards neither
		// the table load nor the flag store, which is ctaid-indexed.
		{"rowread_diamond", []int{64}, []int{48}},
		{"tailstore_bad", nil, []int{35}},
		{"tailstore_good", nil, nil},
		{"tailstore_flag", nil, []int{39}},
		{"tailstore_diamond", nil, []int{44}},
		{"oned", nil, nil},
	} {
		t.Run(tt.file, func(t *testing.T) {
			src, err := os.ReadFile(filepath.Join("testdata", "extent", tt.file+".ptx"))
			if err != nil {
				t.Fatal(err)
			}
			got, err := CheckExtent(src)
			if err != nil {
				t.Fatal(err)
			}
			row, tile := extentLines(got)
			if !slices.Equal(row, tt.row) || !slices.Equal(tile, tt.tile) {
				t.Errorf("row-extent at %v, tile-only-guard at %v; want %v, %v\n%+v", row, tile, tt.row, tt.tile, got)
			}
		})
	}
}

func TestCheckExtentInline(t *testing.T) {
	const header = `.visible .entry k(.param .u64 table, .param .u64 lens, .param .u32 cols, .param .u32 bs, .param .u64 y, .param .u32 n) {
.reg .pred %p<4>;
.reg .b32 %r<16>;
.reg .b64 %rd<16>;
ld.param.u64 %rd0, [table];
ld.param.u64 %rd1, [lens];
ld.param.u32 %r0, [cols];
ld.param.u32 %r1, [bs];
ld.param.u64 %rd2, [y];
ld.param.u32 %r2, [n];
mov.u32 %r3, %ctaid.x;
mov.u32 %r4, %tid.x;
cvta.to.global.u64 %rd3, %rd0;
cvta.to.global.u64 %rd4, %rd2;
mul.wide.u32 %rd5, %r3, 4;
cvta.to.global.u64 %rd6, %rd1;
add.s64 %rd7, %rd6, %rd5;
ld.global.u32 %r5, [%rd7];
`
	// load reads table[ctaid*cols + j]; store writes y[ctaid*16 + tid].
	const load = "mul.lo.s32 %r8, %r3, %r0;\nadd.s32 %r9, %r8, %r7;\nmul.wide.s32 %rd8, %r9, 4;\nadd.s64 %rd9, %rd3, %rd8;\nld.global.u32 %r10, [%rd9];\n"
	const store = "shl.b32 %r11, %r3, 4;\nadd.s32 %r12, %r11, %r4;\nmul.wide.u32 %rd10, %r12, 4;\nadd.s64 %rd11, %rd4, %rd10;\nst.global.u32 [%rd11], %r4;\n"
	for _, tt := range []struct {
		name      string
		body      string
		row, tile int
	}{
		{"column from data", "div.u32 %r7, %r5, %r1;\n" + load, 1, 0},
		{"column checked", "div.u32 %r7, %r5, %r1;\nsetp.ge.u32 %p0, %r7, %r0;\n@%p0 bra done;\n" + load, 0, 0},
		{"width checked against a constant", "div.u32 %r7, %r5, %r1;\nsetp.lt.s32 %p0, %r0, 1;\n@%p0 bra done;\n" + load, 1, 0},
		// valid = j < cols && tid == 3, with && compiled as a branch
		// that skips the second write of valid.
		{"column check in a predicate phi", "div.u32 %r7, %r5, %r1;\nsetp.ge.u32 %p0, %r7, %r0;\nmov.pred %p1, 0;\n@%p0 bra join;\nsetp.eq.s32 %p1, %r4, 3;\njoin:\nnot.pred %p2, %p1;\n@%p2 bra done;\n" + load, 0, 0},
		// The loop advances the table pointer: the multiply-written
		// register is the address base, not a column.
		{"advancing pointer", "mov.u64 %rd12, %rd3;\nloop:\nmul.lo.s32 %r8, %r3, %r0;\nmul.wide.s32 %rd8, %r8, 4;\nadd.s64 %rd9, %rd12, %rd8;\nld.global.u32 %r10, [%rd9];\nadd.s64 %rd12, %rd12, 4;\nsetp.lt.u64 %p0, %rd12, %rd7;\n@%p0 bra loop;\n", 0, 0},
		{"guarded load", "div.u32 %r7, %r5, %r1;\nsetp.lt.u32 %p0, %r7, %r0;\nmul.lo.s32 %r8, %r3, %r0;\nadd.s32 %r9, %r8, %r7;\nmul.wide.s32 %rd8, %r9, 4;\nadd.s64 %rd9, %rd3, %rd8;\n@%p0 ld.global.u32 %r10, [%rd9];\n", 0, 0},
		{"column is a remainder", "rem.u32 %r7, %r5, %r0;\n" + load, 0, 0},
		{"column from launch geometry", "div.u32 %r7, %r4, %r1;\n" + load, 0, 0},
		{"plain 1-D index", "add.s32 %r7, %r5, %r4;\nmul.wide.s32 %rd8, %r7, 4;\nadd.s64 %rd9, %rd3, %rd8;\nld.global.u32 %r10, [%rd9];\n", 0, 0},
		{"unguarded store", store, 0, 0},
		{"tile guard", "setp.gt.u32 %p0, %r4, 15;\n@%p0 bra done;\n" + store, 0, 1},
		{"row0+i<size", "shl.b32 %r11, %r3, 4;\nadd.s32 %r12, %r11, %r4;\nsetp.ge.u32 %p0, %r12, %r2;\n@%p0 bra done;\nmul.wide.u32 %rd10, %r12, 4;\nadd.s64 %rd11, %rd4, %rd10;\nst.global.u32 [%rd11], %r4;\n", 0, 0},
		{"loaded extent", "setp.gt.u32 %p0, %r4, 15;\n@%p0 bra done;\nshl.b32 %r11, %r3, 4;\nadd.s32 %r12, %r11, %r4;\nsetp.ge.u32 %p1, %r12, %r5;\n@%p1 bra done;\nmul.wide.u32 %rd10, %r12, 4;\nadd.s64 %rd11, %rd4, %rd10;\nst.global.u32 [%rd11], %r4;\n", 0, 0},
		{"tile guard and flag", "setp.gt.u32 %p0, %r4, 15;\nsetp.eq.s32 %p1, %r2, 0;\nor.pred %p2, %p0, %p1;\n@%p2 bra done;\n" + store, 0, 1},
		{"guard after the store", "setp.gt.u32 %p0, %r4, 15;\n@%p0 bra done;\n" + store + "setp.ge.u32 %p1, %r12, %r2;\n@%p1 bra done;\nst.global.u32 [%rd4], %r4;\n", 0, 1},
	} {
		t.Run(tt.name, func(t *testing.T) {
			got, err := CheckExtent([]byte(header + tt.body + "done:\nret;\n}"))
			if err != nil {
				t.Fatal(err)
			}
			row, tile := extentLines(got)
			if len(row) != tt.row || len(tile) != tt.tile {
				t.Errorf("got %d row-extent, %d tile-only-guard; want %d, %d\n%+v", len(row), len(tile), tt.row, tt.tile, got)
			}
		})
	}
}

// TestCheckExtentSeparate checks that Check, which kernelcheck gates on,
// does not report the extent rules.
func TestCheckExtentSeparate(t *testing.T) {
	src, err := os.ReadFile(filepath.Join("testdata", "extent", "tailstore_bad.ptx"))
	if err != nil {
		t.Fatal(err)
	}
	got, err := Check(src)
	if err != nil {
		t.Fatal(err)
	}
	for _, f := range got {
		if strings.HasPrefix(f.Reason, RowExtentReason) || f.Reason == TileGuardReason {
			t.Errorf("Check reported %+v", f)
		}
	}
}

func extentLines(fs []Finding) (row, tile []int) {
	for _, f := range fs {
		switch {
		case strings.HasPrefix(f.Reason, RowExtentReason+": "):
			row = append(row, f.Line)
		case f.Reason == TileGuardReason:
			tile = append(tile, f.Line)
		}
	}
	return row, tile
}
