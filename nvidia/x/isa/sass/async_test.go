package sass_test

import (
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/sass"
)

// TestAsyncBuffers checks the address comparison on the cp.async pipelines
// in asyncbuf.cu, as ptxas compiled them. A copy into the tile not being
// read needs no wait; a copy into the tile being read is a race; a tile
// chosen by a value from global memory cannot be decided.
func TestAsyncBuffers(t *testing.T) {
	im := readCubin(t, "testdata/asyncbuf.sm121a.cubin.hex")
	d := readListing(t, "testdata/asyncbuf.sm121a.sass")
	tests := []struct {
		kernel string
		want   string // "", "missing" or "unproved"
	}{
		{"double_buffer", ""},
		{"double_buffer_same", "missing"},
		{"triple_buffer", ""},
		{"triple_buffer_late", "missing"},
		{"indirect_buffer", "unproved"},
		{"neighbor_buffer", ""},
		{"warp_stage", "unproved"},
		{"no_barrier", "unproved"},
		{"own_column", ""},
		{"first_warp", ""},
	}
	for _, tt := range tests {
		t.Run(tt.kernel, func(t *testing.T) {
			fn := d.Function(tt.kernel)
			if fn == nil {
				t.Fatalf("no function %s in the listing", tt.kernel)
			}
			c, err := im.Contract(fn, tt.kernel)
			if err != nil {
				t.Fatal(err)
			}
			if c.Effects == nil && c.Err == nil {
				t.Fatal("no effects and no error")
			}
			if c.Effects != nil && c.Effects.AsyncCopies == 0 {
				t.Fatal("no asynchronous copies found")
			}
			ok, why := c.Derived(sass.ClauseAsync)
			var mw *sass.MissingWaitError
			var uw *sass.UnprovedWaitError
			switch tt.want {
			case "":
				if !ok || !c.Complete() {
					t.Errorf("async = %v, %q; complete = %v; want derived and complete", ok, why, c.Complete())
				}
			case "missing":
				if ok || !errors.As(c.Err, &mw) || !strings.HasPrefix(why, "missing wait: ") {
					t.Errorf("async = %v, %q; want a missing wait", ok, why)
				}
			case "unproved":
				if ok || !errors.As(c.Err, &uw) || errors.As(c.Err, &mw) || !strings.HasPrefix(why, "async wait unproved: ") {
					t.Errorf("async = %v, %q; want an unproved wait", ok, why)
				}
				if strings.Contains(why, "missing wait") || strings.Contains(why, "race") {
					t.Errorf("unproved wait %q reads as a race", why)
				}
				if c.Complete() {
					t.Error("contract complete with an unproved wait")
				}
			}
		})
	}
}

// TestAsyncAddresses checks the comparison on hand-written listings: the
// shapes of address arithmetic ptxas emits for a pipelined loop.
func TestAsyncAddresses(t *testing.T) {
	l := sass.ParamLayout{Base: 0x210, Size: 8, Params: ptrs(1)}
	const head = `
        /*0000*/                   LDC.64 R2, c[0x0][0x210] ;
        /*0010*/                   S2R R0, SR_TID.X ;
        /*0020*/                   S2UR UR5, SR_CgaCtaId ;
        /*0030*/                   UMOV UR4, 0x400 ;
        /*0040*/                   ULEA UR4, UR5, UR4, 0x18 ;
        /*0050*/                   LEA R5, R0, UR4, 0x4 ;
`
	tests := []struct {
		name, body string
		want       string
	}{
		// threadIdx.x is unbounded without the cubin, so 16-byte rows
		// of 1024 threads span 0x4000 bytes: tiles 0x4000 apart are
		// disjoint, tiles 0x3ff0 apart are not shown to be.
		{"constant tiles", head + `
        /*0060*/                   LDGSTS.E.BYPASS.128 [R5+0x4000], desc[UR6][R2.64] ;
        /*0070*/                   LDGDEPBAR ;
        /*0080*/                   LDS.128 R8, [R5] ;
        /*0090*/                   EXIT ;
`, ""},
		{"constant tiles too close", head + `
        /*0060*/                   LDGSTS.E.BYPASS.128 [R5+0x3ff0], desc[UR6][R2.64] ;
        /*0070*/                   LDGDEPBAR ;
        /*0080*/                   LDS.128 R8, [R5] ;
        /*0090*/                   EXIT ;
`, "unproved"},
		{"same tile", head + `
        /*0060*/                   LDGSTS.E.BYPASS.128 [R5+0x4000], desc[UR6][R2.64] ;
        /*0070*/                   LDGDEPBAR ;
        /*0080*/                   LDS.128 R8, [R5+0x4000] ;
        /*0090*/                   EXIT ;
`, "missing"},
		// The tile written is bit 14 of a uniform counter flipped by XOR.
		{"xor tiles", head + `
        /*0060*/                   ULDC UR7, c[0x0][0x218] ;
        /*0070*/                   USHF.L.U32 UR8, UR7, 0xe, URZ ;
        /*0080*/                   ULOP3.LUT UR9, UR8, 0x4000, URZ, 0xc0, !UPT ;
        /*0090*/                   ULOP3.LUT UR10, UR9, 0x4000, URZ, 0x3c, !UPT ;
        /*00a0*/                   IADD3 R6, R5, UR10, RZ ;
        /*00b0*/                   LDGSTS.E.BYPASS.128 [R6], desc[UR6][R2.64] ;
        /*00c0*/                   LDGDEPBAR ;
        /*00d0*/                   LDS.128 R8, [R5+UR9] ;
        /*00e0*/                   EXIT ;
`, ""},
		{"xor removed", head + `
        /*0060*/                   ULDC UR7, c[0x0][0x218] ;
        /*0070*/                   USHF.L.U32 UR8, UR7, 0xe, URZ ;
        /*0080*/                   ULOP3.LUT UR9, UR8, 0x4000, URZ, 0xc0, !UPT ;
        /*00a0*/                   IADD3 R6, R5, UR9, RZ ;
        /*00b0*/                   LDGSTS.E.BYPASS.128 [R6], desc[UR6][R2.64] ;
        /*00c0*/                   LDGDEPBAR ;
        /*00d0*/                   LDS.128 R8, [R5+UR9] ;
        /*00e0*/                   EXIT ;
`, "missing"},
		// The tile comes from a uniform register set on one side of a
		// branch. When the branch is uniform every thread picks the same
		// tile, and the read of the other tile is apart from every copy.
		{"uniform branch picks the tile", head + `
        /*0060*/                   ULDC UR7, c[0x0][0x218] ;
        /*0070*/                   UISETP.GE.AND UP0, UPT, UR7, 0x1, UPT ;
        /*0080*/                   UMOV UR9, URZ ;
        /*0090*/                   BRA.U UP0, ` + "`" + `(.L_x_0) ;
        /*00a0*/                   UMOV UR9, 0x4000 ;
.L_x_0:
        /*00b0*/                   IADD3 R6, R5, UR9, RZ ;
        /*00c0*/                   LDGSTS.E.BYPASS.128 [R6], desc[UR6][R2.64] ;
        /*00d0*/                   LDGDEPBAR ;
        /*00e0*/                   ULOP3.LUT UR10, UR9, 0x4000, URZ, 0x3c, !UPT ;
        /*00f0*/                   LDS.128 R8, [R5+UR10] ;
        /*0100*/                   EXIT ;
`, ""},
		// The same with a branch on threadIdx.x: warps disagree on the
		// tile, so one warp may read the tile another is filling.
		{"divergent branch picks the tile", head + `
        /*0060*/                   ISETP.GE.AND P0, PT, R0, 0x40, PT ;
        /*0080*/                   UMOV UR9, URZ ;
        /*0090*/               @P0 BRA ` + "`" + `(.L_x_0) ;
        /*00a0*/                   UMOV UR9, 0x4000 ;
.L_x_0:
        /*00b0*/                   IADD3 R6, R5, UR9, RZ ;
        /*00c0*/                   LDGSTS.E.BYPASS.128 [R6], desc[UR6][R2.64] ;
        /*00d0*/                   LDGDEPBAR ;
        /*00e0*/                   ULOP3.LUT UR10, UR9, 0x4000, URZ, 0x3c, !UPT ;
        /*00f0*/                   LDS.128 R8, [R5+UR10] ;
        /*0100*/                   EXIT ;
`, "unproved"},
		// A copy on one side of a divergent branch, a read on the other:
		// the reading thread never sees the copy in its own path.
		{"copy on the other side", head + `
        /*0060*/                   ISETP.GE.AND P0, PT, R0, 0x40, PT ;
        /*0070*/               @P0 BRA ` + "`" + `(.L_x_0) ;
        /*0080*/                   LDGSTS.E.BYPASS.128 [R5], desc[UR6][R2.64] ;
        /*0090*/                   LDGDEPBAR ;
        /*00a0*/                   BRA ` + "`" + `(.L_x_1) ;
.L_x_0:
        /*00b0*/                   LDS.128 R8, [R5+0x4000] ;
.L_x_1:
        /*00c0*/                   EXIT ;
`, "unproved"},
		// The same, but the reading side also issues its own copy of the
		// bytes it reads: that is a proven race, whatever the other side
		// does.
		{"own race beside a copy on the other side", head + `
        /*0060*/                   ISETP.GE.AND P0, PT, R0, 0x40, PT ;
        /*0070*/               @P0 BRA ` + "`" + `(.L_x_0) ;
        /*0080*/                   LDGSTS.E.BYPASS.128 [R5+0x4000], desc[UR6][R2.64] ;
        /*0090*/                   LDGDEPBAR ;
        /*00a0*/                   BRA ` + "`" + `(.L_x_1) ;
.L_x_0:
        /*00b0*/                   LDGSTS.E.BYPASS.128 [R5], desc[UR6][R2.64] ;
        /*00c0*/                   LDGDEPBAR ;
        /*00d0*/                   LDS R8, [R5+0x8] ;
.L_x_1:
        /*00e0*/                   EXIT ;
`, "missing"},
		// The tile goes through a spill slot written on one side of a
		// branch. The reload is a phi, CTA-uniform only if the branch is.
		{"uniform branch picks the spilled tile", head + `
        /*0060*/                   LDC R1, c[0x0][0x37c] ;
        /*0070*/                   ULDC UR7, c[0x0][0x218] ;
        /*0080*/                   UISETP.GE.AND UP0, UPT, UR7, 0x1, UPT ;
        /*0090*/                   STL [R1+0x10], RZ ;
        /*00a0*/                   BRA.U UP0, ` + "`" + `(.L_x_0) ;
        /*00b0*/                   MOV R7, 0x4000 ;
        /*00c0*/                   STL [R1+0x10], R7 ;
.L_x_0:
        /*00d0*/                   LDL R6, [R1+0x10] ;
        /*00e0*/                   IADD3 R4, R5, R6, RZ ;
        /*00f0*/                   LDGSTS.E.BYPASS.128 [R4], desc[UR6][R2.64] ;
        /*0100*/                   LDGDEPBAR ;
        /*0110*/                   LOP3.LUT R7, R6, 0x4000, RZ, 0x3c, !PT ;
        /*0120*/                   LDS.128 R8, [R5+R7] ;
        /*0130*/                   EXIT ;
`, ""},
		{"divergent branch picks the spilled tile", head + `
        /*0060*/                   LDC R1, c[0x0][0x37c] ;
        /*0070*/                   ISETP.GE.AND P0, PT, R0, 0x40, PT ;
        /*0080*/                   NOP ;
        /*0090*/                   STL [R1+0x10], RZ ;
        /*00a0*/               @P0 BRA ` + "`" + `(.L_x_0) ;
        /*00b0*/                   MOV R7, 0x4000 ;
        /*00c0*/                   STL [R1+0x10], R7 ;
.L_x_0:
        /*00d0*/                   LDL R6, [R1+0x10] ;
        /*00e0*/                   IADD3 R4, R5, R6, RZ ;
        /*00f0*/                   LDGSTS.E.BYPASS.128 [R4], desc[UR6][R2.64] ;
        /*0100*/                   LDGDEPBAR ;
        /*0110*/                   LOP3.LUT R7, R6, 0x4000, RZ, 0x3c, !PT ;
        /*0120*/                   LDS.128 R8, [R5+R7] ;
        /*0130*/                   EXIT ;
`, "unproved"},
		// A copy the callee issues is still in flight when it returns.
		{"copy in a subroutine", head + `
        /*0060*/                   CALL.REL.NOINC ` + "`" + `(.L_x_9) ;
        /*0070*/                   LDS.128 R8, [UR4] ;
        /*0080*/                   EXIT ;
.L_x_9:
        /*0090*/                   LDGSTS.E.BYPASS.128 [R5], desc[UR6][R2.64] ;
        /*00a0*/                   LDGDEPBAR ;
        /*00b0*/                   RET.REL.NODEC R20 ` + "`" + `(k) ;
`, "unproved"},
		{"subroutine copy waited for after the call", head + `
        /*0060*/                   CALL.REL.NOINC ` + "`" + `(.L_x_9) ;
        /*0070*/                   LDGDEPBAR ;
        /*0080*/                   DEPBAR.LE SB0, 0x0 ;
        /*0090*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*00a0*/                   LDS.128 R8, [UR4] ;
        /*00b0*/                   EXIT ;
.L_x_9:
        /*00c0*/                   LDGSTS.E.BYPASS.128 [R5], desc[UR6][R2.64] ;
        /*00d0*/                   RET.REL.NODEC R20 ` + "`" + `(k) ;
`, ""},
		{"subroutine with no copy", head + `
        /*0060*/                   CALL.REL.NOINC ` + "`" + `(.L_x_9) ;
        /*0070*/                   LDS.128 R8, [UR4] ;
        /*0080*/                   EXIT ;
.L_x_9:
        /*0090*/                   IADD3 R7, R5, 0x10, RZ ;
        /*00a0*/                   RET.REL.NODEC R20 ` + "`" + `(k) ;
`, ""},
		// A call to code outside the function may issue copies.
		{"call outside the function", head + `
        /*0060*/                   CALL.ABS.NOINC 0x1000 ;
        /*0070*/                   LDS.128 R8, [UR4] ;
        /*0080*/                   EXIT ;
`, "unproved"},
		// Threads on the other side of a divergent branch call code that
		// may copy into the bytes this side reads.
		{"call on the other side", head + `
        /*0060*/                   ISETP.GE.AND P0, PT, R0, 0x40, PT ;
        /*0070*/               @P0 BRA ` + "`" + `(.L_x_0) ;
        /*0080*/                   CALL.ABS.NOINC 0x1000 ;
        /*0090*/                   BRA ` + "`" + `(.L_x_1) ;
.L_x_0:
        /*00a0*/                   LDS.128 R8, [UR4] ;
.L_x_1:
        /*00b0*/                   EXIT ;
`, "unproved"},
		// A per-thread value from memory picks the tile.
		{"loaded tile", head + `
        /*0060*/                   LDG.E R7, desc[UR6][R2.64] ;
        /*0070*/                   LOP3.LUT R7, R7, 0x4000, RZ, 0xc0, !PT ;
        /*0080*/                   IADD3 R6, R5, R7, RZ ;
        /*0090*/                   LDGSTS.E.BYPASS.128 [R6], desc[UR6][R2.64] ;
        /*00a0*/                   LDGDEPBAR ;
        /*00b0*/                   LDS.128 R8, [R5+0x4000] ;
        /*00c0*/                   EXIT ;
`, "unproved"},
		// A predicated copy may not run in the thread that reads.
		{"guarded same tile", head + `
        /*0060*/                   ISETP.GE.AND P0, PT, R0, 0x20, PT ;
        /*0070*/               @P0 LDGSTS.E.BYPASS.128 [R5], desc[UR6][R2.64] ;
        /*0080*/                   LDGDEPBAR ;
        /*0090*/                   LDS.128 R8, [R5] ;
        /*00a0*/                   EXIT ;
`, "unproved"},
		// The address register is rewritten after the copy: the read
		// uses the new value, the copy the old one.
		{"redefined base", head + `
        /*0060*/                   LDG.E R6, desc[UR6][R2.64] ;
        /*0070*/                   LDGSTS.E.BYPASS.128 [R6], desc[UR6][R2.64] ;
        /*0080*/                   LDGDEPBAR ;
        /*0090*/                   LDG.E R6, desc[UR6][R2.64+0x4] ;
        /*00a0*/                   LDS.128 R8, [R6] ;
        /*00b0*/                   EXIT ;
`, "unproved"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := sass.ExtractEffects(parseListing(t, "k", tt.body), l)
			var mw *sass.MissingWaitError
			var uw *sass.UnprovedWaitError
			switch tt.want {
			case "":
				if err != nil {
					t.Fatal(err)
				}
			case "missing":
				if !errors.As(err, &mw) {
					t.Fatalf("err = %v, want a missing wait", err)
				}
			case "unproved":
				if !errors.As(err, &uw) {
					t.Fatalf("err = %v, want an unproved wait", err)
				}
			}
		})
	}
}

// TestAsyncSpills checks shared addresses that pass through local memory,
// as spill slots do. The copy fills the tile at R5+0x4000; the read takes
// R5 back from the slot at R1+0x10 and reads that tile, a race, unless a
// store in between may have changed the slot.
func TestAsyncSpills(t *testing.T) {
	l := sass.ParamLayout{Base: 0x210, Size: 8, Params: ptrs(1)}
	const head = `
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
        /*0010*/                   LDC.64 R2, c[0x0][0x210] ;
        /*0020*/                   S2R R0, SR_TID.X ;
        /*0030*/                   S2UR UR5, SR_CgaCtaId ;
        /*0040*/                   UMOV UR4, 0x400 ;
        /*0050*/                   ULEA UR4, UR5, UR4, 0x18 ;
        /*0060*/                   IADD R1, R1, -0x40 ;
        /*0070*/                   LEA R5, R0, UR4, 0x4 ;
        /*0080*/                   LDG.E R7, desc[UR6][R2.64] ;
        /*0090*/                   STL [R1+0x10], R5 ;
        /*00a0*/                   LDGSTS.E.BYPASS.128 [R5+0x4000], desc[UR6][R2.64] ;
        /*00b0*/                   LDGDEPBAR ;
`
	const tail = `
        /*0100*/                   LDL R6, [R1+0x10] ;
        /*0110*/                   LDS.128 R8, [R6+0x4000] ;
        /*0120*/                   EXIT ;
`
	tests := []struct {
		name, body string
		want       string
	}{
		{"reloaded", ``, "missing"},
		{"other tile", `
        /*00c0*/                   LDL R6, [R1+0x10] ;
        /*00d0*/                   LDS.128 R8, [R6] ;
        /*00e0*/                   EXIT ;
`, ""},
		{"store to another word", `
        /*00c0*/                   STL [R1+0x14], R7 ;
        /*00d0*/                   STL.64 [R1+0x8], R6 ;
`, "missing"},
		{"overwritten", `
        /*00c0*/                   STL [R1+0x10], R7 ;
`, "unproved"},
		{"partly overwritten", `
        /*00c0*/                   STL.64 [R1+0xc], R6 ;
`, "unproved"},
		{"byte overwritten", `
        /*00c0*/                   STL.U8 [R1+0x13], R7 ;
`, "unproved"},
		{"guarded store", `
        /*00c0*/                   ISETP.GE.AND P0, PT, R0, 0x20, PT ;
        /*00d0*/               @P0 STL [R1+0x10], R5 ;
`, "unproved"},
		{"store at an unknown address", `
        /*00c0*/                   LEA R4, R7, R1, 0x2 ;
        /*00d0*/                   STL [R4], R7 ;
`, "unproved"},
		// [R1+tid*4] may be [R1+0x10].
		{"store at an indexed address", `
        /*00c0*/                   LEA R4, R0, R1, 0x2 ;
        /*00d0*/                   STL [R4], R7 ;
`, "unproved"},
		{"generic store", `
        /*00c0*/                   ST.E desc[UR6][R2.64], R7 ;
`, "unproved"},
		{"atomic", `
        /*00c0*/                   ATOM.E.ADD.STRONG.GPU PT, R9, desc[UR6][R2.64], R7 ;
`, "unproved"},
		{"call", `
        /*00c0*/                   CALL.REL.NOINC ` + "`" + `(.L_x_9) ;
`, "unproved"},
		// A thread that skips the reload keeps its old R6.
		{"guarded reload", `
        /*00c0*/                   ISETP.GE.AND P0, PT, R0, 0x20, PT ;
        /*00d0*/               @P0 LDL R6, [R1+0x10] ;
        /*00e0*/                   LDS.128 R8, [R6+0x4000] ;
        /*00f0*/                   EXIT ;
`, "unproved"},
		// A callee may write the frame; R1 set again does not bring
		// the slot back.
		{"call with the frame set again", `
        /*00c0*/                   CALL.REL.NOINC ` + "`" + `(.L_x_9) ;
        /*00d0*/                   LDC R1, c[0x0][0x37c] ;
        /*00e0*/                   IADD R1, R1, -0x40 ;
`, "unproved"},
		{"wide spill", `
        /*00c0*/                   MOV R13, R5 ;
        /*00d0*/                   STL.128 [R1+0x20], R12 ;
        /*00e0*/                   LDL.64 R14, [R1+0x20] ;
        /*00f0*/                   LDS.128 R8, [R15+0x4000] ;
        /*0100*/                   EXIT ;
`, "missing"},
		// The slot is written before a uniform loop and kept around it.
		{"kept around a loop", `
        /*00c0*/                   ULDC UR8, c[0x0][0x218] ;
.L_x_0:
        /*00d0*/                   UIADD3 UR8, UPT, UPT, UR8, -0x1, URZ ;
        /*00e0*/                   UISETP.NE.AND UP0, UPT, UR8, URZ, UPT ;
        /*00f0*/                   BRA.U UP0, ` + "`" + `(.L_x_0) ;
`, "missing"},
		// The slot is rewritten in a loop with a different value each
		// time round: the reload is a phi, R5 only the first time.
		{"rewritten in a loop", `
        /*00c0*/                   ULDC UR8, c[0x0][0x218] ;
.L_x_0:
        /*00d0*/                   LDL R6, [R1+0x10] ;
        /*00e0*/                   LDS.128 R8, [R6+0x4000] ;
        /*00f0*/                   IADD R6, R6, 0x10 ;
        /*0100*/                   STL [R1+0x10], R6 ;
        /*0110*/                   UIADD3 UR8, UPT, UPT, UR8, -0x1, URZ ;
        /*0120*/                   UISETP.NE.AND UP0, UPT, UR8, URZ, UPT ;
        /*0130*/                   BRA.U UP0, ` + "`" + `(.L_x_0) ;
        /*0140*/                   EXIT ;
`, "unproved"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			body := head + tt.body
			if !strings.Contains(tt.body, "EXIT") {
				body += tail
			}
			_, err := sass.ExtractEffects(parseListing(t, "k", body), l)
			var mw *sass.MissingWaitError
			var uw *sass.UnprovedWaitError
			switch tt.want {
			case "":
				if err != nil {
					t.Fatal(err)
				}
			case "missing":
				if !errors.As(err, &mw) {
					t.Fatalf("err = %v, want a missing wait", err)
				}
			case "unproved":
				if !errors.As(err, &uw) {
					t.Fatalf("err = %v, want an unproved wait", err)
				}
			}
		})
	}
}

// TestAsyncThreads checks the range of threadIdx.x on each path, from
// the comparisons of tid with a constant that guard branches, exits and
// instructions. Threads copy 16-byte rows at R5 = 16*tid into a tile; a
// read of the word at 0x208, in row 32, is apart from the copies only if
// thread 32 does not copy.
func TestAsyncThreads(t *testing.T) {
	l := sass.ParamLayout{Base: 0x210, Size: 8, Params: ptrs(1)}
	const head = `
        /*0000*/                   LDC.64 R2, c[0x0][0x210] ;
        /*0010*/                   S2R R0, SR_TID.X ;
        /*0020*/                   S2UR UR5, SR_CgaCtaId ;
        /*0030*/                   UMOV UR4, 0x400 ;
        /*0040*/                   ULEA UR4, UR5, UR4, 0x18 ;
        /*0050*/                   LEA R5, R0, UR4, 0x4 ;
`
	tests := []struct {
		name, body string
		want       string
	}{
		// A branch past the copy for tid > 31.
		{"copy by the first warp", head + `
        /*0060*/                   ISETP.GT.U32.AND P1, PT, R0, 0x1f, PT ;
        /*0070*/               @P1 BRA ` + "`" + `(.L_x_0) ;
        /*0080*/                   LDGSTS.E.BYPASS.128 [R5], desc[UR6][R2.64] ;
        /*0090*/                   LDGDEPBAR ;
.L_x_0:
        /*00a0*/                   LDS R8, [UR4+0x208] ;
        /*00b0*/                   EXIT ;
`, ""},
		{"copy by the first 33 threads", head + `
        /*0060*/                   ISETP.GT.U32.AND P1, PT, R0, 0x20, PT ;
        /*0070*/               @P1 BRA ` + "`" + `(.L_x_0) ;
        /*0080*/                   LDGSTS.E.BYPASS.128 [R5], desc[UR6][R2.64] ;
        /*0090*/                   LDGDEPBAR ;
.L_x_0:
        /*00a0*/                   LDS R8, [UR4+0x208] ;
        /*00b0*/                   EXIT ;
`, "unproved"},
		// The fall-through of @!P1 BRA is P1.
		{"copy by the other warps", head + `
        /*0060*/                   ISETP.GT.U32.AND P1, PT, R0, 0x1f, PT ;
        /*0070*/              @!P1 BRA ` + "`" + `(.L_x_0) ;
        /*0080*/                   LDGSTS.E.BYPASS.128 [R5], desc[UR6][R2.64] ;
        /*0090*/                   LDGDEPBAR ;
.L_x_0:
        /*00a0*/                   LDS R8, [UR4+0x208] ;
        /*00b0*/                   EXIT ;
`, "unproved"},
		{"copy on the taken side", head + `
        /*0060*/                   ISETP.GT.U32.AND P1, PT, R0, 0x1f, PT ;
        /*0070*/              @!P1 BRA ` + "`" + `(.L_x_0) ;
        /*0080*/                   BRA ` + "`" + `(.L_x_1) ;
.L_x_0:
        /*0090*/                   LDGSTS.E.BYPASS.128 [R5], desc[UR6][R2.64] ;
        /*00a0*/                   LDGDEPBAR ;
.L_x_1:
        /*00b0*/                   LDS R8, [UR4+0x208] ;
        /*00c0*/                   EXIT ;
`, ""},
		{"other warps exit", head + `
        /*0060*/                   ISETP.GT.U32.AND P0, PT, R0, 0x1f, PT ;
        /*0070*/               @P0 EXIT ;
        /*0080*/                   LDGSTS.E.BYPASS.128 [R5], desc[UR6][R2.64] ;
        /*0090*/                   LDGDEPBAR ;
        /*00a0*/                   LDS R8, [UR4+0x208] ;
        /*00b0*/                   EXIT ;
`, ""},
		{"first warp exits", head + `
        /*0060*/                   ISETP.LT.U32.AND P0, PT, R0, 0x20, PT ;
        /*0070*/               @P0 EXIT ;
        /*0080*/                   LDGSTS.E.BYPASS.128 [R5], desc[UR6][R2.64] ;
        /*0090*/                   LDGDEPBAR ;
        /*00a0*/                   LDS R8, [UR4+0x208] ;
        /*00b0*/                   EXIT ;
`, "unproved"},
		{"guarded copy", head + `
        /*0060*/                   ISETP.LT.U32.AND P0, PT, R0, 0x20, PT ;
        /*0070*/               @P0 LDGSTS.E.BYPASS.128 [R5], desc[UR6][R2.64] ;
        /*0080*/                   LDGDEPBAR ;
        /*0090*/                   LDS R8, [UR4+0x208] ;
        /*00a0*/                   EXIT ;
`, ""},
		// Only threads 34 and up read, from row 2 on.
		{"guarded read", head + `
        /*0060*/                   ISETP.GT.U32.AND P0, PT, R0, 0x21, PT ;
        /*0070*/                   LDGSTS.E.BYPASS.128 [UR4+0x10], desc[UR6][R2.64] ;
        /*0080*/                   LDGDEPBAR ;
        /*0090*/               @P0 LDS R8, [R5+-0x200] ;
        /*00a0*/                   EXIT ;
`, ""},
		// P2 = c || tid > 31: P2 false means tid <= 31.
		{"or chain", head + `
        /*0060*/                   ISETP.GT.U32.AND P1, PT, R0, 0x1f, PT ;
        /*0070*/                   LDG.E R7, desc[UR6][R2.64] ;
        /*0080*/                   ISETP.GE.OR P2, PT, R7, 0x5, P1 ;
        /*0090*/               @P2 BRA ` + "`" + `(.L_x_0) ;
        /*00a0*/                   LDGSTS.E.BYPASS.128 [R5], desc[UR6][R2.64] ;
        /*00b0*/                   LDGDEPBAR ;
.L_x_0:
        /*00c0*/                   LDS R8, [UR4+0x208] ;
        /*00d0*/                   EXIT ;
`, ""},
		// P2 true says nothing of tid.
		{"or chain taken", head + `
        /*0060*/                   ISETP.GT.U32.AND P1, PT, R0, 0x1f, PT ;
        /*0070*/                   LDG.E R7, desc[UR6][R2.64] ;
        /*0080*/                   ISETP.GE.OR P2, PT, R7, 0x5, !P1 ;
        /*0090*/              @!P2 BRA ` + "`" + `(.L_x_0) ;
        /*00a0*/                   LDGSTS.E.BYPASS.128 [R5], desc[UR6][R2.64] ;
        /*00b0*/                   LDGDEPBAR ;
.L_x_0:
        /*00c0*/                   LDS R8, [UR4+0x208] ;
        /*00d0*/                   EXIT ;
`, "unproved"},
		// The OR reads P1 before it writes it: P1 false means tid <= 31.
		{"or chain in place", head + `
        /*0060*/                   ISETP.GT.U32.AND P1, PT, R0, 0x1f, PT ;
        /*0070*/                   LDG.E R7, desc[UR6][R2.64] ;
        /*0080*/                   ISETP.GE.OR P1, PT, R7, 0x5, P1 ;
        /*0090*/               @P1 BRA ` + "`" + `(.L_x_0) ;
        /*00a0*/                   LDGSTS.E.BYPASS.128 [R5], desc[UR6][R2.64] ;
        /*00b0*/                   LDGDEPBAR ;
.L_x_0:
        /*00c0*/                   LDS R8, [UR4+0x208] ;
        /*00d0*/                   EXIT ;
`, ""},
		// P2 = c && tid < 32.
		{"and chain", head + `
        /*0060*/                   LDG.E R7, desc[UR6][R2.64] ;
        /*0070*/                   ISETP.GE.AND P3, PT, R7, 0x5, PT ;
        /*0080*/                   ISETP.LT.U32.AND P2, PT, R0, 0x20, P3 ;
        /*0090*/              @!P2 BRA ` + "`" + `(.L_x_0) ;
        /*00a0*/                   LDGSTS.E.BYPASS.128 [R5], desc[UR6][R2.64] ;
        /*00b0*/                   LDGDEPBAR ;
.L_x_0:
        /*00c0*/                   LDS R8, [UR4+0x208] ;
        /*00d0*/                   EXIT ;
`, ""},
		// P2 false says nothing of tid.
		{"and chain false", head + `
        /*0060*/                   LDG.E R7, desc[UR6][R2.64] ;
        /*0070*/                   ISETP.GE.AND P3, PT, R7, 0x5, PT ;
        /*0080*/                   ISETP.GE.U32.AND P2, PT, R0, 0x20, P3 ;
        /*0090*/               @P2 BRA ` + "`" + `(.L_x_0) ;
        /*00a0*/                   LDGSTS.E.BYPASS.128 [R5], desc[UR6][R2.64] ;
        /*00b0*/                   LDGDEPBAR ;
.L_x_0:
        /*00c0*/                   LDS R8, [UR4+0x208] ;
        /*00d0*/                   EXIT ;
`, "unproved"},
		// P1 = !(tid > 31), but a second destination is not followed.
		{"second destination", head + `
        /*0060*/                   ISETP.GT.U32.AND P0, P1, R0, 0x1f, PT ;
        /*0070*/              @!P1 BRA ` + "`" + `(.L_x_0) ;
        /*0080*/                   LDGSTS.E.BYPASS.128 [R5], desc[UR6][R2.64] ;
        /*0090*/                   LDGDEPBAR ;
.L_x_0:
        /*00a0*/                   LDS R8, [UR4+0x208] ;
        /*00b0*/                   EXIT ;
`, "unproved"},
		// P1 = 31 < tid.
		{"tid second", head + `
        /*0060*/                   MOV R9, 0x1f ;
        /*0070*/                   ISETP.LT.U32.AND P1, PT, R9, R0, PT ;
        /*0080*/               @P1 BRA ` + "`" + `(.L_x_0) ;
        /*0090*/                   LDGSTS.E.BYPASS.128 [R5], desc[UR6][R2.64] ;
        /*00a0*/                   LDGDEPBAR ;
.L_x_0:
        /*00b0*/                   LDS R8, [UR4+0x208] ;
        /*00c0*/                   EXIT ;
`, ""},
		// No tid is above 0xffffffff.
		{"unsigned compare", head + `
        /*0060*/                   ISETP.GT.U32.AND P1, PT, R0, -0x1, PT ;
        /*0070*/               @P1 BRA ` + "`" + `(.L_x_0) ;
        /*0080*/                   LDGSTS.E.BYPASS.128 [R5], desc[UR6][R2.64] ;
        /*0090*/                   LDGDEPBAR ;
.L_x_0:
        /*00a0*/                   LDS R8, [UR4+0x208] ;
        /*00b0*/                   EXIT ;
`, "unproved"},
		{"predicate rewritten", head + `
        /*0060*/                   ISETP.GT.U32.AND P1, PT, R0, 0x1f, PT ;
        /*0070*/                   LDG.E R7, desc[UR6][R2.64] ;
        /*0080*/                   LOP3.LUT P1, RZ, R7, 0x1, RZ, 0xc0, !PT ;
        /*0090*/               @P1 BRA ` + "`" + `(.L_x_0) ;
        /*00a0*/                   LDGSTS.E.BYPASS.128 [R5], desc[UR6][R2.64] ;
        /*00b0*/                   LDGDEPBAR ;
.L_x_0:
        /*00c0*/                   LDS R8, [UR4+0x208] ;
        /*00d0*/                   EXIT ;
`, "unproved"},
		// A thread that skips it keeps the old P1.
		{"guarded compare", head + `
        /*0060*/                   LDG.E R7, desc[UR6][R2.64] ;
        /*0070*/                   ISETP.GE.AND P3, PT, R7, 0x5, PT ;
        /*0080*/                   ISETP.GE.AND P1, PT, R7, 0x9, PT ;
        /*0090*/               @P3 ISETP.GT.U32.AND P1, PT, R0, 0x1f, PT ;
        /*00a0*/               @P1 BRA ` + "`" + `(.L_x_0) ;
        /*00b0*/                   LDGSTS.E.BYPASS.128 [R5], desc[UR6][R2.64] ;
        /*00c0*/                   LDGDEPBAR ;
.L_x_0:
        /*00d0*/                   LDS R8, [UR4+0x208] ;
        /*00e0*/                   EXIT ;
`, "unproved"},
		{"call between", head + `
        /*0060*/                   ISETP.GT.U32.AND P1, PT, R0, 0x1f, PT ;
        /*0070*/                   CALL.REL.NOINC ` + "`" + `(.L_x_9) ;
        /*0080*/                   S2R R0, SR_TID.X ;
        /*0090*/                   S2UR UR5, SR_CgaCtaId ;
        /*00a0*/                   UMOV UR4, 0x400 ;
        /*00b0*/                   ULEA UR4, UR5, UR4, 0x18 ;
        /*00c0*/                   LEA R5, R0, UR4, 0x4 ;
        /*00d0*/               @P1 BRA ` + "`" + `(.L_x_0) ;
        /*00e0*/                   LDGSTS.E.BYPASS.128 [R5], desc[UR6][R2.64] ;
        /*00f0*/                   LDGDEPBAR ;
.L_x_0:
        /*0100*/                   LDS R8, [UR4+0x208] ;
        /*0110*/                   EXIT ;
`, "unproved"},
		// A branch to the next instruction sends every thread there.
		{"branch to the next instruction", head + `
        /*0060*/                   ISETP.GT.U32.AND P1, PT, R0, 0x1f, PT ;
        /*0070*/               @P1 BRA ` + "`" + `(.L_x_0) ;
.L_x_0:
        /*0080*/                   LDGSTS.E.BYPASS.128 [R5], desc[UR6][R2.64] ;
        /*0090*/                   LDGDEPBAR ;
        /*00a0*/                   LDS R8, [UR4+0x208] ;
        /*00b0*/                   EXIT ;
`, "unproved"},
		// One way P1 says tid > 31, the other it holds a loaded bit.
		{"predicate known one way", head + `
        /*0060*/                   ULDC UR7, c[0x0][0x218] ;
        /*0070*/                   UISETP.GE.AND UP0, UPT, UR7, 0x1, UPT ;
        /*0080*/                   ISETP.GT.U32.AND P1, PT, R0, 0x1f, PT ;
        /*0090*/                   LDG.E R7, desc[UR6][R2.64] ;
        /*00a0*/                   BRA.U UP0, ` + "`" + `(.L_x_0) ;
        /*00b0*/                   LOP3.LUT P1, RZ, R7, 0x1, RZ, 0xc0, !PT ;
.L_x_0:
        /*00c0*/               @P1 BRA ` + "`" + `(.L_x_1) ;
        /*00d0*/                   LDGSTS.E.BYPASS.128 [R5], desc[UR6][R2.64] ;
        /*00e0*/                   LDGDEPBAR ;
.L_x_1:
        /*00f0*/                   LDS R8, [UR4+0x208] ;
        /*0100*/                   EXIT ;
`, "unproved"},
		// Thread 0 alone copies, row 0; the read is of row 1.
		{"copy by thread 0", head + `
        /*0060*/                   ISETP.EQ.U32.AND P0, PT, R0, RZ, PT ;
        /*0070*/              @!P0 BRA ` + "`" + `(.L_x_0) ;
        /*0080*/                   LDGSTS.E.BYPASS.128 [R5], desc[UR6][R2.64] ;
        /*0090*/                   LDGDEPBAR ;
.L_x_0:
        /*00a0*/                   LDS R8, [UR4+0x18] ;
        /*00b0*/                   EXIT ;
`, ""},
		{"copy by thread 0, not equal", head + `
        /*0060*/                   ISETP.NE.U32.AND P0, PT, R0, RZ, PT ;
        /*0070*/               @P0 BRA ` + "`" + `(.L_x_0) ;
        /*0080*/                   LDGSTS.E.BYPASS.128 [R5], desc[UR6][R2.64] ;
        /*0090*/                   LDGDEPBAR ;
.L_x_0:
        /*00a0*/                   LDS R8, [UR4+0x18] ;
        /*00b0*/                   EXIT ;
`, ""},
		// Both ways meet before the copy.
		{"copy after the join", head + `
        /*0060*/                   ISETP.GT.U32.AND P1, PT, R0, 0x1f, PT ;
        /*0070*/               @P1 BRA ` + "`" + `(.L_x_0) ;
        /*0080*/                   NOP ;
.L_x_0:
        /*0090*/                   LDGSTS.E.BYPASS.128 [R5], desc[UR6][R2.64] ;
        /*00a0*/                   LDGDEPBAR ;
        /*00b0*/                   LDS R8, [UR4+0x208] ;
        /*00c0*/                   EXIT ;
`, "unproved"},
		// P1 false means tid <= 31 one way, tid <= 15 the other.
		{"predicate set two ways", head + `
        /*0060*/                   ULDC UR7, c[0x0][0x218] ;
        /*0070*/                   UISETP.GE.AND UP0, UPT, UR7, 0x1, UPT ;
        /*0080*/                   ISETP.GT.U32.AND P1, PT, R0, 0x1f, PT ;
        /*0090*/                   BRA.U UP0, ` + "`" + `(.L_x_0) ;
        /*00a0*/                   ISETP.GT.U32.AND P1, PT, R0, 0xf, PT ;
.L_x_0:
        /*00b0*/               @P1 BRA ` + "`" + `(.L_x_1) ;
        /*00c0*/                   LDGSTS.E.BYPASS.128 [R5], desc[UR6][R2.64] ;
        /*00d0*/                   LDGDEPBAR ;
.L_x_1:
        /*00e0*/                   LDS R8, [UR4+0x108] ;
        /*00f0*/                   EXIT ;
`, "unproved"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := sass.ExtractEffects(parseListing(t, "k", tt.body), l)
			var mw *sass.MissingWaitError
			var uw *sass.UnprovedWaitError
			switch tt.want {
			case "":
				if err != nil {
					t.Fatal(err)
				}
			case "missing":
				if !errors.As(err, &mw) {
					t.Fatalf("err = %v, want a missing wait", err)
				}
			case "unproved":
				if !errors.As(err, &uw) {
					t.Fatalf("err = %v, want an unproved wait", err)
				}
			}
		})
	}
}

// TestAsyncReportStable checks that the copy an unproved read names does
// not change from run to run: here the other side of the divergent branch
// has copies in several blocks, and the lowest is named.
func TestAsyncReportStable(t *testing.T) {
	l := sass.ParamLayout{Base: 0x210, Size: 8, Params: ptrs(1)}
	body := `
        /*0000*/                   LDC.64 R2, c[0x0][0x210] ;
        /*0010*/                   S2R R0, SR_TID.X ;
        /*0020*/                   S2UR UR5, SR_CgaCtaId ;
        /*0030*/                   UMOV UR4, 0x400 ;
        /*0040*/                   ULEA UR4, UR5, UR4, 0x18 ;
        /*0050*/                   LEA R5, R0, UR4, 0x4 ;
        /*0060*/                   ISETP.GE.AND P0, PT, R0, 0x40, PT ;
        /*0070*/               @P0 BRA ` + "`" + `(.L_x_0) ;
        /*0080*/                   ISETP.GE.AND P1, PT, R0, 0x20, PT ;
        /*0090*/               @P1 BRA ` + "`" + `(.L_x_2) ;
        /*00a0*/                   LDGSTS.E.BYPASS.128 [R5], desc[UR6][R2.64] ;
        /*00b0*/                   BRA ` + "`" + `(.L_x_3) ;
.L_x_2:
        /*00c0*/                   LDGSTS.E.BYPASS.128 [R5+0x10], desc[UR6][R2.64] ;
.L_x_3:
        /*00d0*/                   LDGSTS.E.BYPASS.128 [R5+0x20], desc[UR6][R2.64] ;
        /*00e0*/                   LDGDEPBAR ;
        /*00f0*/                   BRA ` + "`" + `(.L_x_1) ;
.L_x_0:
        /*0100*/                   LDS.128 R8, [R5+0x4000] ;
.L_x_1:
        /*0110*/                   EXIT ;
`
	var first string
	for i := range 50 {
		_, err := sass.ExtractEffects(parseListing(t, "k", body), l)
		var uw *sass.UnprovedWaitError
		if !errors.As(err, &uw) {
			t.Fatalf("err = %v, want an unproved wait", err)
		}
		if uw.Copy != 0xa0 {
			t.Errorf("run %d: names the copy at %#x, want the first, 0xa0", i, uw.Copy)
		}
		if i == 0 {
			first = err.Error()
		} else if err.Error() != first {
			t.Fatalf("run %d: %v, run 0: %v", i, err, first)
		}
	}
}

// TestAsyncWidths checks a copy and a read of different widths at a range
// of offsets from one uniform base, in both orders: a read narrower than
// the copy and one wider. They race exactly when their bytes meet.
func TestAsyncWidths(t *testing.T) {
	l := sass.ParamLayout{Base: 0x210, Size: 8, Params: ptrs(1)}
	copies := []struct {
		op    string
		width int
	}{{"LDGSTS.E", 4}, {"LDGSTS.E.64", 8}, {"LDGSTS.E.BYPASS.128", 16}}
	reads := []struct {
		op    string
		width int
	}{{"LDS.U8", 1}, {"LDS.U16", 2}, {"LDS", 4}, {"LDS.64", 8}, {"LDS.128", 16}}
	for _, cp := range copies {
		for _, rd := range reads {
			for off := -20; off <= 20; off += 2 {
				body := fmt.Sprintf(`
        /*0000*/                   LDC.64 R2, c[0x0][0x210] ;
        /*0010*/                   S2UR UR5, SR_CgaCtaId ;
        /*0020*/                   UMOV UR4, 0x400 ;
        /*0030*/                   ULEA UR4, UR5, UR4, 0x18 ;
        /*0040*/                   MOV R6, UR4 ;
        /*0050*/                   %s [R6+0x40], desc[UR6][R2.64] ;
        /*0060*/                   LDGDEPBAR ;
        /*0070*/                   %s R8, [R6+%#x] ;
        /*0080*/                   EXIT ;
`, cp.op, rd.op, 0x40+off)
				meet := off < cp.width && -off < rd.width
				_, err := sass.ExtractEffects(parseListing(t, "k", body), l)
				var mw *sass.MissingWaitError
				switch {
				case meet && !errors.As(err, &mw):
					t.Errorf("%s at +0x40, %s at %+d: err = %v, want a missing wait", cp.op, rd.op, off, err)
				case !meet && err != nil:
					t.Errorf("%s at +0x40, %s at %+d: err = %v, want none", cp.op, rd.op, off, err)
				}
			}
		}
	}
}

func TestSharedMaskedOr(t *testing.T) {
	const body = `
        /*0000*/ S2R R0, SR_TID.X ;
        /*0010*/ LOP3.LUT R5, R0, 0x60, RZ, 0xc0, !PT ;
        /*0020*/ LOP3.LUT R10, R0, 0x1f, RZ, 0xc0, !PT ;
        /*0030*/ LOP3.LUT R0, R5.reuse, 0x1f, R0, 0xf8, !PT ;
        /*0040*/ ISETP.GT.U32.AND P0, PT, R10, 0xf, PT ;
        /*0050*/ MOV R5, 0x600 ;
        /*0060*/ LEA R0, R0, R5, 0x2 ;
        /*0070*/ @!P0 LDS R7, [R0+0x40] ;
        /*0080*/ EXIT ;
`
	for _, tt := range []struct {
		name, from, to string
		want           sass.SharedVerdict
	}{
		{"last word", "", "", sass.SharedInBounds},
		{"shifted read", "0x40]", "0x44]", sass.SharedOutOfBounds},
		{"wider read", "LDS R7", "LDS.64 R6", sass.SharedOutOfBounds},
		{"reversed guard", "@!P0", "@P0", sass.SharedOutOfBounds},
		{"overlap", "0x60", "0x61", sass.SharedUnknown},
	} {
		t.Run(tt.name, func(t *testing.T) {
			s := strings.Replace(body, tt.from, tt.to, 1)
			got, err := sass.CheckSharedBounds(parseListing(t, "k", s), sass.SharedLimit{Bytes: 0x800, BlockX: 128})
			if err != nil {
				t.Fatal(err)
			}
			if len(got) != 1 || got[0].Verdict != tt.want {
				t.Fatalf("got %v, want %s", got, tt.want)
			}
		})
	}
}
