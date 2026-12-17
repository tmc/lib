package sass_test

import (
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"reflect"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/sass"
)

func readCubin(t *testing.T, name string) *sass.CubinImage {
	t.Helper()
	text, err := os.ReadFile(name)
	if err != nil {
		t.Fatal(err)
	}
	b, err := hex.DecodeString(strings.Join(strings.Fields(string(text)), ""))
	if err != nil {
		t.Fatal(err)
	}
	im, err := sass.OpenCubin(b)
	if err != nil {
		t.Fatal(err)
	}
	return im
}

func readListing(t *testing.T, name string) *sass.Disassembly {
	t.Helper()
	text, err := os.ReadFile(name)
	if err != nil {
		t.Fatal(err)
	}
	d, err := sass.ParseString(string(text))
	if err != nil {
		t.Fatal(err)
	}
	return d
}

// TestParamLayout reads the layouts of the two kernels in effects-sm90.cu,
// whose signatures are scale(float *, const float *, float) and
// fill(int *, int).
func TestParamLayout(t *testing.T) {
	im := readCubin(t, "testdata/effects-sm90.cubin.hex")
	for _, tt := range []struct {
		kernel string
		want   sass.ParamLayout
	}{
		{"_Z5scalePfPKff", sass.ParamLayout{Base: 0x210, Size: 20, Params: []sass.Param{{0, 0, 8}, {1, 8, 8}, {2, 16, 4}}}},
		{"fill", sass.ParamLayout{Base: 0x210, Size: 12, Params: []sass.Param{{0, 0, 8}, {1, 8, 4}}}},
	} {
		got, err := im.ParamLayout(tt.kernel)
		if err != nil {
			t.Errorf("ParamLayout(%s): %v", tt.kernel, err)
			continue
		}
		if !reflect.DeepEqual(got, tt.want) {
			t.Errorf("ParamLayout(%s) = %+v, want %+v", tt.kernel, got, tt.want)
		}
	}
	if _, err := im.ParamLayout("missing"); err == nil {
		t.Error("ParamLayout(missing) succeeded")
	}
}

type pa = sass.ParamAccess

// alignOnly returns ps without MinAlign and Checked, which
// TestExtractEffectsAlignCheck covers.
func alignOnly(ps []pa) []pa {
	if ps == nil {
		return nil
	}
	out := make([]pa, len(ps))
	for i, p := range ps {
		p.MinAlign, p.Checked = 0, 0
		out[i] = p
	}
	return out
}

func ptrs(n int) []sass.Param {
	var ps []sass.Param
	for i := range n {
		ps = append(ps, sass.Param{Ordinal: i, Offset: 8 * i, Size: 8})
	}
	return ps
}

// TestExtractEffectsFixtures checks the effects read from real nvdisasm
// listings against the kernels' sources. The expected alignments come from
// the source types: a float4 access needs 16 bytes, a block_q8_0 two.
func TestExtractEffectsFixtures(t *testing.T) {
	sm90 := readCubin(t, "testdata/effects-sm90.cubin.hex")
	layout := func(kernel string) sass.ParamLayout {
		l, err := sm90.ParamLayout(kernel)
		if err != nil {
			t.Fatal(err)
		}
		return l
	}
	ds4 := func(n int) sass.ParamLayout {
		return sass.ParamLayout{Base: 0x210, Size: 8*n + 12, Params: ptrs(n)}
	}
	sm121 := sass.ParamLayout{Base: 0x380}
	tests := []struct {
		listing, kernel string
		layout          sass.ParamLayout
		want            []pa
		globals         int
	}{
		{"effects-sm90.sass", "fill", layout("fill"), []pa{{Offset: 0, Write: true, Accesses: 1, Align: 4, Extent: -1}}, 0},
		{"effects-sm90.sass", "_Z5scalePfPKff", layout("_Z5scalePfPKff"), []pa{
			{Offset: 0, Write: true, Accesses: 1, Align: 4, Extent: -1},
			{Offset: 8, Read: true, Accesses: 1, Align: 4, Extent: -1},
		}, 0},
		// A pointer read from expert_ids[slot] through IMAD.U32 and
		// UIMAD.WIDE, and a weight pointer advanced around a loop.
		{"effects-sm90-ds4.sass", "ds4_moe_expert_dispatch", ds4(4), []pa{
			{Offset: 0, Read: true, Accesses: 29, Align: 4, Extent: -1},
			{Offset: 8, Read: true, Accesses: 29, Align: 4, Extent: -1},
			{Offset: 16, Write: true, Accesses: 1, Align: 4, Extent: -1},
			{Offset: 24, Read: true, Accesses: 1, Align: 4, Extent: -1},
		}, 0},
		{"effects-sm90-ds4.sass", "ds4_q8_0_matvec", ds4(3), []pa{
			{Offset: 0, Read: true, Accesses: 10, Align: 2, Extent: -1},
			{Offset: 8, Read: true, Accesses: 5, Align: 4, Extent: -1},
			{Offset: 16, Write: true, Accesses: 1, Align: 4, Extent: -1},
		}, 0},
		{"effects-sm90-ds4.sass", "ds4_iq2_scalar", ds4(3), []pa{
			{Offset: 0, Read: true, Accesses: 1, Align: 4, Extent: -1},
			{Offset: 8, Read: true, Accesses: 16, Align: 1, Extent: -1},
			{Offset: 16, Write: true, Accesses: 1, Align: 4, Extent: -1},
		}, 0},
		{"effects-sm90-ds4.sass", "ds4_smem_stage_matvec", ds4(3), []pa{
			{Offset: 0, Read: true, Accesses: 5, Align: 4, Extent: -1},
			{Offset: 8, Read: true, Accesses: 5, Align: 16, Extent: -1},
			{Offset: 16, Write: true, Accesses: 1, Align: 4, Extent: -1},
		}, 0},
		// SwiGLU calls a division subroutine inside its loop.
		{"effects-sm121.sass", "SwiGLU", sm121, []pa{
			{Offset: 0, Read: true, Accesses: 2, Align: 16, Extent: -1},
			{Offset: 8, Read: true, Accesses: 2, Align: 16, Extent: -1},
			{Offset: 16, Write: true, Accesses: 2, Align: 16, Extent: -1},
		}, 0},
		{"effects-sm121.sass", "LinearGEMV", sm121, []pa{
			{Offset: 0, Read: true, Accesses: 6, Align: 16, Extent: -1},
			{Offset: 8, Read: true, Accesses: 6, Align: 16, Extent: -1},
			{Offset: 16, Read: true, Accesses: 1, Align: 4, Extent: -1},
			{Offset: 24, Write: true, Accesses: 1, Align: 4, Extent: -1},
		}, 0},
		// *token_id is the one access at a constant offset.
		{"effects-sm121.sass", "EmbeddingLookup", sm121, []pa{
			{Offset: 0, Read: true, Accesses: 2, Align: 16, Extent: -1},
			{Offset: 8, Read: true, Accesses: 1, Align: 4, Extent: 4},
			{Offset: 16, Write: true, Accesses: 2, Align: 16, Extent: -1},
		}, 0},
		// The output pointer is chosen by predicated LDC.64s, one per
		// projection. This listing predates the bias parameters in
		// forward.cu: out_q, out_k and out_v sit at 40, 48 and 56.
		{"effects-sm121.sass", "FusedRMSNormQKV", sm121, []pa{
			{Offset: 0, Read: true, Accesses: 20, Align: 16, Extent: -1},
			{Offset: 8, Read: true, Accesses: 10, Align: 16, Extent: -1},
			{Offset: 16, Read: true, Accesses: 10, Align: 16, Extent: -1},
			{Offset: 24, Read: true, Accesses: 10, Align: 16, Extent: -1},
			{Offset: 32, Read: true, Accesses: 10, Align: 16, Extent: -1},
			{Offset: 40, Write: true, Accesses: 1, Align: 4, Extent: -1},
			{Offset: 48, Write: true, Accesses: 1, Align: 4, Extent: -1},
			{Offset: 56, Write: true, Accesses: 1, Align: 4, Extent: -1},
		}, 0},
	}
	listings := map[string]*sass.Disassembly{}
	for _, tt := range tests {
		t.Run(tt.kernel, func(t *testing.T) {
			d := listings[tt.listing]
			if d == nil {
				d = readListing(t, "testdata/"+tt.listing)
				listings[tt.listing] = d
			}
			fn := d.Function(tt.kernel)
			if fn == nil {
				t.Fatalf("%s has no %s", tt.listing, tt.kernel)
			}
			e, err := sass.ExtractEffects(fn, tt.layout)
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(alignOnly(e.Params), tt.want) {
				t.Errorf("Params =\n%+v\nwant\n%+v", e.Params, tt.want)
			}
			if len(e.Unresolved) != 0 || e.Globals != tt.globals {
				t.Errorf("Unresolved = %#x, Globals = %d; want none, %d", e.Unresolved, e.Globals, tt.globals)
			}
		})
	}
}

// TestExtractEffectsDataflow covers the address forms the fixtures lack.
func TestExtractEffectsDataflow(t *testing.T) {
	l := sass.ParamLayout{Base: 0x210, Size: 20, Params: []sass.Param{{0, 0, 8}, {1, 8, 8}, {2, 16, 4}}}
	tests := []struct {
		name, body string
		want       []pa
		unresolved int
		globals    int
	}{
		{"constant", `
        /*0000*/                   LDC.64 R2, c[0x0][0x210] ;
        /*0010*/                   LDG.E.128 R4, desc[UR4][R2.64+0x8] ;
        /*0020*/                   LDG.E.64 R8, desc[UR4][R2.64+0x30] ;
        /*0030*/                   EXIT ;
`, []pa{{Offset: 0, Read: true, Accesses: 2, Align: 8, Extent: 0x38}}, 0, 0},
		{"lo hi add", `
        /*0000*/                   LDCU.128 UR4, c[0x0][0x210] ;
        /*0010*/                   IADD3 R2, P0, R0, UR6, RZ ;
        /*0020*/                   IADD3.X R3, RZ, UR7, RZ, P0, !PT ;
        /*0030*/                   STG.E.64 desc[UR8][R2.64], R4 ;
        /*0040*/                   EXIT ;
`, []pa{{Offset: 8, Write: true, Accesses: 1, Align: 8, Extent: -1}}, 0, 0},
		// The scalar at offset 16 is no pointer, so the index register
		// loaded from it does not hide the base.
		{"scalar index", `
        /*0000*/                   LDC R9, c[0x0][0x220] ;
        /*0010*/                   LDC.64 R2, c[0x0][0x218] ;
        /*0020*/                   IMAD.WIDE R2, R9, 0x4, R2 ;
        /*0030*/                   ATOMG.E.ADD.STRONG.GPU PT, R5, desc[UR4][R2.64], R7 ;
        /*0040*/                   EXIT ;
`, []pa{{Offset: 8, Read: true, Write: true, Accesses: 1, Align: 4, Extent: -1}}, 0, 0},
		{"scalar add", `
        /*0000*/                   LDC R9, c[0x0][0x220] ;
        /*0010*/                   LDC.64 R2, c[0x0][0x218] ;
        /*0020*/                   IADD3 R4, P0, R2, R9, RZ ;
        /*0030*/                   IADD3.X R5, RZ, R3, RZ, P0, !PT ;
        /*0040*/                   LDG.E R6, desc[UR4][R4.64] ;
        /*0050*/                   EXIT ;
`, []pa{{Offset: 8, Read: true, Accesses: 1, Align: 4, Extent: -1}}, 0, 0},
		{"pointer from memory", `
        /*0000*/                   LDC.64 R2, c[0x0][0x210] ;
        /*0010*/                   LDG.E.64 R4, desc[UR4][R2.64] ;
        /*0020*/                   LDG.E R6, desc[UR4][R4.64] ;
        /*0030*/                   EXIT ;
`, []pa{{Offset: 0, Read: true, Accesses: 1, Align: 8, Extent: 8}}, 1, 0},
		{"module global", `
        /*0000*/                   LDCU.64 UR10, c[0x4][URZ] ;
        /*0010*/                   MOV.64 R6, UR10 ;
        /*0020*/                   LDG.E.CONSTANT R15, desc[UR8][R6.64] ;
        /*0030*/                   EXIT ;
`, nil, 0, 1},
		{"two parameters merged", `
        /*0000*/                   ISETP.NE.AND P0, PT, R0, RZ, PT ;
        /*0010*/                   LDC.64 R2, c[0x0][0x210] ;
        /*0020*/               @P0 BRA ` + "`" + `(.L_x_0) ;
        /*0030*/                   LDC.64 R2, c[0x0][0x218] ;
.L_x_0:
        /*0040*/                   LDG.E R4, desc[UR4][R2.64] ;
        /*0050*/                   EXIT ;
`, nil, 1, 0},
		// A predicated definition holds only under its own guard.
		{"guarded", `
        /*0000*/                   ISETP.NE.AND P0, PT, R0, RZ, PT ;
        /*0010*/              @!P0 LDC.64 R2, c[0x0][0x218] ;
        /*0020*/              @!P0 STG.E desc[UR4][R2.64], R4 ;
        /*0030*/                   STG.E desc[UR4][R2.64], R4 ;
        /*0040*/                   ISETP.NE.AND P0, PT, R1, RZ, PT ;
        /*0050*/              @!P0 STG.E desc[UR4][R2.64], R4 ;
        /*0060*/                   EXIT ;
`, []pa{{Offset: 8, Write: true, Accesses: 1, Align: 4, Extent: 4}}, 2, 0},
		// The subroutine redefines R2 and keeps R4, and its own access
		// sees the caller's R4.
		{"call inside", `
        /*0000*/                   LDC.64 R2, c[0x0][0x210] ;
        /*0010*/                   LDC.64 R4, c[0x0][0x218] ;
        /*0020*/                   CALL.REL.NOINC ` + "`" + `($k$sub) ;
        /*0030*/                   LDG.E R6, desc[UR4][R2.64] ;
        /*0040*/                   STG.E desc[UR4][R4.64], R6 ;
        /*0050*/                   EXIT ;
$k$sub:
        /*0060*/                   LDG.E R7, desc[UR4][R4.64+0x4] ;
        /*0070*/                   MOV R2, 0x1 ;
        /*0080*/                   RET.REL.NODEC R20 ` + "`" + `(k) ;
`, []pa{{Offset: 8, Read: true, Write: true, Accesses: 2, Align: 4, Extent: 8}}, 1, 0},
		{"call outside", `
        /*0000*/                   LDC.64 R2, c[0x0][0x210] ;
        /*0010*/                   CALL.ABS.NOINC R4 ;
        /*0020*/                   LDG.E R4, desc[UR4][R2.64] ;
        /*0030*/                   EXIT ;
`, nil, 1, 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			e, err := sass.ExtractEffects(parseListing(t, "k", tt.body), l)
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(alignOnly(e.Params), tt.want) {
				t.Errorf("Params =\n%+v\nwant\n%+v", e.Params, tt.want)
			}
			if len(e.Unresolved) != tt.unresolved || e.Globals != tt.globals {
				t.Errorf("Unresolved = %#x, Globals = %d; want %d, %d", e.Unresolved, e.Globals, tt.unresolved, tt.globals)
			}
		})
	}
}

// TestExtractEffectsAsync checks the wait rule on the copy pattern ptxas
// emits for cp.async, cp.async.commit_group and cp.async.wait_group.
func TestExtractEffectsAsync(t *testing.T) {
	l := sass.ParamLayout{Base: 0x210, Size: 8, Params: ptrs(1)}
	copy := `
        /*0000*/                   LDC.64 R2, c[0x0][0x210] ;
        /*0010*/                   LDGSTS.E.BYPASS.128 [R5], desc[UR6][R2.64] ;
`
	tests := []struct {
		name, body  string
		copies      int
		waits       int
		use, copyAt uint64 // a MissingWaitError's addresses, or zero
	}{
		{"wait", copy + `
        /*0020*/                   LDGDEPBAR ;
        /*0030*/                   DEPBAR.LE SB0, 0x0 ;
        /*0040*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0050*/                   LDS.128 R8, [R5] ;
        /*0060*/                   EXIT ;
`, 1, 1, 0, 0},
		{"no wait", copy + `
        /*0020*/                   LDGDEPBAR ;
        /*0030*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0040*/                   LDS.128 R8, [R5] ;
        /*0050*/                   EXIT ;
`, 0, 0, 0x40, 0x10},
		// DEPBAR waits for committed groups only.
		{"no commit", copy + `
        /*0020*/                   DEPBAR.LE SB0, 0x0 ;
        /*0030*/                   LDSM.16.M88.4 R8, [R5] ;
        /*0040*/                   EXIT ;
`, 0, 0, 0x30, 0x10},
		{"wait on one path", copy + `
        /*0020*/                   LDGDEPBAR ;
        /*0030*/                   ISETP.NE.AND P0, PT, R0, RZ, PT ;
        /*0040*/               @P0 BRA ` + "`" + `(.L_x_0) ;
        /*0050*/                   DEPBAR.LE SB0, 0x0 ;
.L_x_0:
        /*0060*/                   LDS R8, [R5] ;
        /*0070*/                   EXIT ;
`, 0, 0, 0x60, 0x10},
		{"mbarrier", copy + `
        /*0020*/                   ARRIVES.LDGSTSBAR.64.TRANSCNT [UR4] ;
.L_x_0:
        /*0030*/                   SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR4], R6 ;
        /*0040*/              @!P0 BRA ` + "`" + `(.L_x_0) ;
        /*0050*/                   LDS R8, [R5] ;
        /*0060*/                   EXIT ;
`, 1, 1, 0, 0},
		{"mbarrier no wait", copy + `
        /*0020*/                   ARRIVES.LDGSTSBAR.64.TRANSCNT [UR4] ;
        /*0030*/                   LDS R8, [R5] ;
        /*0040*/                   EXIT ;
`, 0, 0, 0x30, 0x10},
		// The path with the wait reaches the read first.
		{"wait on the shorter path", copy + `
        /*0020*/                   LDGDEPBAR ;
        /*0030*/                   ISETP.NE.AND P0, PT, R0, RZ, PT ;
        /*0040*/               @P0 BRA ` + "`" + `(.L_x_1) ;
        /*0050*/                   DEPBAR.LE SB0, 0x0 ;
        /*0060*/                   BRA ` + "`" + `(.L_x_0) ;
.L_x_1:
        /*0070*/                   NOP ;
        /*0080*/                   BRA ` + "`" + `(.L_x_2) ;
.L_x_2:
        /*0090*/                   NOP ;
        /*00a0*/                   BRA ` + "`" + `(.L_x_0) ;
.L_x_0:
        /*00b0*/                   LDS R8, [R5] ;
        /*00c0*/                   EXIT ;
`, 0, 0, 0xb0, 0x10},
		// A partial wait completes the first group. The other group
		// writes a disjoint range. Use a known base across all threads.
		{"pipeline", strings.ReplaceAll(copy, "R5", "RZ") + `
        /*0020*/                   LDGDEPBAR ;
.L_x_0:
        /*0030*/                   LDGSTS.E.BYPASS.128 [RZ+0x10], desc[UR6][R2.64+0x10] ;
        /*0040*/                   LDGDEPBAR ;
        /*0050*/                   DEPBAR.LE SB0, 0x1 ;
        /*0060*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0070*/                   LDS R8, [RZ] ;
        /*0080*/                   ISETP.NE.AND P0, PT, R0, RZ, PT ;
        /*0090*/               @P0 BRA ` + "`" + `(.L_x_0) ;
        /*00a0*/                   EXIT ;
`, 2, 1, 0, 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			e, err := sass.ExtractEffects(parseListing(t, "k", tt.body), l)
			if tt.use != 0 {
				var mw *sass.MissingWaitError
				if !errors.As(err, &mw) || mw.Use != tt.use || mw.Copy != tt.copyAt {
					t.Fatalf("err = %v, want a missing wait for the copy at %#x before %#x", err, tt.copyAt, tt.use)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if e.AsyncCopies != tt.copies || e.Waits != tt.waits {
				t.Errorf("AsyncCopies, Waits = %d, %d; want %d, %d", e.AsyncCopies, e.Waits, tt.copies, tt.waits)
			}
			if want := []pa{{Offset: 0, Read: true, Accesses: tt.copies, Align: 16, Extent: e.Params[0].Extent}}; !reflect.DeepEqual(alignOnly(e.Params), want) {
				t.Errorf("Params = %+v, want %+v", e.Params, want)
			}
		})
	}
}

func TestParamBase(t *testing.T) {
	for _, tt := range []struct {
		target string
		want   int
	}{
		{"sm_89", 0x160}, {"sm_90a", 0x210}, {"sm_100a", 0x380}, {"sm_121", 0x380},
	} {
		if got, err := sass.ParamBase(tt.target); err != nil || got != tt.want {
			t.Errorf("ParamBase(%s) = %#x, %v; want %#x", tt.target, got, err, tt.want)
		}
	}
	if _, err := sass.ParamBase("compute_90"); err == nil {
		t.Error("ParamBase(compute_90) succeeded")
	}
}

// alignDispatch copies in to out with a 16-byte vector path taken only
// when both pointers are 16-byte aligned, and a scalar path otherwise, as
// StoreKVCache in examples/llama-infer/forward.cu does. With check false
// the test of the low bits is gone and the vector path is unconditional.
func alignDispatch(check bool) string {
	test := []string{"LOP3.LUT P0, RZ, R0, 0xf, RZ, 0xc0, !PT"}
	if !check {
		// Low bits computed into a register, and a predicate from a
		// mask that is not a low mask: neither is an alignment test.
		test = []string{"LOP3.LUT R6, R0, R2, 0xf, RZ, 0xc0, !PT", "LOP3.LUT P0, RZ, R0, 0x10, RZ, 0xc0, !PT"}
	}
	code := append([]string{"LDC.64 R2, c[0x0][0x210]", "LDC.64 R4, c[0x0][0x218]", "LOP3.LUT R0, R2, R4, RZ, 0xfc, !PT"}, test...)
	code = append(code, "@P0 BRA `(.L_x_0)", "LDG.E.128 R8, desc[UR4][R2.64]", "STG.E.128 desc[UR4][R4.64], R8", "EXIT",
		".L_x_0:", "LDG.E R8, desc[UR4][R2.64]", "STG.E desc[UR4][R4.64], R8", "EXIT")
	var b strings.Builder
	b.WriteString(".section .text.copy,\"ax\",@progbits\n.text.copy:\n")
	addr := 0
	for _, c := range code {
		if strings.HasSuffix(c, ":") {
			b.WriteString(c + "\n")
			continue
		}
		fmt.Fprintf(&b, "        /*%04x*/                   %s ;\n", addr, c)
		addr += 16
	}
	return b.String()
}

func TestExtractEffectsAlignCheck(t *testing.T) {
	layout := sass.ParamLayout{Base: 0x210, Size: 16, Params: ptrs(2)}
	for _, tt := range []struct {
		name     string
		check    bool
		checked  int
		required int
	}{
		{"checked at run time", true, 16, 4},
		{"unchecked", false, 0, 16},
	} {
		t.Run(tt.name, func(t *testing.T) {
			d, err := sass.ParseString(alignDispatch(tt.check))
			if err != nil {
				t.Fatal(err)
			}
			e, err := sass.ExtractEffects(d.Function("copy"), layout)
			if err != nil {
				t.Fatal(err)
			}
			if len(e.Params) != 2 {
				t.Fatalf("Params = %+v, want two", e.Params)
			}
			for _, p := range e.Params {
				if p.Align != 16 || p.MinAlign != 4 || p.Checked != tt.checked || p.Required() != tt.required {
					t.Errorf("param %d: Align %d MinAlign %d Checked %d Required %d; want 16, 4, %d, %d",
						p.Offset, p.Align, p.MinAlign, p.Checked, p.Required(), tt.checked, tt.required)
				}
			}
		})
	}
}

// A partial wait may leave the newest group in flight. A CTA barrier
// publishes completed copies but does not wait for outstanding ones.
func TestAsyncPartialWait(t *testing.T) {
	l := sass.ParamLayout{Base: 0x210, Size: 8, Params: ptrs(1)}
	for _, tt := range []struct {
		name, commit, wait, read string
		safe                     bool
	}{
		{"older", "LDGDEPBAR", "DEPBAR.LE SB0, 0x1", "RZ", true},
		{"unknown cross-thread base", "LDGDEPBAR", "DEPBAR.LE SB0, 0x1", "R5", false},
		{"newest", "LDGDEPBAR", "DEPBAR.LE SB0, 0x1", "RZ+0x10", false},
		{"both pending", "LDGDEPBAR", "DEPBAR.LE SB0, 0x2", "RZ", false},
		{"drained", "LDGDEPBAR", "DEPBAR.LE SB0, 0x0", "RZ+0x10", true},
		{"other scoreboard", "LDGDEPBAR", "DEPBAR.LE SB1, 0x0", "RZ", false},
		{"conditional wait", "LDGDEPBAR", "@P0 DEPBAR.LE SB0, 0x0", "RZ", false},
		{"conditional commit", "@P0 LDGDEPBAR", "DEPBAR.LE SB0, 0x1", "RZ", false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			body := fmt.Sprintf(`
 /*0000*/ LDC.64 R2, c[0x0][0x210] ;
 /*0010*/ LDGSTS.E.BYPASS.128 [RZ], desc[UR6][R2.64] ;
 /*0020*/ LDGDEPBAR ;
 /*0030*/ LDGSTS.E.BYPASS.128 [RZ+0x10], desc[UR6][R2.64+0x10] ;
 /*0040*/ %s ;
 /*0050*/ %s ;
 /*0060*/ BAR.SYNC.DEFER_BLOCKING 0x0 ;
 /*0070*/ LDS R8, [%s] ;
 /*0080*/ EXIT ;
`, tt.commit, tt.wait, tt.read)
			if tt.read == "R5" {
				body = strings.ReplaceAll(body, "RZ", "R5")
			}
			_, err := sass.ExtractEffects(parseListing(t, "k", body), l)
			if tt.safe {
				if err != nil {
					t.Fatal(err)
				}
			} else {
				var mw *sass.MissingWaitError
				var uw *sass.UnprovedWaitError
				if !errors.As(err, &mw) && !errors.As(err, &uw) {
					t.Fatalf("got %v, want missing or unproved wait", err)
				}
			}
		})
	}
}
