package sass_test

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/sass"
)

// sharedIndexed stores s[threadIdx.x] into a float array in the window of
// the CTA's cluster rank, as ptxas writes it for sm_90 and later.
const sharedIndexed = `
        /*0000*/                   S2R R0, SR_TID.X ;
        /*0010*/                   S2UR UR4, SR_CgaCtaId ;
        /*0020*/                   UMOV UR5, 0x400 ;
        /*0030*/                   ULEA UR5, UR4, UR5, 0x18 ;
        /*0040*/                   LEA R2, R0, UR5, 0x2 ;
        /*0050*/                   STS [R2], R3 ;
        /*0060*/                   LDS R4, [R2+0x10] ;
        /*0070*/                   LDS.128 R8, [UR5+0xf90] ;
        /*0080*/                   EXIT ;
`

func TestCheckSharedBounds(t *testing.T) {
	// float s[1000] after the 1 KB reserved: .nv.shared.k is 0x13a0.
	const size = 0x400 + 4000
	tests := []struct {
		name string
		body string
		lim  sass.SharedLimit
		want []sass.SharedVerdict
	}{
		{
			name: "warp index shared store",
			body: `
        /*0000*/                   S2R R0, SR_TID.X ;
        /*0010*/                   SHF.R.U32.HI R5, RZ, 0x5, R0 ;
        /*0020*/                   LOP3.LUT R4, R0, 0x1f, RZ, 0xc0, !PT ;
        /*0030*/                   ISETP.NE.U32.AND P0, PT, R4, RZ, PT ;
        /*0040*/              @!P0 S2R R10, SR_CgaCtaId ;
        /*0050*/              @!P0 MOV R9, 0x400 ;
        /*0060*/              @!P0 LEA R12, R10, R9, 0x18 ;
        /*0070*/              @!P0 IMAD R12, R5, 0x4, R12 ;
        /*0080*/              @!P0 STS [R12], R9 ;
        /*0090*/              @!P0 STS [R12+0x4], R9 ;
        /*00a0*/                   EXIT ;
`,
			lim:  sass.SharedLimit{Bytes: 0x440, BlockX: 512},
			want: []sass.SharedVerdict{sass.SharedInBounds, sass.SharedOutOfBounds},
		},
		{
			name: "lane index from dual-destination LOP3",
			body: `
        /*0000*/                   S2R R0, SR_TID.X ;
        /*0010*/                   LOP3.LUT P0, R6, R0, 0x1f, RZ, 0xc0, !PT ;
        /*0020*/                   ISETP.GT.U32.AND P0, PT, R6, 0xf, PT ;
        /*0030*/              @!P0 S2R R8, SR_CgaCtaId ;
        /*0040*/              @!P0 MOV R5, 0x400 ;
        /*0050*/              @!P0 LEA R7, R8, R5, 0x18 ;
        /*0060*/              @!P0 IMAD R7, R6, 0x4, R7 ;
        /*0070*/              @!P0 LDS R5, [R7] ;
        /*0080*/              @!P0 LDS R5, [R7+0x4] ;
        /*0090*/                   EXIT ;
`,
			lim:  sass.SharedLimit{Bytes: 0x440, BlockX: 512},
			want: []sass.SharedVerdict{sass.SharedInBounds, sass.SharedOutOfBounds},
		},
		{
			name: "masked shifted thread index",
			body: `
        /*0000*/                   S2R R2, SR_TID.X ;
        /*0010*/                   S2R R14, SR_CgaCtaId ;
        /*0020*/                   MOV R9, 0x400 ;
        /*0030*/                   SHF.R.U32.HI R7, RZ, 0x3, R2 ;
        /*0040*/                   LOP3.LUT R7, R7, 0x1ffffffc, RZ, 0xc0, !PT ;
        /*0050*/                   LEA R10, R14, R9, 0x18 ;
        /*0060*/                   IADD3 R7, R7, R10, RZ ;
        /*0070*/                   STS [R7], R6 ;
        /*0080*/                   STS [R7+0x4], R6 ;
        /*0090*/                   EXIT ;
`,
			lim:  sass.SharedLimit{Bytes: 0x440, BlockX: 512},
			want: []sass.SharedVerdict{sass.SharedInBounds, sass.SharedOutOfBounds},
		},
		{
			name: "funnel shift with nonzero low word",
			body: `
        /*0000*/                   S2R R0, SR_TID.X ;
        /*0010*/                   MOV R1, 0x1 ;
        /*0020*/                   SHF.R.U32.HI R5, R1, 0x5, R0 ;
        /*0030*/                   IMAD R12, R5, 0x4, 0x400 ;
        /*0040*/                   STS [R12], R9 ;
        /*0050*/                   EXIT ;
`,
			lim:  sass.SharedLimit{Bytes: 0x440, BlockX: 512},
			want: []sass.SharedVerdict{sass.SharedUnknown},
		},
		{
			name: "block 1024",
			body: sharedIndexed,
			lim:  sass.SharedLimit{Bytes: size, BlockX: 1024},
			want: []sass.SharedVerdict{sass.SharedOutOfBounds, sass.SharedOutOfBounds, sass.SharedInBounds},
		},
		{
			name: "block 1000",
			body: sharedIndexed,
			lim:  sass.SharedLimit{Bytes: size, BlockX: 1000},
			// s[tid+4] still runs past for tid 996..999.
			want: []sass.SharedVerdict{sass.SharedInBounds, sass.SharedOutOfBounds, sass.SharedInBounds},
		},
		{
			name: "block 996",
			body: sharedIndexed,
			lim:  sass.SharedLimit{Bytes: size, BlockX: 996},
			want: []sass.SharedVerdict{sass.SharedInBounds, sass.SharedInBounds, sass.SharedInBounds},
		},
		{
			// Without a known block only threadIdx.x = 0 surely exists.
			name: "block unknown",
			body: sharedIndexed,
			lim:  sass.SharedLimit{Bytes: size},
			want: []sass.SharedVerdict{sass.SharedUnknown, sass.SharedUnknown, sass.SharedInBounds},
		},
		{
			name: "max block bounds it",
			body: sharedIndexed,
			lim:  sass.SharedLimit{Bytes: size, MaxBlockX: 996},
			want: []sass.SharedVerdict{sass.SharedInBounds, sass.SharedInBounds, sass.SharedInBounds},
		},
		{
			// A constant address past the end is out of bounds for thread 0.
			name: "constant past end",
			body: sharedIndexed,
			lim:  sass.SharedLimit{Bytes: 0x400 + 0xf90 + 8},
			want: []sass.SharedVerdict{sass.SharedUnknown, sass.SharedUnknown, sass.SharedOutOfBounds},
		},
		{
			name: "unknown address above block limit",
			body: `
        /*0000*/                   S2R R0, SR_TID.X ;
        /*0010*/                   IMAD R2, R0, R0, RZ ;
        /*0020*/                   ISETP.GE.U32.AND P0, PT, R0, 0x100, PT ;
        /*0030*/               @P0 STS [R2], R3 ;
        /*0040*/              @!P0 STS [R2], R3 ;
        /*0050*/                   ISETP.GE.U32.AND P0, PT, R0, 0xff, PT ;
        /*0060*/               @P0 STS [R2], R3 ;
        /*0070*/                   EXIT ;
`,
			lim:  sass.SharedLimit{Bytes: size, MaxBlockX: 256},
			want: []sass.SharedVerdict{sass.SharedInBounds, sass.SharedUnknown, sass.SharedUnknown},
		},
		{
			name: "guarded",
			body: `
        /*0000*/                   S2R R0, SR_TID.X ;
        /*0010*/                   ISETP.GE.U32.AND P0, PT, R0, 0x3e8, PT ;
        /*0020*/                   SHF.L.U32 R2, R0, 0x2, RZ ;
        /*0030*/              @!P0 STS [R2+0x400], R3 ;
        /*0040*/                   EXIT ;
`,
			lim:  sass.SharedLimit{Bytes: size, BlockX: 1024},
			want: []sass.SharedVerdict{sass.SharedInBounds},
		},
		{
			// The guard keeps threadIdx.x below 1001: thread 1000 runs past.
			name: "guarded off by one",
			body: `
        /*0000*/                   S2R R0, SR_TID.X ;
        /*0010*/                   ISETP.GT.U32.AND P0, PT, R0, 0x3e8, PT ;
        /*0020*/                   SHF.L.U32 R2, R0, 0x2, RZ ;
        /*0030*/              @!P0 STS [R2+0x400], R3 ;
        /*0040*/                   EXIT ;
`,
			lim:  sass.SharedLimit{Bytes: size, BlockX: 1024},
			want: []sass.SharedVerdict{sass.SharedOutOfBounds},
		},
		{
			// Inside a short if, the address comes from the if too.
			name: "if-converted",
			body: `
        /*0000*/                   S2R R0, SR_TID.X ;
        /*0010*/                   S2UR UR5, SR_CgaCtaId ;
        /*0020*/                   UMOV UR4, 0x400 ;
        /*0030*/                   ULEA UR4, UR5, UR4, 0x18 ;
        /*0040*/                   ISETP.GT.U32.AND P0, PT, R0, 0x3e8, PT ;
        /*0050*/              @!P0 LEA R2, R0, UR4, 0x2 ;
        /*0060*/              @!P0 STS [R2], R3 ;
        /*0070*/              @!P1 STS [R2], R3 ;
        /*0080*/                   EXIT ;
`,
			lim:  sass.SharedLimit{Bytes: size, BlockX: 1024},
			want: []sass.SharedVerdict{sass.SharedOutOfBounds, sass.SharedUnknown},
		},
		{
			// Only threads 0-31 reach the store; their 16-byte rows fit the 512 bytes.
			name: "branch around for threadIdx.x > 31",
			body: `
        /*0000*/                   S2R R17, SR_TID.X ;
        /*0010*/                   S2UR UR5, SR_CgaCtaId ;
        /*0020*/                   UMOV UR4, 0x400 ;
        /*0030*/                   ULEA UR4, UR5, UR4, 0x18 ;
        /*0040*/                   ISETP.GT.U32.AND P0, PT, R17, 0x1f, PT ;
        /*0050*/                   IMAD.SHL.U32 R0, R17, 0x10, RZ ;
        /*0060*/                   IADD R11, R0, UR4 ;
        /*0070*/               @P0 BRA ` + "`" + `(.L_x_1) ;
        /*0080*/                   STS.128 [R11], R4 ;
.L_x_1:
        /*0090*/                   EXIT ;
`,
			lim:  sass.SharedLimit{Bytes: 0x400 + 0x200, BlockX: 128},
			want: []sass.SharedVerdict{sass.SharedInBounds},
		},
		{
			// Thread 32 also reaches the store and writes past the 512 bytes; the store
			// is not on every path, so it is not shown out of bounds.
			name: "branch around for threadIdx.x > 32",
			body: `
        /*0000*/                   S2R R17, SR_TID.X ;
        /*0010*/                   S2UR UR5, SR_CgaCtaId ;
        /*0020*/                   UMOV UR4, 0x400 ;
        /*0030*/                   ULEA UR4, UR5, UR4, 0x18 ;
        /*0040*/                   ISETP.GT.U32.AND P0, PT, R17, 0x20, PT ;
        /*0050*/                   IMAD.SHL.U32 R0, R17, 0x10, RZ ;
        /*0060*/                   IADD R11, R0, UR4 ;
        /*0070*/               @P0 BRA ` + "`" + `(.L_x_1) ;
        /*0080*/                   STS.128 [R11], R4 ;
.L_x_1:
        /*0090*/                   EXIT ;
`,
			lim:  sass.SharedLimit{Bytes: 0x400 + 0x200, BlockX: 128},
			want: []sass.SharedVerdict{sass.SharedUnknown},
		},
		{
			// P0 also holds where P1 does, which is unknown; threads above 31 still skip.
			name: "branch around for threadIdx.x > 31 or a loaded predicate",
			body: `
        /*0000*/                   S2R R17, SR_TID.X ;
        /*0010*/                   S2UR UR5, SR_CgaCtaId ;
        /*0020*/                   UMOV UR4, 0x400 ;
        /*0030*/                   ULEA UR4, UR5, UR4, 0x18 ;
        /*0040*/                   ISETP.GT.U32.OR P0, PT, R17, 0x1f, P1 ;
        /*0050*/                   IMAD.SHL.U32 R0, R17, 0x10, RZ ;
        /*0060*/                   IADD R11, R0, UR4 ;
        /*0070*/               @P0 BRA ` + "`" + `(.L_x_1) ;
        /*0080*/                   STS.128 [R11], R4 ;
.L_x_1:
        /*0090*/                   EXIT ;
`,
			lim:  sass.SharedLimit{Bytes: 0x400 + 0x200, BlockX: 128},
			want: []sass.SharedVerdict{sass.SharedInBounds},
		},
		{
			// P0 holds above 31 only where P1 does: a thread above 31 may reach the store.
			name: "branch around for threadIdx.x > 31 and a loaded predicate",
			body: `
        /*0000*/                   S2R R17, SR_TID.X ;
        /*0010*/                   S2UR UR5, SR_CgaCtaId ;
        /*0020*/                   UMOV UR4, 0x400 ;
        /*0030*/                   ULEA UR4, UR5, UR4, 0x18 ;
        /*0040*/                   ISETP.GT.U32.AND P0, PT, R17, 0x1f, P1 ;
        /*0050*/                   IMAD.SHL.U32 R0, R17, 0x10, RZ ;
        /*0060*/                   IADD R11, R0, UR4 ;
        /*0070*/               @P0 BRA ` + "`" + `(.L_x_1) ;
        /*0080*/                   STS.128 [R11], R4 ;
.L_x_1:
        /*0090*/                   EXIT ;
`,
			lim:  sass.SharedLimit{Bytes: 0x400 + 0x200, BlockX: 128},
			want: []sass.SharedVerdict{sass.SharedUnknown},
		},
		{
			// The guard comes from a loaded value: no thread is known to run it.
			name: "guard of a loaded value",
			body: `
        /*0000*/                   S2R R0, SR_TID.X ;
        /*0010*/                   LDG.E R5, desc[UR4][R6.64] ;
        /*0020*/                   ISETP.GE.AND P2, PT, R5, 0x1, PT ;
        /*0030*/                   SHF.L.U32 R2, R0, 0x2, RZ ;
        /*0040*/               @P2 STS [R2+0x400], R3 ;
        /*0050*/                   PLOP3.LUT P3, PT, P2, PT, PT, 0x80, 0x0 ;
        /*0060*/               @P3 STS [R2+0x400], R3 ;
        /*0070*/                   EXIT ;
`,
			lim:  sass.SharedLimit{Bytes: size, BlockX: 1024},
			want: []sass.SharedVerdict{sass.SharedUnknown, sass.SharedUnknown},
		},
		{
			// A cluster rank times 256 moves the address inside the window.
			name: "rank in the offset",
			body: `
        /*0000*/                   S2R R0, SR_TID.X ;
        /*0010*/                   S2R R1, SR_CgaCtaId ;
        /*0020*/                   IMAD R2, R1, 0x100, R0 ;
        /*0030*/                   STS [R2+0x1390], R3 ;
        /*0040*/                   EXIT ;
`,
			lim:  sass.SharedLimit{Bytes: size, BlockX: 1},
			want: []sass.SharedVerdict{sass.SharedUnknown},
		},
		{
			// Threads 1000 and up branch around the store.
			name: "branch around",
			body: `
        /*0000*/                   S2R R0, SR_TID.X ;
        /*0010*/                   ISETP.GE.U32.AND P0, PT, R0, 0x3e8, PT ;
        /*0020*/                   SHF.L.U32 R2, R0, 0x2, RZ ;
        /*0030*/               @P0 BRA ` + "`" + `(.L_x_0) ;
        /*0040*/                   STS [R2+0x400], R3 ;
.L_x_0:
        /*0050*/                   EXIT ;
`,
			lim:  sass.SharedLimit{Bytes: size, BlockX: 1024},
			want: []sass.SharedVerdict{sass.SharedInBounds},
		},
		{
			name: "early exit",
			body: `
        /*0000*/                   S2R R0, SR_TID.X ;
        /*0010*/                   ISETP.GE.U32.AND P0, PT, R0, 0x3e8, PT ;
        /*0020*/               @P0 EXIT ;
        /*0030*/                   SHF.L.U32 R2, R0, 0x2, RZ ;
        /*0040*/                   STS [R2+0x400], R3 ;
        /*0050*/                   EXIT ;
`,
			lim:  sass.SharedLimit{Bytes: size, BlockX: 1024},
			want: []sass.SharedVerdict{sass.SharedInBounds},
		},
		{
			name: "exit with alternate path",
			body: `
        /*0000*/                   S2R R0, SR_TID.X ;
        /*0010*/                   ISETP.GE.U32.AND P1, PT, R0, 0x3e9, PT ;
        /*0020*/               @P1 BRA 0x50 ;
        /*0030*/                   ISETP.GE.U32.AND P0, PT, R0, 0x3e8, PT ;
        /*0040*/               @P0 EXIT ;
        /*0050*/                   SHF.L.U32 R2, R0, 0x2, RZ ;
        /*0060*/                   STS [R2+0x400], R3 ;
        /*0070*/                   EXIT ;
`,
			lim:  sass.SharedLimit{Bytes: size, BlockX: 1024},
			want: []sass.SharedVerdict{sass.SharedUnknown},
		},
		{
			name: "exit off by one",
			body: `
        /*0000*/                   S2R R0, SR_TID.X ;
        /*0010*/                   ISETP.GT.U32.AND P0, PT, R0, 0x3e8, PT ;
        /*0020*/               @P0 EXIT ;
        /*0030*/                   SHF.L.U32 R2, R0, 0x2, RZ ;
        /*0040*/                   STS [R2+0x400], R3 ;
        /*0050*/                   EXIT ;
`,
			lim:  sass.SharedLimit{Bytes: size, BlockX: 1024},
			want: []sass.SharedVerdict{sass.SharedUnknown},
		},
		{
			name: "parameter index",
			body: `
        /*0000*/                   LDC R0, c[0x0][0x380] ;
        /*0010*/                   STS [R0+0x400], R3 ;
        /*0020*/                   EXIT ;
`,
			lim:  sass.SharedLimit{Bytes: size, BlockX: 1024},
			want: []sass.SharedVerdict{sass.SharedUnknown},
		},
		{
			// A loop index is a phi: unknown, never a guess.
			name: "loop",
			body: `
        /*0000*/                   MOV R0, RZ ;
.L_x_0:
        /*0010*/                   STS [R0+0x400], R3 ;
        /*0020*/                   IADD3 R0, PT, PT, R0, 0x4, RZ ;
        /*0030*/                   ISETP.NE.AND P0, PT, R0, 0x100000, PT ;
        /*0040*/               @P0 BRA ` + "`" + `(.L_x_0) ;
        /*0050*/                   EXIT ;
`,
			lim:  sass.SharedLimit{Bytes: size, BlockX: 1024},
			want: []sass.SharedVerdict{sass.SharedUnknown},
		},
		{
			// LDSM of one matrix uses the addresses of threads 0-7 only.
			name: "ldsm x1",
			body: `
        /*0000*/                   S2R R0, SR_TID.X ;
        /*0010*/                   SHF.L.U32 R2, R0, 0x4, RZ ;
        /*0020*/                   LDSM.16.M88 R4, [R2+0x400] ;
        /*0030*/                   LDSM.16.M88.4 R8, [R2+0x400] ;
        /*0040*/                   EXIT ;
`,
			lim:  sass.SharedLimit{Bytes: 0x400 + 0x800, BlockX: 256},
			want: []sass.SharedVerdict{sass.SharedUnknown, sass.SharedOutOfBounds},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			fn := parseListing(t, "k", tt.body)
			acc, err := sass.CheckSharedBounds(fn, tt.lim)
			if err != nil {
				t.Fatal(err)
			}
			var got []sass.SharedVerdict
			for _, a := range acc {
				got = append(got, a.Verdict)
				if (a.Verdict == sass.SharedUnknown) != (a.Reason != "") {
					t.Errorf("%v: reason %q", a, a.Reason)
				}
			}
			if len(got) != len(tt.want) {
				t.Fatalf("verdicts %v, want %v\n%v", got, tt.want, acc)
			}
			for i := range got {
				if got[i] != tt.want[i] {
					t.Errorf("access %d: %v, want %v", i, acc[i], tt.want[i])
				}
			}
		})
	}
}

func TestCheckSharedBoundsThread(t *testing.T) {
	fn := parseListing(t, "k", sharedIndexed)
	acc, err := sass.CheckSharedBounds(fn, sass.SharedLimit{Bytes: 0x400 + 4000, BlockX: 1024})
	if err != nil {
		t.Fatal(err)
	}
	a := acc[0]
	if a.Thread != 1023 || a.Offset != 0x400+4*1023 || a.Width != 4 || a.Address != 0x50 {
		t.Errorf("got %+v, want thread 1023 at %#x", a, 0x400+4*1023)
	}
}

func TestCheckSharedBoundsWindowRange(t *testing.T) {
	// Three four-byte stores end at the guaranteed boundary, at the
	// possible boundary, and beyond every allowed window, respectively.
	d, err := sass.ParseString(`
	.section	.text.k,"ax",@progbits
k:
.text.k:
        /*0000*/                   STS [RZ+0x7fc], R1 ;
        /*0010*/                   STS [RZ+0x8fc], R1 ;
        /*0020*/                   STS [RZ+0x900], R1 ;
        /*0030*/                   EXIT ;
`)
	if err != nil {
		t.Fatal(err)
	}
	fn := d.Function("k")
	got, err := sass.CheckSharedBounds(fn, sass.SharedLimit{Bytes: 0x800, MaxBytes: 0x900})
	if err != nil {
		t.Fatal(err)
	}
	want := []sass.SharedVerdict{sass.SharedInBounds, sass.SharedUnknown, sass.SharedOutOfBounds}
	if len(got) != len(want) {
		t.Fatalf("accesses = %v, want %d", got, len(want))
	}
	for i, a := range got {
		if a.Verdict != want[i] {
			t.Errorf("access %s; want %s", a, want[i])
		}
	}
	if _, err := sass.CheckSharedBounds(fn, sass.SharedLimit{Bytes: 0x900, MaxBytes: 0x800}); err == nil {
		t.Error("inverted window range accepted")
	}
}

func TestCheckSharedBoundsAcrossUniformBitOps(t *testing.T) {
	const body = `
Function : k
/*0000*/ S2R R12, SR_TID.X ;
/*0010*/ LOP3.LUT R14, R12, 0x1f, RZ, 0xc0, !PT ;
/*0020*/ S2UR UR11, SR_CgaCtaId ;
/*0030*/ UMOV UR10, 0x400 ;
/*0040*/ ULEA UR10, UR11, UR10, 0x18 ;
/*0050*/ UBREV UR8, UR8 ;
/*0060*/ UFLO.U32.SH UR9, UR8 ;
/*0070*/ LEA R13, R14, UR10, 0x2 ;
/*0080*/ STS [R13], R0 ;
/*0090*/ EXIT ;
`
	for _, tc := range []struct {
		name, body string
		bytes      int64
		want       sass.SharedVerdict
	}{
		{"exact extent", body, 0x480, sass.SharedInBounds},
		{"one lane over", body, 0x47c, sass.SharedOutOfBounds},
		{"address overwritten", strings.Replace(body, "UFLO.U32.SH UR9", "UFLO.U32.SH UR10", 1), 0x480, sass.SharedUnknown},
	} {
		t.Run(tc.name, func(t *testing.T) {
			parsed, err := sass.Parse(strings.NewReader(tc.body))
			if err != nil {
				t.Fatal(err)
			}
			got, err := sass.CheckSharedBounds(parsed.Function("k"), sass.SharedLimit{Bytes: tc.bytes, BlockX: 256})
			if err != nil {
				t.Fatal(err)
			}
			if len(got) != 1 || got[0].Verdict != tc.want {
				t.Fatalf("accesses = %v, want one %s", got, tc.want)
			}
		})
	}
}

// The address base is set before BSSY splits the instruction stream.
// The same predicate guards the base and both uses after the split.
func TestSharedGuardAcrossBSSY(t *testing.T) {
	const body = `
        /*0000*/      S2R R11, SR_TID.X ;
        /*0010*/      ISETP.NE.U32.AND P0, PT, R11, RZ, PT ;
        /*0020*/      NOP ;
        /*0030*/ @!P0 MOV R8, 0x400 ;
        /*0040*/      BSSY.RECONVERGENT B0, 0xb0 ;
        /*0050*/ @!P0 S2R R13, SR_CgaCtaId ;
        /*0060*/      NOP ;
        /*0070*/ @!P0 LEA R13, R13, R8, 0x18 ;
        /*0080*/      BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0090*/ @!P0 LDS R6, [R13+0x400] ;
        /*00a0*/ @!P0 STS [R13+0x404], R6 ;
        /*00b0*/      BSYNC.RECONVERGENT B0 ;
        /*00c0*/      EXIT ;
`
	for _, tt := range []struct {
		name, from, to string
		want           sass.SharedVerdict
	}{
		{"fallthrough", "", "", sass.SharedInBounds},
		{"plain", "BSSY.RECONVERGENT", "BSSY", sass.SharedInBounds},
		{"other entry", "/*0020*/      NOP", "/*0020*/ @P1 BRA 0x50", sass.SharedUnknown},
		{"branch", "BSSY.RECONVERGENT B0, 0xb0", "BRA 0x50", sass.SharedInBounds},
		{"different guard", "@!P0 MOV", "@P0 MOV", sass.SharedUnknown},
		{"unrelated guard", "@!P0 MOV", "@!P1 MOV", sass.SharedUnknown},
		{"predicate changed", "/*0060*/      NOP", "/*0060*/ ISETP.GE.U32.AND P0, PT, R4, RZ, PT", sass.SharedUnknown},
		{"base changed", "/*0060*/      NOP", "/*0060*/ MOV R8, R17", sass.SharedUnknown},
		{"opaque", "/*0060*/      NOP", "/*0060*/ UNMODELED R8, RZ", sass.SharedUnknown},
		{"too large", "MOV R8, 0x400", "MOV R8, 0x500", sass.SharedUnknown},
	} {
		t.Run(tt.name, func(t *testing.T) {
			s := strings.Replace(body, tt.from, tt.to, 1)
			if tt.from != "" && s == body {
				t.Fatal("test instruction missing")
			}
			got, err := sass.CheckSharedBounds(parseListing(t, "k", s), sass.SharedLimit{Bytes: 0x810})
			if err != nil {
				t.Fatal(err)
			}
			if len(got) != 2 {
				t.Fatalf("got %d accesses, want 2", len(got))
			}
			for _, a := range got {
				if a.Verdict != tt.want {
					t.Errorf("%v, want %v", a, tt.want)
				}
			}
		})
	}
}

func TestSharedHalvingReduction(t *testing.T) {
	const base = `
        /*0000*/                   S2R R7, SR_TID.X ;
        /*0010*/                   S2UR UR5, SR_CgaCtaId ;
        /*0020*/                   UMOV UR4, 0x400 ;
        /*0030*/                   LDCU UR6, c[0x0][0x360] ;
        /*0040*/                   ULEA UR4, UR5, UR4, 0x18 ;
        /*0050*/                   USHF.R.U32.HI UR5, URZ, 0x1, UR6 ;
        /*0060*/                   UISETP.NE.U32.AND UP0, UPT, UR5, URZ, UPT ;
        /*0070*/                   LEA R11, R7, UR4, 0x2 ;
        /*0080*/                   STS [R11], R6 ;
        /*0090*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*00a0*/                   BRA.U !UP0, 0x160 ;
        /*00b0*/                   MOV R6, UR5 ;
        /*00c0*/                   ISETP.GE.U32.AND P1, PT, R7, R6, PT ;
        /*00d0*/              @!P1 IMAD R8, R6, 0x4, R11 ;
        /*00e0*/              @!P1 LDS R9, [R11] ;
        /*00f0*/                   SHF.R.U32.HI R6, RZ, 0x1, R6 ;
        /*0100*/              @!P1 LDS R8, [R8] ;
        /*0110*/              @!P1 FADD.FTZ R9, R8, R9 ;
        /*0120*/              @!P1 STS [R11], R9 ;
        /*0130*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0140*/                   ISETP.NE.U32.AND P1, PT, R6, RZ, PT ;
        /*0150*/               @P1 BRA 0xc0 ;
        /*0160*/                   EXIT ;
`
	parseWithTarget := func(t *testing.T, target, body string) *sass.Function {
		t.Helper()
		var hdr string
		if target != "" {
			hdr = "\t.target " + target + "\n"
		}
		text := hdr + "\tFunction : k\n" + body
		dis, err := sass.ParseString(text)
		if err != nil {
			t.Fatalf("ParseString: %v", err)
		}
		return dis.Function("k")
	}

	tests := []struct {
		name     string
		target   string
		from, to string
		lim      sass.SharedLimit
		wantLDS2 sass.SharedVerdict // verdict for 0x100 @!P1 LDS R8, [R8]
	}{
		{
			name:     "sm_121a exact window 0x800",
			target:   "sm_121a",
			lim:      sass.SharedLimit{Bytes: 0x800, BlockX: 256},
			wantLDS2: sass.SharedInBounds,
		},
		{
			name:     "negative: window 4 bytes too small",
			target:   "sm_121a",
			lim:      sass.SharedLimit{Bytes: 0x7fc, BlockX: 256},
			wantLDS2: sass.SharedUnknown,
		},
		{
			name:     "negative: relaxed GT guard allows tid==s (4 bytes OOB)",
			target:   "sm_121a",
			from:     "ISETP.GE.U32.AND P1, PT, R7, R6, PT",
			to:       "ISETP.GT.U32.AND P1, PT, R7, R6, PT",
			lim:      sass.SharedLimit{Bytes: 0x800, BlockX: 256},
			wantLDS2: sass.SharedUnknown,
		},
		{
			name:     "negative: unhalved initial stride (s=blockDim.x)",
			target:   "sm_121a",
			from:     "USHF.R.U32.HI UR5, URZ, 0x1, UR6",
			to:       "UMOV UR5, UR6",
			lim:      sass.SharedLimit{Bytes: 0x800, BlockX: 256},
			wantLDS2: sass.SharedUnknown,
		},
		{
			name:     "negative: signed ISETP without U32",
			target:   "sm_121a",
			from:     "ISETP.GE.U32.AND P1, PT, R7, R6, PT",
			to:       "ISETP.GE.AND P1, PT, R7, R6, PT",
			lim:      sass.SharedLimit{Bytes: 0x800, BlockX: 256},
			wantLDS2: sass.SharedUnknown,
		},
		{
			name:     "negative: sm_90a where c[0x0][0x360] is not blockDim.x",
			target:   "sm_90a",
			lim:      sass.SharedLimit{Bytes: 0x800, BlockX: 256},
			wantLDS2: sass.SharedUnknown,
		},
		{
			name:     "negative: undeclared target",
			target:   "",
			lim:      sass.SharedLimit{Bytes: 0x800, BlockX: 256},
			wantLDS2: sass.SharedUnknown,
		},
		{
			name:     "negative: loop increments s instead of right-shifting",
			target:   "sm_121a",
			from:     "SHF.R.U32.HI R6, RZ, 0x1, R6",
			to:       "IADD R6, R6, 0x1",
			lim:      sass.SharedLimit{Bytes: 0x800, BlockX: 256},
			wantLDS2: sass.SharedUnknown,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s := base
			if tt.from != "" {
				s = strings.Replace(s, tt.from, tt.to, 1)
				if s == base {
					t.Fatalf("pattern %q not found", tt.from)
				}
			}
			got, err := sass.CheckSharedBounds(parseWithTarget(t, tt.target, s), tt.lim)
			if err != nil {
				t.Fatal(err)
			}
			var found bool
			for _, a := range got {
				if a.Address == 0x100 {
					found = true
					if a.Verdict != tt.wantLDS2 {
						t.Errorf("0x100 verdict = %v (%s), want %v", a.Verdict, a.Reason, tt.wantLDS2)
					}
				}
			}
			if !found {
				t.Fatalf("missing access at 0x100 in %v", got)
			}
		})
	}
}

func TestSharedBoundedLoopPhi(t *testing.T) {
	// Models HcPreMixSplitNormFinishKernel's multi-block warp-strided loop:
	// R8 starts at tid>>5 (in [0, 7]), passes through an inner reconvergence
	// join block (creating a nested phi), stores to 0x400 + 4*R8, and loops
	// while uint32(R8) < 0x12 with R8 += 8 (max R8 = 0x11 + 8 = 0x19, end 0x468).
	const base = `
        /*0000*/                   S2R R57, SR_TID.X ;
        /*0010*/                   SHF.R.U32.HI R8, RZ, 0x5, R57 ;
        /*0020*/                   BSSY.RECONVERGENT B0, 0x60 ;
        /*0030*/                   ISETP.EQ.U32.AND P1, PT, R57, RZ, PT ;
        /*0040*/               @P1 BRA 0x60 ;
        /*0050*/                   NOP ;
        /*0060*/                   BSYNC.RECONVERGENT B0 ;
        /*0070*/                   S2R R7, SR_CgaCtaId ;
        /*0080*/                   MOV R6, 0x400 ;
        /*0090*/                   LEA R7, R7, R6, 0x18 ;
        /*00a0*/                   LEA R7, R8, R7, 0x2 ;
        /*00b0*/                   STS [R7], R16 ;
        /*00c0*/                   ISETP.GE.U32.AND P2, PT, R8.reuse, 0x12, PT ;
        /*00d0*/                   IADD R8, R8, 0x8 ;
        /*00e0*/              @!P2 BRA 0x20 ;
        /*00f0*/                   EXIT ;
`
	tests := []struct {
		name     string
		from, to string
		bytes    int64
		want     sass.SharedVerdict
	}{
		{"exact bound 0x468", "", "", 0x468, sass.SharedInBounds},
		{"negative: 4 bytes too small", "", "", 0x464, sass.SharedUnknown},
		{"negative: limit 0x13 exceeds 0x468", "0x12, PT", "0x13, PT", 0x468, sass.SharedUnknown},
		{"negative: step 0xc exceeds 0x468", "IADD R8, R8, 0x8", "IADD R8, R8, 0xc", 0x468, sass.SharedUnknown},
		{"negative: signed ISETP without U32", "ISETP.GE.U32.AND P2", "ISETP.GE.AND P2", 0x468, sass.SharedUnknown},
		{"negative: inverted back-edge predicate", "@!P2 BRA 0x20", "@P2 BRA 0x20", 0x468, sass.SharedUnknown},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s := base
			if tt.from != "" {
				s = strings.Replace(s, tt.from, tt.to, 1)
				if s == base {
					t.Fatalf("pattern %q not found", tt.from)
				}
			}
			got, err := sass.CheckSharedBounds(parseListing(t, "k", s), sass.SharedLimit{Bytes: tt.bytes, BlockX: 256})
			if err != nil {
				t.Fatal(err)
			}
			if len(got) != 1 || got[0].Verdict != tt.want {
				t.Fatalf("got %v, want 1 %v", got, tt.want)
			}
		})
	}
}

func TestSharedUnsignedRegBound(t *testing.T) {
	// Models MulMatQStreamKFixup's 0x14d0 pattern: unknown register R6 guarded
	// by unsigned R6 > 0x1f branch, proving R6 in [0, 31] on the fallthrough.
	const base = `
        /*0000*/                   LDG.E R6, [R2.64] ;
        /*0010*/                   ISETP.GT.U32.AND P0, PT, R6, 0x1f, PT ;
        /*0020*/                   NOP ;
        /*0030*/               @P0 BRA 0x90 ;
        /*0040*/                   S2UR UR5, SR_CgaCtaId ;
        /*0050*/                   UMOV UR4, 0x400 ;
        /*0060*/                   ULEA UR4, UR5, UR4, 0x18 ;
        /*0070*/                   LEA R3, R6, UR4, 0x2 ;
        /*0080*/                   STS [R3], R2 ;
        /*0090*/                   EXIT ;
`
	tests := []struct {
		name     string
		from, to string
		bytes    int64
		want     sass.SharedVerdict
	}{
		{"exact bound 0x480", "", "", 0x480, sass.SharedInBounds},
		{"negative: 4 bytes too small", "", "", 0x47c, sass.SharedUnknown},
		{"negative: limit 0x20 exceeds 0x480", "0x1f, PT", "0x20, PT", 0x480, sass.SharedUnknown},
		{"negative: signed ISETP without U32", "ISETP.GT.U32.AND", "ISETP.GT.AND", 0x480, sass.SharedUnknown},
		{"negative: R6 clobbered before branch", "/*0020*/                   NOP", "/*0020*/                   LDG.E R6, [R2.64]", 0x480, sass.SharedUnknown},
		{"negative: inverted branch", "@P0 BRA 0x90", "@!P0 BRA 0x90", 0x480, sass.SharedUnknown},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s := base
			if tt.from != "" {
				s = strings.Replace(s, tt.from, tt.to, 1)
				if s == base {
					t.Fatalf("pattern %q not found", tt.from)
				}
			}
			got, err := sass.CheckSharedBounds(parseListing(t, "k", s), sass.SharedLimit{Bytes: tt.bytes, MaxBlockX: 128})
			if err != nil {
				t.Fatal(err)
			}
			if len(got) != 1 || got[0].Verdict != tt.want {
				t.Fatalf("got %v, want 1 %v", got, tt.want)
			}
		})
	}

	t.Run("negative: unrelated clobbered zero-const predicate must not tighten R6", func(t *testing.T) {
		// Regression control: P0 compares R5 (which held constant 0) then R5 is
		// overwritten; P1 combines R6 < 100 with P0. P0 must not be mistaken
		// for PT and must not intersect R6's [0,99] with P0's [0,9].
		const s = `
        /*0000*/                   MOV R5, RZ ;
        /*0010*/                   ISETP.LT.U32.AND P0, PT, R5, 0xa, PT ;
        /*0020*/                   LDG.E R5, [R2.64] ;
        /*0030*/                   LDG.E R6, [R2.64+0x4] ;
        /*0040*/                   ISETP.LT.U32.AND P1, PT, R6, 0x64, P0 ;
        /*0050*/              @!P1 BRA 0xb0 ;
        /*0060*/                   S2UR UR5, SR_CgaCtaId ;
        /*0070*/                   UMOV UR4, 0x400 ;
        /*0080*/                   ULEA UR4, UR5, UR4, 0x18 ;
        /*0090*/                   LEA R3, R6, UR4, 0x2 ;
        /*00a0*/                   STS [R3], R2 ;
        /*00b0*/                   EXIT ;
`
		got, err := sass.CheckSharedBounds(parseListing(t, "k", s), sass.SharedLimit{Bytes: 0x428, MaxBlockX: 128})
		if err != nil {
			t.Fatal(err)
		}
		if len(got) != 1 || got[0].Verdict != sass.SharedUnknown {
			t.Fatalf("got %v, want 1 SharedUnknown", got)
		}
	})
}

func TestSharedUnsignedRegBoundR0(t *testing.T) {
	const s = "/*0000*/ LDG.E R0, [R2.64] ;\n" +
		"/*0010*/ ISETP.GT.U32.AND P0, PT, R0, 0x1f, PT ;\n" +
		"/*0020*/ @P0 BRA 0x50 ;\n" +
		"/*0030*/ LEA R3, R0, RZ, 0x2 ;\n" +
		"/*0040*/ STS [R3], R2 ;\n" +
		"/*0050*/ EXIT ;\n"
	got, err := sass.CheckSharedBounds(parseListing(t, "k", s), sass.SharedLimit{Bytes: 128, BlockX: 128})
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || got[0].Verdict != sass.SharedInBounds {
		t.Fatalf("got %v, want 1 SharedInBounds", got)
	}
}

func TestSharedRangeOverflow(t *testing.T) {
	// R4=4 and R5=0 pass both guards, then the address wraps to byte 16.
	const s = "/*0000*/ LDG.E R4, [R2.64] ;\n" +
		"/*0010*/ LDG.E R5, [R2.64+0x4] ;\n" +
		"/*0020*/ ISETP.GE.U32.AND P0, PT, R4, 0xfffffffc, PT ;\n" +
		"/*0030*/ @P0 EXIT ;\n" +
		"/*0040*/ ISETP.GE.U32.AND P0, PT, R5, 0xfffffffc, PT ;\n" +
		"/*0050*/ @P0 EXIT ;\n" +
		"/*0060*/ IMAD R4, R4, 0x40000004, RZ ;\n" +
		"/*0070*/ IMAD R4, R5, 0x40000004, R4 ;\n" +
		"/*0080*/ STS [R4], R3 ;\n" +
		"/*0090*/ EXIT ;\n"
	got, err := sass.CheckSharedBounds(parseListing(t, "k", s), sass.SharedLimit{Bytes: 4, BlockX: 128})
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || got[0].Verdict != sass.SharedUnknown {
		t.Fatalf("got %v, want 1 SharedUnknown", got)
	}
}

func TestSharedNTIDXRequiresFullWord(t *testing.T) {
	for _, op := range []string{"LDC.S8", "LDC.U8"} {
		t.Run(op, func(t *testing.T) {
			s := ".target sm_121a\nFunction : k\n" +
				"/*0000*/ " + op + " R8, c[0x0][0x360] ;\n" +
				"/*0010*/ IADD3 R8, PT, PT, R8, -0x80, RZ ;\n" +
				"/*0020*/ STS [R8], R2 ;\n" +
				"/*0030*/ EXIT ;\n"
			d, err := sass.ParseString(s)
			if err != nil {
				t.Fatal(err)
			}
			got, err := sass.CheckSharedBounds(d.Function("k"), sass.SharedLimit{Bytes: 4, BlockX: 128})
			if err != nil {
				t.Fatal(err)
			}
			if len(got) != 1 || got[0].Verdict != sass.SharedUnknown {
				t.Fatalf("got %v, want 1 SharedUnknown", got)
			}
		})
	}
}

func TestSharedGuardAcrossCFG(t *testing.T) {
	// Models AttentionPrefillSoftmax's @!P1 R11 base surviving an intervening loop
	// that touches neither P1 nor R11.
	const base = `
        /*0000*/                   S2R R7, SR_TID.X ;
        /*0010*/                   ISETP.NE.U32.AND P1, PT, R7, RZ, PT ;
        /*0020*/              @!P1 S2R R9, SR_CgaCtaId ;
        /*0030*/              @!P1 MOV R6, 0x400 ;
        /*0040*/              @!P1 LEA R11, R9, R6, 0x18 ;
        /*0050*/                   NOP ;
        /*0060*/                   ISETP.NE.U32.AND P0, PT, R0, RZ, PT ;
        /*0070*/               @P0 BRA 0x50 ;
        /*0080*/              @!P1 LDS R0, [R11] ;
        /*0090*/              @!P1 STS [R11+0x400], R0 ;
        /*00a0*/                   EXIT ;
`
	tests := []struct {
		name     string
		from, to string
		bytes    int64
		want0    sass.SharedVerdict
		want1    sass.SharedVerdict
	}{
		{"in bounds across loop", "", "", 0x810, sass.SharedInBounds, sass.SharedInBounds},
		{"negative: second access past window", "", "", 0x800, sass.SharedInBounds, sass.SharedUnknown},
		{"negative: loop clobbers R11", "/*0050*/                   NOP", "/*0050*/                   MOV R11, R3", 0x810, sass.SharedUnknown, sass.SharedUnknown},
		{"negative: loop clobbers P1", "/*0050*/                   NOP", "/*0050*/                   ISETP.NE.U32.AND P1, PT, R3, RZ, PT", 0x810, sass.SharedUnknown, sass.SharedUnknown},
		{"negative: wrong guard polarity", "@!P1 STS [R11+0x400]", "@P1 STS [R11+0x400]", 0x810, sass.SharedInBounds, sass.SharedUnknown},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s := base
			if tt.from != "" {
				s = strings.Replace(s, tt.from, tt.to, 1)
				if s == base {
					t.Fatalf("pattern %q not found", tt.from)
				}
			}
			got, err := sass.CheckSharedBounds(parseListing(t, "k", s), sass.SharedLimit{Bytes: tt.bytes})
			if err != nil {
				t.Fatal(err)
			}
			if len(got) != 2 || got[0].Verdict != tt.want0 || got[1].Verdict != tt.want1 {
				t.Fatalf("got %v, want [%v %v]", got, tt.want0, tt.want1)
			}
		})
	}
}

func TestCheckSharedBoundsTidYZ(t *testing.T) {
	srcY := `
		/*0000*/                   S2R R0, SR_TID.Y ;
		/*0010*/                   S2R R7, SR_TID.X ;
		/*0020*/                   MOV R2, 0x400 ;
		/*0030*/                   LEA R0, R0, R2, 0xa ;
		/*0040*/                   IMAD R12, R7, 0x4, R0 ;
		/*0050*/                   STS [R12+0x380], R7 ;
		/*0060*/                   EXIT ;
`
	srcZ := `
		/*0000*/                   S2R R0, SR_TID.Z ;
		/*0010*/                   MOV R2, 0x400 ;
		/*0020*/                   LEA R0, R0, R2, 0x8 ;
		/*0030*/                   STS [R0], RZ ;
		/*0040*/                   EXIT ;
`
	tests := []struct {
		name string
		src  string
		lim  sass.SharedLimit
		want sass.SharedVerdict
	}{
		{"tid.y in bounds", srcY, sass.SharedLimit{Bytes: 0x1400, BlockX: 32, BlockY: 4}, sass.SharedInBounds},
		{"negative: tid.y unspecified BlockY fails closed", srcY, sass.SharedLimit{Bytes: 0x1400, BlockX: 32}, sass.SharedUnknown},
		{"negative: tid.y unspecified BlockY fails closed even for large window", srcY, sass.SharedLimit{Bytes: 0x1000000, BlockX: 32}, sass.SharedUnknown},
		{"negative: tid.y window 4 bytes short", srcY, sass.SharedLimit{Bytes: 0x13fc, BlockX: 32, BlockY: 4}, sass.SharedUnknown},
		{"negative: tid.y base past window is OOB", srcY, sass.SharedLimit{Bytes: 0x700, BlockX: 32, BlockY: 4}, sass.SharedOutOfBounds},
		{"tid.z in bounds", srcZ, sass.SharedLimit{Bytes: 0x504, BlockX: 1, BlockZ: 2}, sass.SharedInBounds},
		{"negative: tid.z unspecified BlockZ fails closed", srcZ, sass.SharedLimit{Bytes: 0x504, BlockX: 1}, sass.SharedUnknown},
		{"negative: tid.z unspecified BlockZ fails closed even for large window", srcZ, sass.SharedLimit{Bytes: 0x1000000, BlockX: 1}, sass.SharedUnknown},
		{"negative: BlockX*BlockY > 1024 fails closed on tid.y", srcY, sass.SharedLimit{Bytes: 0x2000, BlockX: 512, BlockY: 4, BlockZ: 1}, sass.SharedUnknown},
		{"negative: BlockX*BlockY*BlockZ > 1024 fails closed on tid.z", srcZ, sass.SharedLimit{Bytes: 0x2000, BlockX: 32, BlockY: 8, BlockZ: 5}, sass.SharedUnknown},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := sass.CheckSharedBounds(parseListing(t, "k", tt.src), tt.lim)
			if err != nil {
				t.Fatal(err)
			}
			if len(got) != 1 || got[0].Verdict != tt.want {
				t.Fatalf("got %v, want %v", got, tt.want)
			}
		})
	}
}

func TestCheckSharedBoundsGuardedRegFact(t *testing.T) {
	base := `
		/*0000*/                   S2R R0, SR_TID.Y ;
		/*0010*/                   MOV R2, 0x400 ;
		/*0020*/                   LEA R0, R0, R2, 0xa ;
		/*0030*/                   LDG.E R13, [R8.64] ;
		/*0040*/                   ISETP.GT.U32.AND P0, PT, R13, 0xff, PT ;
		/*0050*/                   NOP ;
		/*0060*/              @!P0 IMAD R6, R13, 0x4, R0 ;
		/*0070*/              @!P0 LDS R7, [R6] ;
		/*0080*/                   EXIT ;
`
	tests := []struct {
		name     string
		from, to string
		bytes    int64
		want     sass.SharedVerdict
	}{
		{"guarded regFact in bounds", "", "", 0x1400, sass.SharedInBounds},
		{"negative: window 4 bytes short", "", "", 0x13fc, sass.SharedUnknown},
		{"negative: wrong guard polarity", "@!P0 IMAD R6, R13, 0x4, R0 ;\n\t\t/*0070*/              @!P0 LDS R7, [R6]", "@P0 IMAD R6, R13, 0x4, R0 ;\n\t\t/*0070*/               @P0 LDS R7, [R6]", 0x1400, sass.SharedUnknown},
		{"negative: clobbered between ISETP and use", "/*0050*/                   NOP", "/*0050*/                   MOV R13, R9", 0x1400, sass.SharedUnknown},
		{"negative: signed ISETP without U32", "ISETP.GT.U32.AND", "ISETP.GT.AND", 0x1400, sass.SharedUnknown},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s := base
			if tt.from != "" {
				s = strings.Replace(s, tt.from, tt.to, 1)
				if s == base {
					t.Fatalf("pattern %q not found", tt.from)
				}
			}
			got, err := sass.CheckSharedBounds(parseListing(t, "k", s), sass.SharedLimit{Bytes: tt.bytes, BlockX: 32, BlockY: 4})
			if err != nil {
				t.Fatal(err)
			}
			if len(got) != 1 || got[0].Verdict != tt.want {
				t.Fatalf("got %v, want %v", got, tt.want)
			}
		})
	}
}

func TestCheckSharedBoundsInternalCallClobbers(t *testing.T) {
	base := `
		/*0000*/                   S2R R5, SR_TID.Y ;
		/*0010*/                   MOV R2, 0x400 ;
		/*0020*/                   CALL.REL.NOINC ` + "`" + `(.L_helper) ;
		/*0030*/                   LEA R5, R5, R2, 0x2 ;
		/*0040*/                   LDS R3, [R5+0x70] ;
		/*0050*/                   EXIT ;
	.L_helper:
		/*0060*/                   MOV R22, RZ ;
		/*0070*/                   RET.ABS.NODEC R20 0x0 ;
`
	tests := []struct {
		name     string
		from, to string
		want     sass.SharedVerdict
		wantErr  error
	}{
		{"internal call preserves non-clobbered R5", "", "", sass.SharedInBounds, nil},
		{"negative: callee clobbers R5", "MOV R22, RZ", "MOV R5, R22", sass.SharedUnknown, nil},
		{"negative: external call target fails closed", "CALL.REL.NOINC `(.L_helper)", "CALL.REL.NOINC `($external_fn)", sass.SharedUnknown, nil},
		{"negative: callee unknown opcode fails closed", "MOV R22, RZ", "BOGUSOP R22, RZ", sass.SharedUnknown, nil},
		{"negative: callee indirect branch fails closed", "MOV R22, RZ", "BRX R22", sass.SharedUnknown, sass.ErrDegenerate},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s := base
			if tt.from != "" {
				s = strings.Replace(s, tt.from, tt.to, 1)
				if s == base {
					t.Fatalf("pattern %q not found", tt.from)
				}
			}
			got, err := sass.CheckSharedBounds(parseListing(t, "k", s), sass.SharedLimit{Bytes: 0x480, BlockX: 32, BlockY: 4})
			if tt.wantErr != nil {
				if err != tt.wantErr {
					t.Fatalf("err = %v, want %v", err, tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if len(got) != 1 || got[0].Verdict != tt.want {
				t.Fatalf("got %v, want %v", got, tt.want)
			}
		})
	}
}

func TestCheckSharedBoundsWide64AndSplitTidMasked(t *testing.T) {
	base := `
		/*0000*/                   S2R R0, SR_TID.Y ;
		/*0010*/                   S2R R21, SR_TID.X ;
		/*0020*/                   MOV R20, 0x400 ;
		/*0030*/                   LOP3.LUT R7, R21, 0xf, RZ, 0xc0, !PT ;
		/*0040*/                   SHF.R.U32.HI R19, RZ, 0x2, R21 ;
		/*0050*/                   LOP3.LUT R6, R19, 0xfc, RZ, 0xc0, !PT ;
		/*0060*/                   IMAD R10, R7, 0x4c, RZ ;
		/*0070*/                   IMAD R8, R0, 0x4c0, RZ ;
		/*0080*/                   IADD3 R221, PT, PT, R10, R6, R8 ;
		/*0090*/                   IMAD.WIDE.U32 R218, R221, 0x4, R20 ;
		/*00a0*/                   IADD.64 R204, R218, 0x1480 ;
		/*00b0*/                   LEA R216, P0, R221, R20, 0x2 ;
		/*00c0*/                   IADD.64 R186, R216, 0x1500 ;
		/*00d0*/                   LDSM.16.M88.4 R72, [R204] ;
		/*00e0*/                   LDSM.16.M88.4 R116, [R186] ;
		/*00f0*/                   EXIT ;
`
	// Max offset for R204: 0x400 + 0x1480 + 4*(0x4c*15 + 4 + 0x4c0*7) = 0xaf60 (+16 = 0xaf70).
	// Max offset for R186: 0x400 + 0x1500 + 4*(0x4c*15 + 4 + 0x4c0*7) = 0xafe0 (+16 = 0xaff0).
	tests := []struct {
		name     string
		from, to string
		bytes    int64
		want0    sass.SharedVerdict
		want1    sass.SharedVerdict
	}{
		{"wide64 + LEA carry-out + splitTidMasked in bounds", "", "", 0xaff0, sass.SharedInBounds, sass.SharedInBounds},
		{"negative: 16 bytes short for second LDSM", "", "", 0xafe0, sass.SharedInBounds, sass.SharedUnknown},
		{"negative: IADD.64.X carry-in rejected", "IADD.64 R204", "IADD.64.X R204", 0xaff0, sass.SharedUnknown, sass.SharedInBounds},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s := base
			if tt.from != "" {
				s = strings.Replace(s, tt.from, tt.to, 1)
				if s == base {
					t.Fatalf("pattern %q not found", tt.from)
				}
			}
			got, err := sass.CheckSharedBounds(parseListing(t, "k", s), sass.SharedLimit{Bytes: tt.bytes, BlockX: 32, BlockY: 8})
			if err != nil {
				t.Fatal(err)
			}
			if len(got) != 2 || got[0].Verdict != tt.want0 || got[1].Verdict != tt.want1 {
				t.Fatalf("got %v, want [%v %v]", got, tt.want0, tt.want1)
			}
		})
	}
}

func TestCheckSharedBoundsRefineMultiTerm(t *testing.T) {
	base := `
		/*0000*/                   S2R R5, SR_TID.Y ;
		/*0010*/                   S2R R0, SR_TID.X ;
		/*0020*/                   MOV R2, 0x400 ;
		/*0030*/                   IMAD R6, R5, 0x20, R0 ;
		/*0040*/                   ISETP.GT.U32.AND P0, PT, R6, 0x1f, PT ;
		/*0050*/               @P0 BRA ` + "`" + `(.L_end) ;
		/*0060*/                   LEA R3, R6, R2, 0x2 ;
		/*0070*/                   STS [R3], RZ ;
	.L_end:
		/*0080*/                   EXIT ;
`
	tests := []struct {
		name     string
		from, to string
		bytes    int64
		want     sass.SharedVerdict
	}{
		{"refined multi-term R6 <= 31 in bounds", "", "", 0x480, sass.SharedInBounds},
		{"negative: 4 bytes short", "", "", 0x47c, sass.SharedUnknown},
		{"negative: inverted branch polarity", "@P0 BRA", "@!P0 BRA", 0x480, sass.SharedUnknown},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s := base
			if tt.from != "" {
				s = strings.Replace(s, tt.from, tt.to, 1)
				if s == base {
					t.Fatalf("pattern %q not found", tt.from)
				}
			}
			got, err := sass.CheckSharedBounds(parseListing(t, "k", s), sass.SharedLimit{Bytes: tt.bytes, BlockX: 32, BlockY: 4})
			if err != nil {
				t.Fatal(err)
			}
			if len(got) != 1 || got[0].Verdict != tt.want {
				t.Fatalf("got %v, want %v", got, tt.want)
			}
		})
	}
}

func TestCheckSharedBoundsVIMNMXAndLEAHI(t *testing.T) {
	base := `
		/*0000*/                   S2R R22, SR_TID.X ;
		/*0010*/                   LDC R10, c[0x0][0x360] ;
		/*0020*/                   MOV R2, 0x400 ;
		/*0030*/                   VIMNMX.U32 R4, R9, 0x10, PT ;
		/*0040*/                   IMAD R5, R4, 0x4, R2 ;
		/*0050*/                   STS [R5], RZ ;
		/*0060*/                   SHF.R.U32.HI R13, RZ, 0x7, R22 ;
	.L_loop:
		/*0070*/                   LEA R6, R13, R2, 0x2 ;
		/*0080*/                   LDS R7, [R6] ;
		/*0090*/                   LEA.HI R13, R10, R13, RZ, 0x19 ;
		/*00a0*/                   ISETP.GE.U32.AND P0, PT, R13, 0x10, PT ;
		/*00b0*/              @!P0 BRA ` + "`" + `(.L_loop) ;
		/*00c0*/                   EXIT ;
`
	tests := []struct {
		name     string
		from, to string
		bytes    int64
		want0    sass.SharedVerdict
		want1    sass.SharedVerdict
	}{
		{"VIMNMX.U32 min and LEA.HI post-inc loop in bounds", "", "", 0x444, sass.SharedInBounds, sass.SharedInBounds},
		{"negative: VIMNMX.U32 max (!PT) fails closed", "VIMNMX.U32 R4, R9, 0x10, PT", "VIMNMX.U32 R4, R9, 0x10, !PT", 0x444, sass.SharedUnknown, sass.SharedInBounds},
		{"negative: LEA.HI non-zero high word fails closed", "LEA.HI R13, R10, R13, RZ, 0x19", "LEA.HI R13, R10, R13, R9, 0x19", 0x444, sass.SharedInBounds, sass.SharedUnknown},
		{"negative: 4 bytes short for R4=16", "", "", 0x440, sass.SharedUnknown, sass.SharedInBounds},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s := base
			if tt.from != "" {
				s = strings.Replace(s, tt.from, tt.to, 1)
				if s == base {
					t.Fatalf("pattern %q not found", tt.from)
				}
			}
			got, err := sass.CheckSharedBounds(parseListing(t, "k", s), sass.SharedLimit{Bytes: tt.bytes, BlockX: 256})
			if err != nil {
				t.Fatal(err)
			}
			if len(got) != 2 || got[0].Verdict != tt.want0 || got[1].Verdict != tt.want1 {
				t.Fatalf("got %v, want [%v %v]", got, tt.want0, tt.want1)
			}
		})
	}
}

// The guarded index is opaque and the row base is overwritten before
// the load. Only the address computed at the IMAD sees both bounds.
func TestGuardedSharedRow(t *testing.T) {
	const body = `
 /*0000*/ S2R R0, SR_TID.Y ;
 /*0010*/ MOV R1, 0x400 ;
 /*0020*/ LEA R0, R0, R1, 0xa ;
 /*0030*/ S2R R2, SR_TID.X ;
 /*0040*/ IMAD R4, R2, 0x4, R0 ;
 /*0050*/ STS [R4+0x380], R7 ;
 /*0060*/ LDG.E R13, [R8.64] ;
 /*0070*/ ISETP.GT.U32.AND P0, PT, R13.reuse, 0xff, PT ;
 /*0080*/ NOP ;
 /*0090*/ @!P0 IMAD R6, R13, 0x4, R0 ;
 /*00a0*/ MOV R0, RZ ;
 /*00b0*/ @!P0 LDS R7, [R6] ;
 /*00c0*/ EXIT ;
`
	for _, tt := range []struct {
		name, from, to string
		y              int
		store, load    bool
	}{
		{"valid", "", "", 4, true, true},
		{"missing height", "", "", 0, false, false},
		{"fifth row", "", "", 5, false, false},
		{"row stride", "0xa ;", "0xb ;", 4, false, false},
		{"last store", "0x380", "0x384", 4, false, true},
		{"last load", "[R6]", "[R6+0x4]", 4, true, false},
		{"upper bound", "0xff", "0x100", 4, true, false},
		{"signed", "GT.U32", "GT", 4, true, false},
		{"different index", "R6, R13", "R6, R15", 4, true, false},
		{"clobbered index", "NOP", "MOV R13, R20", 4, true, false},
		{"clobbered address", "MOV R0, RZ", "MOV R6, R20", 4, true, false},
		{"clobbered guard", "MOV R0, RZ", "ISETP.NE.U32.AND P0, PT, R7, RZ, PT", 4, true, false},
		{"wrong guard", "@!P0 LDS", "@P0 LDS", 4, true, false},
		{"other dimension", "SR_TID.Y", "SR_TID.Z", 4, false, false},
		{"unconditional load", "@!P0 LDS", "LDS", 4, true, false},
		{"unconditional address", "@!P0 IMAD", "IMAD", 4, true, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			s := strings.Replace(body, tt.from, tt.to, 1)
			if tt.from != "" && s == body {
				t.Fatal("no mutation")
			}
			a, err := sass.CheckSharedBounds(parseListing(t, "test", s), sass.SharedLimit{Bytes: 0x1400, BlockX: 32, MaxBlockY: tt.y})
			if err != nil {
				t.Fatal(err)
			}
			if len(a) != 2 || (a[0].Verdict == sass.SharedInBounds) != tt.store || (a[1].Verdict == sass.SharedInBounds) != tt.load {
				t.Fatalf("unexpected accesses %v", a)
			}
		})
	}
}

// The greatest address in the symbolic interval is MaxInt64. Adding
// the four-byte access width must not wrap it into the shared window.
func TestGuardedSharedEndOverflow(t *testing.T) {
	const body = `
 /*0000*/ S2R R0, SR_TID.Y ;
 /*0010*/ MOV R1, 0x1 ;
 /*0020*/ IMAD R0, R0, 0x7fffffff, R1 ;
 /*0030*/ LDG.E R13, [R8.64] ;
 /*0040*/ ISETP.GT.U32.AND P0, PT, R13, 0xfffffffe, PT ;
 /*0050*/ @!P0 IMAD R6, R13, 0x7fffffff, R0 ;
 /*0060*/ @!P0 LDS R7, [R6] ;
 /*0070*/ EXIT ;
`
	a, err := sass.CheckSharedBounds(parseListing(t, "test", body), sass.SharedLimit{Bytes: 0x1400, BlockX: 32, MaxBlockY: 5})
	if err != nil {
		t.Fatal(err)
	}
	if len(a) != 1 || a[0].Verdict != sass.SharedUnknown {
		t.Fatalf("unexpected accesses %v", a)
	}
}

// Two VIMNMX.U32 instructions over a reloaded register must not share an
// atom key and cancel to zero on subtraction (in either operand order).
func TestSharedVIMNMXKeyCollision(t *testing.T) {
	tests := []struct {
		name string
		src  string
	}{
		{
			name: "const in src1",
			src: `
 /*0000*/ LDG.E R9, [R8.64] ;
 /*0010*/ VIMNMX.U32 R4, R9, 0x10000, PT ;
 /*0020*/ LDG.E R9, [R10.64] ;
 /*0030*/ VIMNMX.U32 R5, R9, 0x10000, PT ;
 /*0040*/ IADD3 R6, R4, -R5, RZ ;
 /*0050*/ STS [R6], RZ ;
 /*0060*/ EXIT ;
`,
		},
		{
			name: "const in src0",
			src: `
 /*0000*/ LDG.E R9, [R8.64] ;
 /*0010*/ VIMNMX.U32 R4, 0x10000, R9, PT ;
 /*0020*/ LDG.E R9, [R10.64] ;
 /*0030*/ VIMNMX.U32 R5, 0x10000, R9, PT ;
 /*0040*/ IADD3 R6, R4, -R5, RZ ;
 /*0050*/ STS [R6], RZ ;
 /*0060*/ EXIT ;
`,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			a, err := sass.CheckSharedBounds(parseListing(t, "test", tt.src), sass.SharedLimit{Bytes: 0x100, BlockX: 32})
			if err != nil {
				t.Fatal(err)
			}
			if len(a) != 1 || a[0].Verdict != sass.SharedUnknown {
				t.Fatalf("got %v, want SharedUnknown", a)
			}
		})
	}
}

// A post-increment loop phi whose symbolic upper bound reaches MaxInt64
// must not wrap into the shared window when adding the access width.
func TestSharedPhiEndOverflow(t *testing.T) {
	const body = `
 /*0000*/ S2R R0, SR_TID.Y ;
 /*0010*/ MOV R1, 0x1 ;
 /*0020*/ IMAD R0, R0, 0x7fffffff, R1 ;
 /*0030*/ MOV R2, RZ ;
 /*0040*/ IMAD R6, R2, 0x7fffffff, R0 ;
 /*0050*/ LDS R7, [R6] ;
 /*0060*/ IADD3 R2, R2, 0x1, RZ ;
 /*0070*/ ISETP.LT.U32.AND P0, PT, R2, 0xffffffff, PT ;
 /*0080*/ @P0 BRA 0x40 ;
 /*0090*/ EXIT ;
`
	a, err := sass.CheckSharedBounds(parseListing(t, "test", body), sass.SharedLimit{Bytes: 0x1400, BlockX: 32, MaxBlockY: 5})
	if err != nil {
		t.Fatal(err)
	}
	if len(a) != 1 || a[0].Verdict != sass.SharedUnknown {
		t.Fatalf("got %v, want SharedUnknown", a)
	}
}
