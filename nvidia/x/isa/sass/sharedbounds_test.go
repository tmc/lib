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
		{"branch", "BSSY.RECONVERGENT B0, 0xb0", "BRA 0x50", sass.SharedUnknown},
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
