package sass_test

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/sass"
)

// barrierInIf is
//
//	if (threadIdx.x < 64) { s[threadIdx.x] = v; __syncthreads(); }
//	__syncthreads();
const barrierInIf = `
        /*0000*/                   S2R R0, SR_TID.X ;
        /*0010*/                   ISETP.GE.U32.AND P0, PT, R0, 0x40, PT ;
        /*0020*/               @P0 BRA ` + "`" + `(.L_x_0) ;
        /*0030*/                   STS [R0+0x400], R3 ;
        /*0040*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
.L_x_0:
        /*0050*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0060*/                   EXIT ;
`

func TestCheckBarriers(t *testing.T) {
	tests := []struct {
		name  string
		body  string
		block [3]int
		max   int
		want  []string // address, "proved" or "unknown", and a part of the reason
	}{
		{"divergent", barrierInIf, [3]int{128, 1, 1}, 0, []string{"0x40 proved threadIdx.x=0 waits here while threadIdx.x=64 skips"}},
		{"all threads take it", barrierInIf, [3]int{64, 1, 1}, 0, nil},
		{"block unknown", barrierInIf, [3]int{}, 0, []string{"0x40 unknown blockDim.x is not known"}},
		{
			name: "lane zero",
			body: `
        /*0000*/                   S2R R0, SR_TID.X ;
        /*0010*/                   LOP3.LUT R1, R0, 0x1f, RZ, 0xc0, !PT ;
        /*0020*/                   ISETP.NE.AND P0, PT, R1, RZ, PT ;
        /*0030*/               @P0 BRA ` + "`" + `(.L_x_0) ;
        /*0040*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
.L_x_0:
        /*0050*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0060*/                   EXIT ;
`,
			block: [3]int{64, 1, 1},
			want:  []string{"0x40 proved threadIdx.x=0 waits here while threadIdx.x=1 skips"},
		},
		{
			name: "both sides",
			body: `
        /*0000*/                   S2R R0, SR_TID.X ;
        /*0010*/                   ISETP.GE.U32.AND P0, PT, R0, 0x40, PT ;
        /*0020*/               @P0 BRA ` + "`" + `(.L_x_0) ;
        /*0030*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0040*/                   BRA ` + "`" + `(.L_x_1) ;
.L_x_0:
        /*0050*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
.L_x_1:
        /*0060*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0070*/                   EXIT ;
`,
			block: [3]int{128, 1, 1},
		},
		{
			name: "barrier after the join only",
			body: `
        /*0000*/                   S2R R0, SR_TID.X ;
        /*0010*/                   ISETP.NE.AND P0, PT, R0, RZ, PT ;
        /*0020*/               @P0 BRA ` + "`" + `(.L_x_0) ;
        /*0030*/                   STS [R0+0x400], R3 ;
.L_x_0:
        /*0040*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0050*/                   EXIT ;
`,
			block: [3]int{128, 1, 1},
		},
		{
			// The skipping side exits: no later barrier pairs with it.
			name: "early return",
			body: `
        /*0000*/                   S2R R0, SR_TID.X ;
        /*0010*/                   ISETP.GE.U32.AND P0, PT, R0, 0x40, PT ;
        /*0020*/               @P0 EXIT ;
        /*0030*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0040*/                   EXIT ;
`,
			block: [3]int{128, 1, 1},
		},
		{
			// Threads 64 and up have left: every thread that reaches the
			// branch takes the barrier.
			name: "after an early exit",
			body: `
        /*0000*/                   S2R R0, SR_TID.X ;
        /*0010*/                   ISETP.GE.U32.AND P1, PT, R0, 0x40, PT ;
        /*0020*/               @P1 EXIT ;
        /*0030*/                   ISETP.GE.U32.AND P0, PT, R0, 0x40, PT ;
        /*0040*/               @P0 BRA ` + "`" + `(.L_x_0) ;
        /*0050*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
.L_x_0:
        /*0060*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0070*/                   EXIT ;
`,
			block: [3]int{128, 1, 1},
		},
		{
			name: "guarded after an early exit",
			body: `
        /*0000*/                   S2R R0, SR_TID.X ;
        /*0010*/                   ISETP.GE.U32.AND P1, PT, R0, 0x40, PT ;
        /*0020*/               @P1 EXIT ;
        /*0030*/                   ISETP.GT.U32.AND P0, PT, R0, 0x3f, PT ;
        /*0040*/              @!P0 BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0050*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0060*/                   EXIT ;
`,
			block: [3]int{128, 1, 1},
		},
		{
			// As ptxas writes barrierInIf: the barrier under the guard.
			name: "guarded",
			body: `
        /*0000*/                   S2R R0, SR_TID.X ;
        /*0010*/                   ISETP.GT.U32.AND P0, PT, R0, 0x3f, PT ;
        /*0020*/              @!P0 BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0030*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0040*/                   EXIT ;
`,
			block: [3]int{128, 1, 1},
			want:  []string{"0x20 proved threadIdx.x=0 waits here while threadIdx.x=64 skips it under the guard @!P0"},
		},
		{
			name: "in a loop",
			body: `
        /*0000*/                   S2R R0, SR_TID.X ;
        /*0010*/                   MOV R4, RZ ;
.L_x_1:
        /*0020*/                   ISETP.GE.U32.AND P0, PT, R0, 0x40, PT ;
        /*0030*/               @P0 BRA ` + "`" + `(.L_x_0) ;
        /*0040*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
.L_x_0:
        /*0050*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0060*/                   IADD3 R4, PT, PT, R4, 0x1, RZ ;
        /*0070*/                   ISETP.NE.AND P1, PT, R4, 0x4, PT ;
        /*0080*/               @P1 BRA ` + "`" + `(.L_x_1) ;
        /*0090*/                   EXIT ;
`,
			block: [3]int{128, 1, 1},
		},
		{
			// threadIdx.x - 64 is huge, unsigned, for the first 64 threads.
			name: "unsigned condition",
			body: `
        /*0000*/                   S2R R0, SR_TID.X ;
        /*0010*/                   IADD3 R2, PT, PT, R0, -0x40, RZ ;
        /*0020*/                   ISETP.GE.U32.AND P0, PT, R2, 0x40, PT ;
        /*0030*/               @P0 BRA ` + "`" + `(.L_x_0) ;
        /*0040*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
.L_x_0:
        /*0050*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0060*/                   EXIT ;
`,
			block: [3]int{128, 1, 1},
			want:  []string{"0x40 proved threadIdx.x=64 waits here while threadIdx.x=0 skips"},
		},
		{
			name: "condition on a parameter",
			body: `
        /*0000*/                   LDC R0, c[0x0][0x380] ;
        /*0010*/                   ISETP.GE.U32.AND P0, PT, R0, 0x40, PT ;
        /*0020*/               @P0 BRA ` + "`" + `(.L_x_0) ;
        /*0030*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
.L_x_0:
        /*0040*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0050*/                   EXIT ;
`,
			block: [3]int{128, 1, 1},
			want:  []string{"0x30 unknown not a function of threadIdx.x"},
		},
		{
			name: "named barrier count",
			body: `
        /*0000*/                   BAR.SYNC 0x1, 0x100 ;
        /*0010*/                   BAR.ARV 0x2, 0x80 ;
        /*0020*/                   BAR.SYNC 0x3, 0x800 ;
        /*0030*/                   EXIT ;
`,
			block: [3]int{128, 1, 1},
			want:  []string{"0x0 proved 256 threads, more than the 128", "0x20 proved more than a CTA can have"},
		},
		{
			// A one-dimensional block, as a Go caller writes it.
			name: "named barrier count, 1D block",
			body: `
        /*0000*/                   BAR.SYNC 0x1, 0x100 ;
        /*0010*/                   EXIT ;
`,
			block: [3]int{128},
			want:  []string{"0x0 proved 256 threads, more than the 128"},
		},
		{
			// if (threadIdx.x >= 512) under a block of 128: no thread waits.
			name: "named barrier count, guard no thread passes",
			body: `
        /*0000*/                   S2R R0, SR_TID.X ;
        /*0010*/                   ISETP.GE.U32.AND P0, PT, R0, 0x200, PT ;
        /*0020*/               @P0 BAR.SYNC 0x1, 0x200 ;
        /*0030*/                   EXIT ;
`,
			block: [3]int{128, 1, 1},
			want:  []string{"0x20 unknown no thread every launch has"},
		},
		{
			// The guard comes from a parameter: blockDim may make it false.
			name: "named barrier count, unknown guard",
			body: `
        /*0000*/                   LDC R0, c[0x0][0x0] ;
        /*0010*/                   ISETP.GE.U32.AND P0, PT, R0, 0x200, PT ;
        /*0020*/               @P0 BAR.SYNC 0x1, 0x200 ;
        /*0030*/                   EXIT ;
`,
			block: [3]int{128, 1, 1},
			want:  []string{"0x20 unknown"},
		},
		{
			name: "named barrier count, guarded thread 0",
			body: `
        /*0000*/                   S2R R0, SR_TID.X ;
        /*0010*/                   ISETP.NE.U32.AND P0, PT, R0, RZ, PT ;
        /*0020*/              @!P0 BAR.SYNC 0x1, 0x200 ;
        /*0030*/                   EXIT ;
`,
			block: [3]int{128, 1, 1},
			want:  []string{"0x20 proved 512 threads"},
		},
		{
			name: "named barrier count, branched around",
			body: `
        /*0000*/                   S2R R0, SR_TID.X ;
        /*0010*/                   ISETP.GE.U32.AND P0, PT, R0, 0x40, PT ;
        /*0020*/               @P0 BRA ` + "`" + `(.L_x_0) ;
        /*0030*/                   BAR.SYNC 0x1, 0x200 ;
.L_x_0:
        /*0040*/                   EXIT ;
`,
			block: [3]int{128, 1, 1},
			want:  []string{"0x30 unknown not shown that a thread reaches it"},
		},
		{
			name: "named barrier count over launch bounds",
			body: `
        /*0000*/                   BAR.SYNC 0x1, 0x100 ;
        /*0010*/                   BAR.SYNC 0x2, 0x80 ;
        /*0020*/                   EXIT ;
`,
			max:  128,
			want: []string{"0x0 proved 256 threads, more than the 128 a block of this kernel can have"},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			fn := parseListing(t, "k", tt.body)
			got, err := sass.CheckBarriers(fn, tt.block, tt.max)
			if err != nil {
				t.Fatal(err)
			}
			if len(got) != len(tt.want) {
				t.Fatalf("issues %v, want %q", got, tt.want)
			}
			for i, w := range tt.want {
				addr, rest, _ := strings.Cut(w, " ")
				kind, part, _ := strings.Cut(rest, " ")
				g := got[i]
				if s := g.String(); !strings.HasPrefix(s, addr+" ") || g.Proved != (kind == "proved") || !strings.Contains(g.Reason, part) {
					t.Errorf("issue %d: %v, want %s", i, g, w)
				}
			}
		})
	}
}

func TestCheckNilFunction(t *testing.T) {
	if _, err := sass.CheckBarriers(nil, [3]int{}, 0); err == nil || !strings.Contains(err.Error(), "nil function") {
		t.Errorf("CheckBarriers(nil) err = %v, want nil function", err)
	}
	if _, err := sass.CheckSharedBounds(nil, sass.SharedLimit{}); err == nil || !strings.Contains(err.Error(), "nil function") {
		t.Errorf("CheckSharedBounds(nil) err = %v, want nil function", err)
	}
}

func TestBarrierBranchUniformity(t *testing.T) {
	const body = `
        /*0000*/                   LDCU UR8, c[0x0][0x360] ;
        /*0010*/                   USHF.R.U32.HI UR5, URZ, 0x1, UR8 ;
        /*0020*/                   UISETP.NE.U32.AND UP0, UPT, UR5, URZ, UPT ;
        /*0030*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0040*/                   BRA.U !UP0, ` + "`" + `(.L_x_0) ;
        /*0050*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
.L_x_0:
        /*0060*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0070*/                   EXIT ;
`
	for _, tt := range []struct {
		name, old, repl string
		want            int
	}{
		{"constant", "", "", 0},
		{"warp", "LDCU UR8, c[0x0][0x360]", "S2UR UR8, SR_WARPID", 1},
		{"indexed", "0x360", "UR9+0x360", 1},
		{"guarded", "USHF", "@UP1 USHF", 1},
		{"predicate clobber", "BAR.SYNC.DEFER_BLOCKING 0x0", "UISETP.NE.U32.AND UP0, UPT, UR7, URZ, UPT", 1},
		{"other predicate", "!UP0", "UP1", 1},
		{"guarded branch", "BRA.U", "@P1 BRA.U", 1},
		{"second input", "UR5, URZ, UPT", "UR5, UR6, UPT", 1},
		{"predicated write", "BAR.SYNC.DEFER_BLOCKING 0x0", "@UP1 UISETP.NE.U32.AND UP0, UPT, UR5, URZ, UPT", 1},
	} {
		t.Run(tt.name, func(t *testing.T) {
			fn := parseListing(t, "k", strings.Replace(body, tt.old, tt.repl, 1))
			got, err := sass.CheckBarriers(fn, [3]int{}, 0)
			if err != nil || len(got) != tt.want {
				t.Fatalf("got %v, %v, want %d issues", got, err, tt.want)
			}
		})
	}
}
