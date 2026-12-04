package ptxhazard

import (
	"math"
	"os"
	"slices"
	"strconv"
	"strings"
	"testing"
)

// The fixtures are clean-room PTX written from the upstream issues'
// descriptions of each bug and its fix.

// DeepGEMM#490, pack_fp32_into_ue8m0: sf + sf_row_idx * mn with both
// uint32_t, widened only at the pointer add. The fix widens first.
const dg490Pack = `.version 8.3
.target sm_90
.address_size 64
.visible .entry pack(.param .u64 sf, .param .u32 mn, .param .u32 sf_k) {
.reg .pred %p<2>;
.reg .b32 %r<8>;
.reg .b64 %rd<8>;
ld.param.u64 %rd0, [sf];
ld.param.u32 %r0, [mn];
ld.param.u32 %r1, [sf_k];
mov.u32 %r2, %ctaid.y;
setp.ge.u32 %p0, %r2, %r1;
@%p0 bra done;
INDEX
shl.b64 %rd2, %rd1, 2;
add.s64 %rd3, %rd0, %rd2;
ld.global.u32 %r4, [%rd3];
done:
ret;
}
`

// FA2#3096: the split-KV accumulators index rows as
// (bidb * h + bidh) * seqlen_q in int. The parameters are one by-value
// struct whose fields load through a register base; the offsets here are
// arbitrary. The fix computes the row in int64.
const fa3096 = `.version 8.3
.target sm_80
.address_size 64
.visible .entry acc(.param .align 8 .b8 params[64]) {
.reg .b32 %r<8>;
.reg .b64 %rd<8>;
mov.b64 %rd0, params;
add.s64 %rd1, %rd0, 16;
ld.param.u32 %r0, [%rd1+8];
ld.param.u32 %r1, [%rd1+12];
ld.param.u64 %rd2, [params];
mov.u32 %r2, %ctaid.z;
mov.u32 %r3, %ctaid.y;
mul.lo.s32 %r6, %r2, %r0;
add.s32 %r4, %r6, %r3;
ROW
shl.b64 %rd5, %rd4, 2;
add.s64 %rd6, %rd2, %rd5;
st.global.f32 [%rd6], 0f00000000;
ret;
}
`

func kernel(params, body string) string {
	return `.version 8.3
.target sm_80
.address_size 64
.visible .entry k(` + params + `) {
.reg .pred %p<4>;
.reg .b32 %r<8>;
.reg .b64 %rd<8>;
` + body + `
done:
ret;
}
`
}

func TestCheckRanges(t *testing.T) {
	for _, tt := range []struct {
		name     string
		src      string
		contract *Contract
		want     Verdict // for the site at the "mul.lo"/"mad.lo" line; -1: no site
		bound    int64
		pre      string // substring of Site.Pre
	}{
		{
			name: "dg490-bug",
			src:  strings.Replace(dg490Pack, "INDEX", "mul.lo.s32 %r3, %r2, %r0;\ncvt.u64.u32 %rd1, %r3;", 1),
			want: OverflowWitness, bound: math.MaxUint32, pre: "p1",
		},
		{
			name: "dg490-fixed",
			src:  strings.Replace(dg490Pack, "INDEX", "mul.wide.u32 %rd1, %r2, %r0;", 1),
			want: -1,
		},
		{
			// The host bounds mn*sf_k: the guard row < sf_k makes the
			// product row*mn < mn*sf_k.
			name: "dg490-host-contract",
			src:  strings.Replace(dg490Pack, "INDEX", "mul.lo.s32 %r3, %r2, %r0;\ncvt.u64.u32 %rd1, %r3;", 1),
			contract: func() *Contract {
				c := DefaultContract()
				c.Products = []Product{{Terms: []string{"p1", "p2"}, Max: math.MaxUint32}}
				return c
			}(),
			want: ProvedSafe, bound: math.MaxUint32,
		},
		{
			name: "fa3096-bug",
			src:  strings.Replace(fa3096, "ROW", "mul.lo.s32 %r5, %r4, %r1;\ncvt.s64.s32 %rd4, %r5;", 1),
			want: OverflowWitness, bound: math.MaxInt32, pre: "p0@28",
		},
		{
			name: "fa3096-fixed",
			src:  strings.Replace(fa3096, "ROW", "mul.wide.s32 %rd4, %r4, %r1;", 1),
			want: OverflowWitness, bound: math.MaxInt32, pre: "nctaid.z*p0@24", // b*h stays 32-bit
		},
		{
			name: "mask-safe",
			src: kernel(".param .u32 n, .param .u64 b", `ld.param.u32 %r0, [n];
ld.param.u64 %rd0, [b];
and.b32 %r1, %r0, 127;
mul.lo.s32 %r2, %r1, 4096;
cvt.s64.s32 %rd1, %r2;
add.s64 %rd2, %rd0, %rd1;
ld.global.u32 %r3, [%rd2];`),
			want: ProvedSafe, bound: math.MaxInt32,
		},
		{
			// Two loops ahead of a block-scaled index. In FIFO order the
			// second loop's header is reached again on each pass of the
			// first and widens, losing the bound; in program order the
			// first loop settles before the second runs.
			name: "loop-order",
			src: kernel(".param .u32 n, .param .u64 b", `ld.param.u32 %r0, [n];
ld.param.u64 %rd0, [b];
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %tid.x;
mov.u32 %r3, %ntid.x;
mov.u32 %r4, %r2;
first:
add.s32 %r4, %r4, %r3;
setp.lt.s32 %p0, %r4, %r0;
@%p0 bra first;
second:
setp.gt.u32 %p1, %r5, 255;
@%p1 bra second;
mul.lo.s32 %r6, %r1, %r0;
add.s32 %r7, %r2, %r6;
mul.wide.s32 %rd1, %r7, 4;
add.s64 %rd2, %rd0, %rd1;
ld.global.u32 %r3, [%rd2];`),
			want: OverflowWitness, bound: math.MaxInt32, pre: "nctaid.x*p0 <= 2147483647",
		},
		{
			name: "guard-safe",
			src: kernel(".param .u32 n, .param .u64 b", `ld.param.u32 %r0, [n];
ld.param.u64 %rd0, [b];
setp.gt.u32 %p0, %r0, 1024;
@%p0 bra done;
mul.lo.s32 %r2, %r0, 4096;
cvt.s64.s32 %rd1, %r2;
add.s64 %rd2, %rd0, %rd1;
ld.global.u32 %r3, [%rd2];`),
			want: ProvedSafe, bound: math.MaxInt32,
		},
		{
			name: "unsigned-safe",
			src: kernel(".param .u32 n, .param .u64 b", `ld.param.u32 %r0, [n];
ld.param.u64 %rd0, [b];
and.b32 %r1, %r0, 65535;
mul.lo.s32 %r2, %r1, 49152;
cvt.u64.u32 %rd1, %r2;
add.s64 %rd2, %rd0, %rd1;
ld.global.u32 %r3, [%rd2];`),
			want: ProvedSafe, bound: math.MaxUint32,
		},
		{
			name: "signed-witness",
			src: kernel(".param .u32 n, .param .u64 b", `ld.param.u32 %r0, [n];
ld.param.u64 %rd0, [b];
and.b32 %r1, %r0, 65535;
mul.lo.s32 %r2, %r1, 49152;
cvt.s64.s32 %rd1, %r2;
add.s64 %rd2, %rd0, %rd1;
ld.global.u32 %r3, [%rd2];`),
			want: OverflowWitness, bound: math.MaxInt32, pre: "3221176320 <= 2147483647",
		},
		{
			name: "remainder-safe",
			src: kernel(".param .u32 n, .param .u64 b", `ld.param.u32 %r0, [n];
ld.param.u64 %rd0, [b];
min.u32 %r0, %r0, 64;
mov.u32 %r1, %tid.x;
div.u32 %r2, %r1, %r0;
mul.lo.s32 %r3, %r2, %r0;
sub.s32 %r4, %r1, %r3;
mad.lo.s32 %r5, %r4, 33, %r2;
cvt.u64.u32 %rd1, %r5;
add.s64 %rd2, %rd0, %rd1;
ld.global.u32 %r6, [%rd2];`),
			want: ProvedSafe, bound: math.MaxUint32,
		},
		{
			name: "unranged",
			src: kernel(".param .u64 b", `ld.param.u64 %rd0, [b];
ld.global.u32 %r0, [%rd0];
mul.lo.s32 %r1, %r0, 4;
cvt.s64.s32 %rd1, %r1;
add.s64 %rd2, %rd0, %rd1;
ld.global.u32 %r3, [%rd2];`),
			want: Unranged, bound: math.MaxInt32,
		},
		{
			// shf is not modeled: its full 32-bit range is the pass's
			// loss, not an input the contract allows.
			name: "lossy-unranged",
			src: kernel(".param .u32 n, .param .u64 b", `ld.param.u32 %r0, [n];
ld.param.u64 %rd0, [b];
shf.l.wrap.b32 %r1, %r0, %r0, 3;
mul.lo.s32 %r2, %r1, 4;
cvt.s64.s32 %rd1, %r2;
add.s64 %rd2, %rd0, %rd1;
ld.global.u32 %r3, [%rd2];`),
			want: Unranged, bound: math.MaxInt32,
		},
		{
			// Critic C2: a Triton-style row offset pid * n_cols must fire
			// under the mechanical default contract alone.
			name: "triton-default",
			src: kernel(".param .u64 x, .param .u32 n_cols", `ld.param.u64 %rd0, [x];
ld.param.u32 %r0, [n_cols];
mov.u32 %r1, %ctaid.x;
mul.lo.s32 %r2, %r1, %r0;
mul.wide.s32 %rd1, %r2, 4;
add.s64 %rd2, %rd0, %rd1;
ld.global.f32 %f0, [%rd2];`),
			want: OverflowWitness, bound: math.MaxInt32, pre: "nctaid.x*p1",
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			src := strings.Replace(tt.src, ".reg .b64 %rd<8>;", ".reg .b64 %rd<8>;\n.reg .f32 %f<2>;", 1)
			sites, err := CheckRanges([]byte(src), tt.contract)
			if err != nil {
				t.Fatal(err)
			}
			if tt.want == -1 {
				if len(sites) != 0 {
					t.Fatalf("got %+v, want no sites", sites)
				}
				return
			}
			// The site of interest is the last low product.
			lines := strings.Split(src, "\n")
			line := 0
			for i, l := range lines {
				if strings.HasPrefix(l, "mul.lo") || strings.HasPrefix(l, "mad.lo") {
					line = i + 1
				}
			}
			for _, s := range sites {
				if s.Line != line {
					continue
				}
				if (s.Verdict == Unranged) != (s.Reason != "") {
					t.Errorf("verdict %v with reason %q", s.Verdict, s.Reason)
				}
				if s.Verdict != tt.want || s.Bound != tt.bound || !strings.Contains(s.Pre, tt.pre) {
					t.Fatalf("got %v bound %d pre %q, want %v bound %d pre containing %q",
						s.Verdict, s.Bound, s.Pre, tt.want, tt.bound, tt.pre)
				}
				return
			}
			t.Fatalf("no site at line %d in %+v", line, sites)
		})
	}
}

// TestRangeBudget checks that a function whose range pass outgrows the
// work budget gets Unranged sites and one range-budget finding, rather
// than verdicts from a fixed point the pass did not reach.
func TestRangeBudget(t *testing.T) {
	src, err := os.ReadFile("testdata/range/budget_rotate.ptx")
	if err != nil {
		t.Fatal(err)
	}
	sites, err := CheckRanges(src, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(sites) == 0 {
		t.Fatal("no sites")
	}
	for _, s := range sites {
		if s.Verdict != Unranged || s.Reason != lossBudget || s.Pre != "" {
			t.Errorf("line %d: got %v %q %q, want unranged %q", s.Line, s.Verdict, s.Reason, s.Pre, lossBudget)
		}
	}
	findings, err := CheckPTX(src)
	if err != nil {
		t.Fatal(err)
	}
	var got []PTXFinding
	for _, f := range findings {
		switch f.Rule {
		case ruleBudget:
			got = append(got, f)
		case ruleIndex:
			t.Errorf("line %d: index-overflow after the budget ran out: %s", f.Line, f.Message)
		}
	}
	want := PTXFinding{Function: "rotate", Line: 16, Rule: ruleBudget, Severity: "warning",
		Message: "range pass work budget exhausted; " + strconv.Itoa(len(sites)) + " index sites unranged"}
	if len(got) != 1 || got[0] != want {
		t.Errorf("got %+v, want %+v", got, want)
	}
}

// TestPreconditionDeterministic checks that the precondition text does
// not depend on map order. Two bounds of the index tie at the pass's cap,
// where a saturating sum's value depends on the order of its terms.
func TestPreconditionDeterministic(t *testing.T) {
	src, err := os.ReadFile("testdata/range/saturated_pre.ptx")
	if err != nil {
		t.Fatal(err)
	}
	const site = 20 // mad.lo.s32 %r6
	var want string
	for run := range 50 {
		findings, err := CheckPTX(src)
		if err != nil {
			t.Fatal(err)
		}
		i := slices.IndexFunc(findings, func(f PTXFinding) bool { return f.Rule == ruleIndex && f.Line == site })
		if i < 0 {
			t.Fatalf("no index-overflow at line %d: %+v", site, findings)
		}
		got := findings[i].Message
		switch {
		case want == "":
			want = got
		case got != want:
			t.Fatalf("run %d: got %q, want %q", run, got, want)
		}
	}
	// The bound with -1 is the tighter one once the sum is exact about
	// saturation.
	if !strings.Contains(want, "p1 - 1 <= 2147483647") {
		t.Errorf("got %q, want the bound ending in p1 - 1", want)
	}
}

// TestPreconditionTie checks that among equally tight bounds of the same
// length the precondition names the same one whatever their order.
func TestPreconditionTie(t *testing.T) {
	p := &vrPass{k: DefaultContract(), width: map[string]int{}}
	y, z := symPoly("nctaid.y"), symPoly("nctaid.z")
	tests := []struct {
		name string
		ups  []rangePoly
	}{
		{"yz", []rangePoly{y, z}},
		{"zy", []rangePoly{z, y}},
	}
	const want = "nctaid.y <= 2147483647"
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			v := rangeVal(0, vrCap, tt.ups...)
			if got := p.precondition(v, math.MaxInt32); got != want {
				t.Errorf("precondition = %q, want %q", got, want)
			}
		})
	}
}
