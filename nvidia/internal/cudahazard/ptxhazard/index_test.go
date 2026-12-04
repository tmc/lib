package ptxhazard

import (
	"strings"
	"testing"
)

func TestPTXIndex(t *testing.T) {
	const header = `.version 8.3
.target sm_80
.address_size 64
.visible .entry index(.param .u32 count, .param .u64 base) {
.reg .pred %p;
.reg .b32 %r<4>;
.reg .b64 %rd<3>;
ld.param.u32 %r0, [count];
ld.param.u64 %rd0, [base];
`
	for _, tt := range []struct {
		name string
		body string
		want string // instruction at which to report the warning
	}{
		{"positive", `mul.lo.s32 %r1, %r0, 4;
cvt.s64.s32 %rd1, %r1;
add.u64 %rd2, %rd0, %rd1;
ld.global.b32 %r2, [%rd2];`, "mul.lo.s32"},
		{"wide", `mul.wide.s32 %rd1, %r0, 4;
add.u64 %rd2, %rd0, %rd1;
ld.global.b32 %r2, [%rd2];`, ""},
		{"explicit-entry", `mov.u64 %rd1, count;
ld.param::entry.u32 %r1, [%rd1];
mul.lo.u32 %r2, %r1, 4;
cvt.u64.u32 %rd1, %r2;
ld.global.b32 %r3, [%rd1];`, "mul.lo.u32"},
		{"mad", `mad.lo.u32 %r0, %r0, 4, 3;
mad.wide.u32 %rd1, %r0, 4, %rd0;
st.global.b32 [%rd1+4], %r0;`, "mad.lo.u32"},
		{"only32", `mul.lo.u32 %r1, %r0, 4;
ld.shared.b32 %r2, [%r1];`, ""},
		{"value", `mul.lo.u32 %r1, %r0, 4;
cvt.u64.u32 %rd1, %r1;
st.global.u64 [%rd0], %rd1;`, ""},
		{"otherload", `ld.global.u32 %r0, [%rd0];
mul.lo.s32 %r1, %r0, 4;
cvt.s64.s32 %rd1, %r1;
ld.global.b32 %r2, [%rd1];`, ""},
		{"clobber", `mul.lo.s32 %r1, %r0, 4;
mov.u32 %r1, 0;
cvt.u64.u32 %rd1, %r1;
ld.global.b32 %r2, [%rd1];`, ""},
		{"conditional-clobber", `mul.lo.u32 %r1, %r0, 4;
setp.eq.u32 %p, %r0, 4;
@%p mov.u32 %r1, 0;
cvt.u64.u32 %rd1, %r1;
ld.global.b32 %r2, [%rd1];`, "mul.lo.u32"},
		// Liger #1728: the batch index blockIdx.x / num_heads, here 43,
		// lowered to mul.hi and shr, scales the batch stride in 32 bits.
		{"quotient", `mov.u32 %r1, %ctaid.x;
mul.hi.u32 %r1, %r1, 3196254732;
shr.u32 %r1, %r1, 5;
mul.lo.s32 %r3, %r1, %r0;
cvt.s64.s32 %rd1, %r3;
ld.global.b32 %r2, [%rd1];`, "mul.lo.s32"},
		// The quotient times a constant stays below 2^31.
		{"quotient-safe", `mov.u32 %r1, %ctaid.x;
mul.hi.u32 %r1, %r1, 3196254732;
shr.u32 %r1, %r1, 5;
mul.lo.s32 %r3, %r1, 40;
cvt.s64.s32 %rd1, %r3;
ld.global.b32 %r2, [%rd1];`, ""},
		{"dead", `bra done;
mul.lo.s32 %r1, %r0, 4;
cvt.u64.u32 %rd1, %r1;
ld.global.b32 %r2, [%rd1];
done:`, ""},
	} {
		t.Run(tt.name, func(t *testing.T) {
			src := header + tt.body + "\nret;\n}\n"
			findings, err := CheckPTX([]byte(src))
			if err != nil {
				t.Fatal(err)
			}
			if tt.want == "" {
				if len(findings) != 0 {
					t.Fatalf("got %+v, want no findings", findings)
				}
				return
			}
			line := 1 + strings.Count(src[:strings.Index(src, tt.want)], "\n")
			if len(findings) != 1 {
				t.Fatalf("got %+v, want one %s warning at line %d", findings, ruleIndex, line)
			}
			f := findings[0]
			if f.Rule != ruleIndex || f.Severity != "warning" || !strings.HasPrefix(f.Message, "possible 2^3") || f.Line != line || f.Function != "index" {
				t.Errorf("got %+v, want %s warning at index line %d", f, ruleIndex, line)
			}
		})
	}
}

// TestPTXIndexContract checks that CheckPTXContract holds each entry to
// its own contract: a host bound on the product's terms proves the site
// safe in the entry it names and in no other.
func TestPTXIndexContract(t *testing.T) {
	const src = `.version 8.3
.target sm_80
.address_size 64
.visible .entry bounded(.param .align 8 .b8 params[16]) {
.reg .b32 %r<4>;
.reg .b64 %rd<4>;
ld.param.u32 %r0, [params+8];
ld.param.u32 %r1, [params+12];
ld.param.u64 %rd0, [params];
mul.lo.s32 %r2, %r0, %r1;
cvt.s64.s32 %rd1, %r2;
add.s64 %rd2, %rd0, %rd1;
ld.global.u32 %r3, [%rd2];
ret;
}
.visible .entry other(.param .align 8 .b8 params[16]) {
.reg .b32 %r<4>;
.reg .b64 %rd<4>;
ld.param.u32 %r0, [params+8];
ld.param.u32 %r1, [params+12];
ld.param.u64 %rd0, [params];
mul.lo.s32 %r2, %r0, %r1;
cvt.s64.s32 %rd1, %r2;
add.s64 %rd2, %rd0, %rd1;
ld.global.u32 %r3, [%rd2];
ret;
}
`
	bounded := DefaultContract()
	bounded.Params = map[string]Interval{"p0@8": {1, 256}, "p0@12": {0, 1 << 20}}
	loose := DefaultContract()
	loose.Params = map[string]Interval{"p0@8": {1, 256}}
	for _, tt := range []struct {
		name     string
		contract func(string) *Contract
		want     []string // functions with an index-overflow finding
	}{
		{"default", nil, []string{"bounded", "other"}},
		{"nil-result", func(string) *Contract { return nil }, []string{"bounded", "other"}},
		{"per-entry", func(e string) *Contract {
			if e == "bounded" {
				return bounded
			}
			return nil
		}, []string{"other"}},
		{"one-term", func(string) *Contract { return loose }, []string{"bounded", "other"}},
		{"all", func(string) *Contract { return bounded }, nil},
	} {
		t.Run(tt.name, func(t *testing.T) {
			findings, err := CheckPTXContract([]byte(src), tt.contract)
			if err != nil {
				t.Fatal(err)
			}
			var got []string
			for _, f := range findings {
				if f.Rule == ruleIndex {
					got = append(got, f.Function)
				}
			}
			if strings.Join(got, ",") != strings.Join(tt.want, ",") {
				t.Errorf("index-overflow in %v, want %v (findings %+v)", got, tt.want, findings)
			}
		})
	}
}
