package ptxhazard

import (
	"testing"
)

// TestCheckRangesContract checks the per-entry results: each entry's
// contract, its symbolic upper bounds with their symbols' intervals,
// and entries with no site.
func TestCheckRangesContract(t *testing.T) {
	const src = `.version 8.3
.target sm_80
.address_size 64
.visible .entry prod(.param .align 8 .b8 params[16]) {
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
.visible .entry none(.param .u64 none_param_0) {
.reg .b64 %rd<2>;
ld.param.u64 %rd0, [none_param_0];
st.global.u64 [%rd0], %rd0;
ret;
}
`
	k := DefaultContract()
	k.Params = map[string]Interval{"p0@8": {1, 256}}
	fs, err := CheckRangesContract([]byte(src), func(e string) *Contract {
		if e == "prod" {
			return k
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(fs) != 2 || fs[0].Function != "prod" || fs[1].Function != "none" {
		t.Fatalf("got %+v, want prod and none", fs)
	}
	if len(fs[1].Sites) != 0 || fs[1].Exhausted {
		t.Errorf("none: %+v, want no sites", fs[1])
	}
	if len(fs[0].Sites) != 1 {
		t.Fatalf("prod: %d sites, want 1", len(fs[0].Sites))
	}
	s := fs[0].Sites[0]
	found := false
	for _, u := range s.Uppers {
		if u.String() == "p0@12*p0@8" {
			found = true
		}
	}
	if !found {
		t.Errorf("uppers %v lack p0@12*p0@8", s.Uppers)
	}
	if s.Vars["p0@8"] != (Interval{1, 256}) || s.Vars["p0@12"] != (Interval{0, 1<<31 - 1}) {
		t.Errorf("vars %v", s.Vars)
	}
	f, err := CheckRangesEntry([]byte(src), "prod", nil)
	if err != nil {
		t.Fatal(err)
	}
	if f.Sites[0].Vars["p0@8"] != (Interval{0, 1<<31 - 1}) {
		t.Errorf("CheckRangesEntry with the default contract: vars %v", f.Sites[0].Vars)
	}
	if _, err := CheckRangesEntry([]byte(src), "missing", nil); err == nil {
		t.Error("CheckRangesEntry found a missing entry")
	}
}
