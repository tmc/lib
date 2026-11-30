package ptxaddr

import (
	"os"
	"strings"
	"testing"
)

func TestCheck(t *testing.T) {
	const prefix = `.entry address() {
		.reg .s32 %i, %off;
        .reg .pred %keep;
		.reg .b64 %base, %wide, %addr;
		.reg .b32 %v<4>;
	`
	for _, tt := range []struct {
		name string
		body string
		want int
	}{
		{"late widening", "mul.lo.s32 %off, %i, 16; cvt.s64.s32 %wide, %off; add.s64 %addr, %base, %wide; ld.global.b32 %v0, [%addr];", 1},
		{"conditional join", "mul.lo.s32 %off, %i, 16; @%keep bra join; mov.s32 %off, 0; join: cvt.s64.s32 %wide, %off; add.s64 %addr, %base, %wide; ld.global.b32 %v0, [%addr];", 1},
		{"wide multiplication", "mul.wide.s32 %wide, %i, 16; add.s64 %addr, %base, %wide; ld.global.b32 %v0, [%addr];", 0},
		{"aligned address", "ld.global.v4.b32 {%v0,%v1,%v2,%v3}, [32];", 0},
		{"misaligned address", "st.global.v4.b32 [36], {%v0,%v1,%v2,%v3};", 1},
		{"unproved address", "ld.global.v4.b32 {%v0,%v1,%v2,%v3}, [%base];", 1},
		{"copy alignment", "cp.async.ca.shared.global [16], [36], 16;", 1},
	} {
		t.Run(tt.name, func(t *testing.T) {
			got, err := Check([]byte(prefix + tt.body + "ret; }"))
			if err != nil || len(got) != tt.want {
				t.Fatalf("got %+v, %v, want %d findings", got, err, tt.want)
			}
		})
	}
}

func TestNVVMVectorAlignment(t *testing.T) {
	source, err := os.ReadFile("../../lineinfo/testdata/forward.ptx")
	if err != nil {
		t.Fatal(err)
	}
	base, err := Check(source)
	if err != nil || len(base) == 0 {
		t.Fatalf("NVVM control: %+v, %v", base, err)
	}
	const load = "ld.global.f32 \t%f1, [%rd6];"
	mutant := strings.Replace(string(source), load,
		"ld.global.v4.b32 {%f1,%f2,%f3,%f4}, [%rd6+4];", 1)
	if mutant == string(source) {
		t.Fatal("fixture has no mutation site")
	}
	got, err := Check([]byte(mutant))
	if err != nil || len(got) <= len(base) {
		t.Fatalf("vector access alignment escaped: %+v, %v", got, err)
	}
}
