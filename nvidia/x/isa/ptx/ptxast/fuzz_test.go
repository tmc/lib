package ptxast

import (
	"reflect"
	"testing"
)

func FuzzRoundTrip(f *testing.F) {
	f.Add(".entry k(.param .u64 p)\n{\n.reg .b32 %r<2>;\n@!%p1 ld.global.v2.f32 {%f1, _}, [%rd1+-8];\nret;\n}\n")
	f.Add(".version 9.5\n.target sm_121a\n.global .align 4 .u32 t[2] = {1, 2};\n")
	f.Add(".entry k() { setp.lt.and.s32 %p1|%p2, %r1, -7, !%p3; call.uni (r), f, (a, b); }")
	f.Fuzz(func(t *testing.T, src string) {
		a, err := ParseString(src)
		if err != nil {
			return
		}
		out := a.String()
		b, err := ParseString(out)
		if err != nil {
			t.Fatalf("reparse: %v\n%s", err, out)
		}
		if out2 := b.String(); out2 != out {
			t.Fatalf("print is not a fixpoint:\n%s\n----\n%s", out, out2)
		}
		clearLines(a)
		clearLines(b)
		if !reflect.DeepEqual(a, b) {
			t.Fatalf("reparsed tree differs:\n%s", out)
		}
	})
}
