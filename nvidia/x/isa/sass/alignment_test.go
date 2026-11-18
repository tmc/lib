package sass

import (
	"bytes"
	"encoding/hex"
	"os"
	"reflect"
	"strings"
	"testing"

	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
)

// alignFixture returns the listing and kernels of testdata/align, built from
// align.cu for sm_121a (see testdata/align/build.sh).
func alignFixture(t *testing.T) (string, map[string]elfinspect.Kernel) {
	t.Helper()
	sass, err := os.ReadFile("testdata/align/align.sass")
	if err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile("testdata/align/align.cubin.hex")
	if err != nil {
		t.Fatal(err)
	}
	cubin, err := hex.DecodeString(strings.TrimSpace(string(raw)))
	if err != nil {
		t.Fatal(err)
	}
	f, err := elfinspect.OpenCubin(bytes.NewReader(cubin))
	if err != nil {
		t.Fatal(err)
	}
	ks, err := elfinspect.Kernels(f)
	if err != nil {
		t.Fatal(err)
	}
	m := make(map[string]elfinspect.Kernel)
	for _, k := range ks {
		m[k.Name] = k
	}
	return string(sass), m
}

func TestAlignedAccesses(t *testing.T) {
	sass, ks := alignFixture(t)
	tests := []struct {
		name   string
		kernel string
		edit   [2]string // replacement applied to the listing, if any
		want   []AlignedAccess
	}{
		{
			name:   "unguarded vector",
			kernel: "scale4",
			want: []AlignedAccess{
				{Address: 0xd0, Opcode: "LDG.E.128.CONSTANT", Width: 16, ParamOrdinal: 0},
				{Address: 0x130, Opcode: "STG.E.128", Width: 16, ParamOrdinal: 1},
			},
		},
		{
			name:   "scalar",
			kernel: "scale1",
			want: []AlignedAccess{
				{Address: 0xd0, Opcode: "LDG.E.CONSTANT", Width: 4, ParamOrdinal: 0},
				{Address: 0x100, Opcode: "STG.E", Width: 4, ParamOrdinal: 1},
			},
		},
		{
			// The scalar fallback's accesses sit in a loop, whose head has
			// two predecessors, so their addresses are not traced.
			name:   "guarded vector",
			kernel: "scale4guarded",
			want: []AlignedAccess{
				{Address: 0x120, Opcode: "LDG.E.128.CONSTANT", Width: 16, ParamOrdinal: 0, Guard: 0x90, Guarded: true},
				{Address: 0x180, Opcode: "STG.E.128", Width: 16, ParamOrdinal: 1, Guard: 0x90, Guarded: true},
			},
		},
		{
			// A test of the low three bits lets a pointer 8 bytes past a
			// 16-byte boundary through to the vector path.
			name:   "guard too weak",
			kernel: "scale4guarded",
			edit:   [2]string{"UR4, 0xf, UR5", "UR4, 0x7, UR5"},
			want: []AlignedAccess{
				{Address: 0x120, Opcode: "LDG.E.128.CONSTANT", Width: 16, ParamOrdinal: 0},
				{Address: 0x180, Opcode: "STG.E.128", Width: 16, ParamOrdinal: 1},
			},
		},
		{
			// Branching to the fallback when the pointers are aligned sends
			// misaligned ones down the vector path.
			name:   "guard inverted",
			kernel: "scale4guarded",
			edit:   [2]string{"BRA.U UP0,", "BRA.U !UP0,"},
			want: []AlignedAccess{
				{Address: 0x120, Opcode: "LDG.E.128.CONSTANT", Width: 16, ParamOrdinal: 0},
				{Address: 0x180, Opcode: "STG.E.128", Width: 16, ParamOrdinal: 1},
			},
		},
		{
			// A stride of 4 bytes keeps only 4-byte alignment, so the
			// 16-byte access's alignment no longer rests on the pointer.
			name:   "stride not a multiple",
			kernel: "scale4",
			edit:   [2]string{"/*00c0*/                   IMAD.WIDE R2, R7, 0x10, R2", "/*00c0*/                   IMAD.WIDE R2, R7, 0x4, R2"},
			want: []AlignedAccess{
				{Address: 0x130, Opcode: "STG.E.128", Width: 16, ParamOrdinal: 1},
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			text := sass
			if tt.edit[0] != "" {
				if strings.Count(text, tt.edit[0]) != 1 {
					t.Fatalf("edit %q matches %d times", tt.edit[0], strings.Count(text, tt.edit[0]))
				}
				text = strings.Replace(text, tt.edit[0], tt.edit[1], 1)
			}
			d, err := ParseString(text)
			if err != nil {
				t.Fatal(err)
			}
			fn := d.Function(tt.kernel)
			if fn == nil {
				t.Fatalf("no function %s", tt.kernel)
			}
			got, err := AlignedAccesses(fn, ks[tt.kernel])
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(got, tt.want) {
				t.Errorf("AlignedAccesses(%s) =\n%v\nwant\n%v", tt.kernel, got, tt.want)
			}
		})
	}
}

func TestAlignedAccessesNoParamBank(t *testing.T) {
	sass, ks := alignFixture(t)
	d, err := ParseString(sass)
	if err != nil {
		t.Fatal(err)
	}
	k := ks["scale4"]
	k.ParamBank = 0
	if _, err := AlignedAccesses(d.Function("scale4"), k); err == nil {
		t.Fatal("AlignedAccesses with no parameter bank succeeded")
	}
}
