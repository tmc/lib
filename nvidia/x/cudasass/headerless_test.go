package cudasass

import (
	"reflect"
	"strings"
	"testing"
)

// bareSASS is the shape nvdisasm --binary prints for raw instruction bytes:
// instructions with their encodings and no section or kernel header.
const bareSASS = `        /*0000*/                   MOV R1, c[0x0][0x28] ;        /* 0x00000a0000017a02 */
                                                                     /* 0x000fe40000000f00 */
        /*0010*/                   IADD3 R2, R2, 0x1, RZ ;       /* 0x0000000102027810 */
                                                                     /* 0x000fca0007ffe0ff */
        /*0020*/                   EXIT ;                        /* 0x000000000000794d */
                                                                     /* 0x000fea0003800000 */
`

func TestParseHeaderless(t *testing.T) {
	tests := []struct {
		name      string
		input     string
		functions []string
		addrs     []uint64
		err       string
	}{
		{
			name:      "bare binary listing",
			input:     bareSASS,
			functions: []string{"default"},
			addrs:     []uint64{0x00, 0x10, 0x20},
		},
		{
			name:      "listing with headers",
			input:     twoKernelSASS,
			functions: []string{"alpha", "beta"},
			addrs:     []uint64{0x00, 0x10, 0x00, 0x10},
		},
		{
			name:  "instruction before first header",
			input: "        /*0000*/                   NOP ;\n" + twoKernelSASS,
			err:   "outside section",
		},
		{
			name:  "instruction after header-less banner",
			input: "//--------------------- SYMBOLS --------------------------\n        /*0000*/                   NOP ;\n",
			err:   "outside section",
		},
		{
			name:  "instruction between kernels",
			input: twoKernelSASS + "        /*0000*/                   NOP ;\n",
			err:   "outside section",
		},
		{
			name:  "header after bare instructions",
			input: bareSASS + ".text.k:\n        /*0030*/                   EXIT ;\n",
			err:   "instruction at 0x0000 outside section: header \".text.k:\" follows it",
		},
		{
			name:  "banner after bare instructions",
			input: bareSASS + "//--------------------- SYMBOLS --------------------------\n",
			err:   "outside section",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			d, err := ParseString(tt.input)
			if tt.err != "" {
				if err == nil || !strings.Contains(err.Error(), tt.err) {
					t.Fatalf("Parse error = %v, want %q", err, tt.err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			var names []string
			var addrs []uint64
			for _, fn := range d.Functions {
				names = append(names, fn.Name)
				for _, inst := range fn.Instructions {
					addrs = append(addrs, inst.Address)
				}
			}
			if !reflect.DeepEqual(names, tt.functions) {
				t.Errorf("functions = %v, want %v", names, tt.functions)
			}
			if !reflect.DeepEqual(addrs, tt.addrs) {
				t.Errorf("addresses = %#x, want %#x", addrs, tt.addrs)
			}
			if err := sectionsReparse(d); err != nil {
				t.Error(err)
			}
		})
	}
}

// TestParseHeaderlessEncoding checks that a bare listing keeps both words
// of each encoding, which is what TestEncodingRoundTrip compares.
func TestParseHeaderlessEncoding(t *testing.T) {
	d, err := ParseString(bareSASS)
	if err != nil {
		t.Fatal(err)
	}
	fn := d.Function("default")
	if fn == nil || len(fn.Instructions) != 3 {
		t.Fatalf("Function(default) = %+v, want 3 instructions", fn)
	}
	if got, want := fn.Instructions[2].Encoding, (Encoding{Lo: 0x000000000000794d, Hi: 0x000fea0003800000}); got != want {
		t.Errorf("EXIT encoding = %#x, want %#x", got, want)
	}
}
