package sass_test

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/sass"
)

func TestCheckSharedBoundsCountedLoop(t *testing.T) {
	const body = `
        /*0000*/                   S2UR UR6, SR_CgaCtaId ;
        /*0010*/                   UMOV UR5, 0x400 ;
        /*0020*/                   ULEA UR7, UR6, UR5, 0x18 ;
        /*0030*/                   UMOV UR4, URZ ;
.L_head:
        /*0040*/                   UIADD3 UR4, UPT, UPT, UR4, 0x1, URZ ;
        /*0050*/                   LDS R9, [UR7] ;
        /*0060*/                   UISETP.NE.U32.AND UP0, UPT, UR4, 0x200, UPT ;
        /*0070*/                   UIADD3 UR7, UPT, UPT, UR7, 0x4, URZ ;
        /*0080*/                   BRA.U UP0, .L_head ;
        /*0090*/                   EXIT ;
`
	tests := []struct {
		name    string
		replace []string
		want    sass.SharedVerdict
	}{
		{"exact extent", nil, sass.SharedInBounds},
		{"shorter trip count from nonzero initializer", []string{"UMOV UR4, URZ", "UMOV UR4, 0x1"}, sass.SharedInBounds},
		{"load beyond extent", []string{"0x200, UPT", "0x201, UPT"}, sass.SharedUnknown},
		{"address update may not execute", []string{"UIADD3 UR7", "@UP1 UIADD3 UR7"}, sass.SharedUnknown},
		{"counter skips limit", []string{"UR4, 0x1, URZ", "UR4, 0x3, URZ"}, sass.SharedUnknown},
		{"counter initially equal to limit", []string{"UMOV UR4, URZ", "UMOV UR4, 0x200"}, sass.SharedUnknown},
		{"back edge spins on equality", []string{"BRA.U UP0", "BRA.U !UP0"}, sass.SharedUnknown},
		{"address increment could cross window", []string{"UR7, 0x4, URZ", "UR7, 0x100000, URZ"}, sass.SharedUnknown},
		{"access after address update", []string{
			"LDS R9, [UR7]", "UIADD3 UR7, UPT, UPT, UR7, 0x4, URZ",
			"UIADD3 UR7, UPT, UPT, UR7, 0x4, URZ", "LDS R9, [UR7]",
		}, sass.SharedUnknown},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			src := strings.NewReplacer(tt.replace...).Replace(body)
			d, err := sass.Parse(strings.NewReader("Function : k\n" + src))
			if err != nil {
				t.Fatal(err)
			}
			got, err := sass.CheckSharedBounds(d.Function("k"), sass.SharedLimit{Bytes: 0xc00, BlockX: 512})
			if err != nil {
				t.Fatal(err)
			}
			if len(got) != 1 || got[0].Verdict != tt.want {
				t.Fatalf("accesses = %v, want one %s", got, tt.want)
			}
		})
	}
}
