package cudasass_test

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/cudasass"
)

// TestLabelWithLifeRangeComment reads a label that nvdisasm
// --print-life-ranges follows with its table border, as in
// cudalowering/testdata/lowering.sm90.rr24.life.sass.
func TestLabelWithLifeRangeComment(t *testing.T) {
	d, err := cudasass.ParseString(`	.section	.text.k,"ax",@progbits
.text.k:
        /*0000*/                   EXIT ;                // |   1   |        |
.L_x_0:                                                  // +.......+........+
        /*0010*/                   BRA ` + "`" + `(.L_x_0);      // |   1   |        |
`)
	if err != nil {
		t.Fatal(err)
	}
	if got := d.Functions[0].Labels[".L_x_0"]; got != 0x10 {
		t.Errorf("label .L_x_0 = %#x, want 0x10 (labels %v)", got, d.Functions[0].Labels)
	}
}
