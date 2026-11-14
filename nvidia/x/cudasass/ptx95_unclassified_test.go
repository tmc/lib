package cudasass_test

import (
	"github.com/tmc/lib/nvidia/x/cudasass"
	"testing"
)

// No operand-effect witness from nvdisasm 13.5 has qualified these opcodes.
// Recognition elsewhere (for example SM100 instruction summaries) must not
// silently authorize their use by the reordering legality model.
func TestPTX95UnverifiedOpcodesStayUnclassified(t *testing.T) {
	for _, opcode := range []string{"HMUL2", "DMMA", "OMMA", "QSPC", "UTMACMDFLUSH", "DEPBAR.GT", "ELECT"} {
		if _, ok := cudasass.Classify(opcode); ok {
			t.Errorf("%s classified without a qualified operand-effect fixture", opcode)
		}
	}
	// MEMBAR and S2UR already have entries; they are not new claims.
	// HFMA2, ULDC, CS2R, PLOP3, UIADD3 and UISETP are classified on the
	// witness of nvdisasm's own life ranges; see
	// TestDefsUsesAgreesWithLifeRanges. MUFU and HADD2 are, on the
	// per-instruction witness of TestDefsUsesAgreesWithWideLifeRanges, and
	// so is USEL, met in a subroutine the wait classifier follows.
	// DEPBAR is covered only as DEPBAR.LE, on the witness of
	// testdata/liverange/convert.cu.
}
