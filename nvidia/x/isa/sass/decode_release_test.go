//go:build release

package sass

import (
	"errors"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
)

func TestReleaseExcludesISATables(t *testing.T) {
	if hasNativeISATables() {
		t.Fatal("hasNativeISATables() = true under -tags release, want false")
	}
	for _, tc := range []struct {
		name string
		tbl  *isaArchTable
	}{
		{"SM90", &isaTableSM90},
		{"SM100", &isaTableSM100},
		{"SM120", &isaTableSM120},
	} {
		if tc.tbl.strBlob != "" || len(tc.tbl.dispatch) != 0 || len(tc.tbl.classes) != 0 {
			t.Errorf("%s table populated under -tags release: strBlob=%d dispatch=%d classes=%d",
				tc.name, len(tc.tbl.strBlob), len(tc.tbl.dispatch), len(tc.tbl.classes))
		}
	}

	var nop [16]byte
	for _, sm := range []string{"sm_90a", "sm_100a", "sm_120", "sm_121a"} {
		if _, err := Decode(sm, nop); !errors.Is(err, cuda.ErrUnsupported) {
			t.Errorf("Decode(%q) err = %v, want wrapping cuda.ErrUnsupported", sm, err)
		}
	}

	cb := mustReadCubinHex(t, "testdata/roundtrip/sm121a-roundtrip.cubin.hex")
	if _, err := DecodeCUBIN(cb); !errors.Is(err, cuda.ErrUnsupported) {
		t.Fatalf("DecodeCUBIN err = %v, want wrapping cuda.ErrUnsupported", err)
	}
}
