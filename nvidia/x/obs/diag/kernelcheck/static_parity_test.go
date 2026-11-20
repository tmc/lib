package kernelcheck_test

import (
	"os"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/diag/kernelcheck"
)

// TestCheckStaticParityNeedsReference checks that SASS parity compares a
// supplied listing with a native decode, and that a check with only one of
// the two reports NoSASSReference instead of comparing a listing with
// itself, which is equal whatever the cubin holds.
func TestCheckStaticParityNeedsReference(t *testing.T) {
	const (
		cubinPath = "../../../isa/sass/testdata/roundtrip/sm121a-roundtrip.cubin.hex"
		sassPath  = "../../../isa/sass/testdata/roundtrip/sm121a-roundtrip.sass"
		kernel    = "addk"
	)
	cubin, err := kernelcheck.ReadCubin(cubinPath)
	if err != nil {
		t.Fatal(err)
	}
	listing, err := os.ReadFile(sassPath)
	if err != nil {
		t.Fatal(err)
	}
	_, nativeErr := sass.DecodeCUBINFunction(cubin, kernel)
	lc := kernelcheck.DefaultLaunchParams().LaunchContract()

	for _, tt := range []struct {
		name    string
		listing string
		native  bool // decode natively; false forces nvdisasm or none
		want    string
	}{
		{"listing without native decode", string(listing), false, kernelcheck.NoSASSReference},
		{"native decode without listing", "", true, kernelcheck.NoSASSReference},
		{"listing and native decode", string(listing), true, "equal"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if tt.native && nativeErr != nil {
				t.Skipf("no native decode of %s: %v", kernel, nativeErr)
			}
			checker := kernelcheck.Checker{}
			if !tt.native {
				checker = kernelcheck.WithoutNativeDecode(checker)
			}
			res, err := checker.CheckStatic(cubin, tt.listing, kernel, lc)
			if err != nil {
				t.Fatal(err)
			}
			if got := res.Facts.SASSParity; got != tt.want {
				t.Errorf("SASSParity = %q, want %q", got, tt.want)
			}
		})
	}
}
