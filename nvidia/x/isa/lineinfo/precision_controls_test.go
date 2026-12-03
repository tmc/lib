package lineinfo

import (
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/sass"
)

// TestPrecisionClassifiesRecordedControls checks that every opcode in the
// recorded mnemonic controls (cudasass/testdata/mnemonics, nvcc 13.5) is
// either counted or excluded. These kernels use programmatic dependent
// launch, so an opcode treated as ambiguous here blocks precision
// attribution for every PDL kernel on that architecture.
func TestPrecisionClassifiesRecordedControls(t *testing.T) {
	files, err := filepath.Glob("../sass/testdata/mnemonics/*.sass")
	if err != nil {
		t.Fatal(err)
	}
	for _, arch := range []string{"sm_90", "sm_100a", "sm_103a", "sm_120a", "sm_121a"} {
		want := filepath.Join("../sass/testdata/mnemonics", arch+".sass")
		if !slices.Contains(files, want) {
			t.Errorf("missing recorded control %s", want)
		}
	}
	for _, f := range files {
		t.Run(filepath.Base(f), func(t *testing.T) {
			b, err := os.ReadFile(f)
			if err != nil {
				t.Fatal(err)
			}
			d, err := sass.ParseString(string(b))
			if err != nil {
				t.Fatal(err)
			}
			var n int
			for _, fn := range d.Functions {
				for _, inst := range fn.Instructions {
					n++
					if _, _, reason := classifyPrecisionOpcode(inst.Opcode); reason != "" {
						t.Errorf("%s at %#x: %s", fn.Name, inst.Address, reason)
					}
				}
			}
			if n == 0 {
				t.Fatal("no instructions parsed")
			}
		})
	}
}
