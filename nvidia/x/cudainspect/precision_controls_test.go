package cudainspect

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudasass"
)

// TestPrecisionClassifiesRecordedControls checks that every opcode in the
// recorded mnemonic controls (cudasass/testdata/mnemonics, nvcc 13.5) is
// either counted or excluded. These kernels use programmatic dependent
// launch, so an opcode treated as ambiguous here blocks precision
// attribution for every PDL kernel on that architecture.
func TestPrecisionClassifiesRecordedControls(t *testing.T) {
	files, err := filepath.Glob("../cudasass/testdata/mnemonics/*.sass")
	if err != nil {
		t.Fatal(err)
	}
	if len(files) != 4 {
		t.Fatalf("found %d recorded controls, want 4: %v", len(files), files)
	}
	for _, f := range files {
		t.Run(filepath.Base(f), func(t *testing.T) {
			b, err := os.ReadFile(f)
			if err != nil {
				t.Fatal(err)
			}
			d, err := cudasass.ParseString(string(b))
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
