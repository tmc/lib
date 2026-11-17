package lower_test

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/ir/lower"
)

func TestDiscoverKernelSpecs(t *testing.T) {
	all := lower.DiscoverKernelSpecs("", "", nil)
	if len(all) < 8 {
		t.Fatalf("DiscoverKernelSpecs returned %d specs, want at least 8", len(all))
	}
	seenDomain := make(map[string]bool)
	for _, sp := range all {
		if sp.Name == "" || sp.Op == "" || sp.Source == nil {
			t.Fatalf("incomplete KernelSpec: %+v", sp)
		}
		seenDomain[sp.Op] = true
	}
	if len(seenDomain) < 5 {
		t.Fatalf("DiscoverKernelSpecs covered %d distinct ops, want >= 5", len(seenDomain))
	}
}
