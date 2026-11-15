package cudasample

import (
	"strings"
	"testing"
)

// TestArgmaxFaultEditsApply checks that each edit of the Fault variant
// matches the template as often as it says, so that none silently does
// nothing.
func TestArgmaxFaultEditsApply(t *testing.T) {
	for _, e := range argmaxFaultEdits {
		if n := strings.Count(ArgmaxKernelTemplate, e.old); n != e.n {
			t.Errorf("edit %q matches %d times, want %d", e.old, n, e.n)
		}
	}
}
