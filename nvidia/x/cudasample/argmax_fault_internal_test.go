package cudasample

import (
	"strings"
	"testing"
)

// TestArgmaxFaultEditsApply checks that each edit of the Fault variant
// matches the template as often as it says, so that none silently does
// nothing.
func TestArgmaxFaultEditsApply(t *testing.T) {
	for _, e := range append(argmaxRowEdits, argmaxFaultEdits...) {
		if n := strings.Count(ArgmaxKernelTemplate, e.old); n != e.n {
			t.Errorf("edit %q matches %d times, want %d", e.old, n, e.n)
		}
	}
}

// TestArgmaxEditsCompose checks that the fault edits still match as often
// after the row edits, so that Rows and Fault together apply every edit.
func TestArgmaxEditsCompose(t *testing.T) {
	src := ArgmaxKernelTemplate
	for _, e := range argmaxRowEdits {
		src = strings.Replace(src, e.old, e.new, e.n)
	}
	for _, e := range argmaxFaultEdits {
		if n := strings.Count(src, e.old); n != e.n {
			t.Errorf("after the row edits, edit %q matches %d times, want %d", e.old, n, e.n)
		}
	}
}
