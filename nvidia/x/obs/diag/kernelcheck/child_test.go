package kernelcheck

import (
	"context"
	"strings"
	"testing"
)

// TestCallChildNoRecursion checks that a process already marked as a child
// refuses to start another, as happens when an executable does not call
// RunChild at startup.
func TestCallChildNoRecursion(t *testing.T) {
	t.Setenv(childEnv, "1")
	_, err := callChild(context.Background(), childRequest{Op: "probe"})
	if err == nil || !strings.Contains(err.Error(), "RunChild") {
		t.Fatalf("callChild in a child = %v, want an error naming RunChild", err)
	}
}
