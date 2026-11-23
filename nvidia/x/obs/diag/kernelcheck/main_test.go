package kernelcheck

import (
	"os"
	"testing"
)

// TestMain lets the test binary serve the child processes that native
// tests start through [RunChild].
func TestMain(m *testing.M) {
	RunChild()
	os.Exit(m.Run())
}
