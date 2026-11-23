package receiptcmd

import (
	"os"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/diag/kernelcheck"
)

// TestMain lets the test binary serve the child processes kernelcheck
// starts when a test builds or re-times a receipt on a GPU.
func TestMain(m *testing.M) {
	kernelcheck.RunChild()
	os.Exit(m.Run())
}
