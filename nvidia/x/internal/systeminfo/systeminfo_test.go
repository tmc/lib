package systeminfo

import (
	"runtime"
	"testing"
)

func TestReadLoadAvg(t *testing.T) {
	if runtime.GOOS != "darwin" && runtime.GOOS != "linux" {
		t.Skip("no load average on " + runtime.GOOS)
	}
	// A running test keeps the host's load above zero, so all zeros means
	// the read failed.
	if got := ReadLoadAvg(); got == [3]float64{} {
		t.Fatalf("ReadLoadAvg = %v", got)
	}
}
