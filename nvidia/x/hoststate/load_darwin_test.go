package hoststate

import (
	"math"
	"os/exec"
	"strconv"
	"strings"
	"testing"
)

// TestSampleMatchesSysctl checks the decoded vm.loadavg struct against the
// sysctl command's own rendering of it.
func TestSampleMatchesSysctl(t *testing.T) {
	out, err := exec.Command("sysctl", "-n", "vm.loadavg").Output()
	if err != nil {
		t.Skipf("sysctl: %v", err)
	}
	f := strings.Fields(strings.Trim(strings.TrimSpace(string(out)), "{}"))
	if len(f) != 3 {
		t.Fatalf("sysctl -n vm.loadavg = %q", out)
	}
	want, err := strconv.ParseFloat(f[0], 64)
	if err != nil {
		t.Fatal(err)
	}
	s, err := Sample()
	if err != nil {
		t.Fatal(err)
	}
	// The kernel recomputes the averages every 5 seconds, so the two
	// reads can straddle an update.
	if math.Abs(s.Load1-want) > 0.25*want+1 {
		t.Fatalf("Sample load1 %.2f, sysctl says %.2f", s.Load1, want)
	}
}
