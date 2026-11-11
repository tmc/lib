package cuda

import (
	"os"
	"os/exec"
	"regexp"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
)

// unloadedChildEnv marks a test binary started by runWithUnloadedDriver.
const unloadedChildEnv = "CUDA_X_UNLOADED_DRIVER_CHILD"

// runWithUnloadedDriver reports whether the calling test should run its body
// in this process. A host-only test must see the driver unloaded, and a GPU
// test earlier in the same binary (TestEventDoneAcrossRecordings,
// TestModuleOwnership) leaves it loaded, since a loaded driver cannot be
// unloaded. In that case runWithUnloadedDriver reruns the calling test alone
// in a fresh test process, fails t if that run does not pass, and returns
// false. Either way it fails t if the body loads the driver.
func runWithUnloadedDriver(t *testing.T) bool {
	t.Helper()
	if !driver.Loaded() {
		t.Cleanup(func() {
			if driver.Loaded() {
				t.Error("host-only test loaded the driver")
			}
		})
		return true
	}
	if os.Getenv(unloadedChildEnv) != "" {
		t.Fatal("driver loaded in a fresh test process")
	}
	cmd := exec.Command(os.Args[0], "-test.run=^"+regexp.QuoteMeta(t.Name())+"$", "-test.count=1", "-test.v")
	cmd.Env = append(os.Environ(), unloadedChildEnv+"=1")
	out, err := cmd.CombinedOutput()
	// A run that matches no test also exits 0, so require the PASS line.
	if err != nil || !strings.Contains(string(out), "--- PASS: "+t.Name()+" ") {
		t.Fatalf("%s in a fresh process: %v\n%s", t.Name(), err, out)
	}
	return false
}
