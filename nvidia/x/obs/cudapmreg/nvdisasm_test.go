package cudapmreg

import (
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"testing"
)

// TestRetargetDecodes checks with nvdisasm, an oracle outside this package,
// that the retargeted reads decode as SR_SNAP_PM<i> and the clock reads as
// SR_CLOCKLO. Set CUDAPMREG_NVDISASM to the nvdisasm path to run it.
func TestRetargetDecodes(t *testing.T) {
	nvdisasm := os.Getenv("CUDAPMREG_NVDISASM")
	if nvdisasm == "" {
		t.Skip("CUDAPMREG_NVDISASM not set")
	}
	cubin, err := Cubin()
	if err != nil {
		t.Fatal(err)
	}
	p, err := Retarget(cubin, []int{0, 1, 2}, func(old uint8) (uint8, bool) { return old + 0x10, true })
	if err != nil {
		t.Fatal(err)
	}
	count := func(image []byte) map[string]int {
		path := filepath.Join(t.TempDir(), "probe.cubin")
		if err := os.WriteFile(path, image, 0o644); err != nil {
			t.Fatal(err)
		}
		out, err := exec.Command(nvdisasm, path).CombinedOutput()
		if err != nil {
			t.Fatalf("nvdisasm: %v\n%s", err, out)
		}
		n := map[string]int{}
		for _, m := range regexp.MustCompile(`CS2U?R(?:\.32)? U?R\d+, (SR_[A-Z_]+\d*)`).FindAllStringSubmatch(string(out), -1) {
			n[m[1]]++
		}
		return n
	}
	before, after := count(cubin), count(p.Bytes)
	for i := range 8 {
		pm, snap := "SR_PM"+string(rune('0'+i)), "SR_SNAP_PM"+string(rune('0'+i))
		if before[pm] != Sets || before[snap] != 0 {
			t.Errorf("original: %s=%d %s=%d, want %d and 0", pm, before[pm], snap, before[snap], Sets)
		}
		if after[pm] != 0 || after[snap] != Sets {
			t.Errorf("retargeted: %s=%d %s=%d, want 0 and %d", pm, after[pm], snap, after[snap], Sets)
		}
	}
	for _, m := range []map[string]int{before, after} {
		if m["SR_CLOCKLO"] != Sets {
			t.Errorf("SR_CLOCKLO reads = %d, want %d", m["SR_CLOCKLO"], Sets)
		}
	}
	keys := func(m map[string]int) []string {
		var k []string
		for s := range m {
			k = append(k, s)
		}
		slices.Sort(k)
		return k
	}
	t.Logf("before %v; after %v", keys(before), keys(after))
}
