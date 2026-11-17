package tracecontract

import (
	"testing"
)

func TestSemver(t *testing.T) {
	valid := []string{
		"v0",
		"v1",
		"v1.2",
		"v12.0",
		"v12.4.1",
		"v1.0.0-alpha.1",
		"v1.0.0-0.3.7+20130313144700",
		"v1.0.0+exp.sha.5114f85",
	}
	for _, v := range valid {
		if !isValidSemver(v) {
			t.Errorf("isValidSemver(%q) = false, want true", v)
		}
	}

	invalid := []string{
		"",
		"1.2.3",
		"v",
		"v01.2.3",
		"v1.02.3",
		"v1.2.03",
		"v1.2.3-",
		"v1.2.3+",
		"v1.2.3-01",
		"v1.2.3.4",
	}
	for _, v := range invalid {
		if isValidSemver(v) {
			t.Errorf("isValidSemver(%q) = true, want false", v)
		}
	}

	ordered := []string{
		"v1.0.0-alpha",
		"v1.0.0-alpha.1",
		"v1.0.0-alpha.beta",
		"v1.0.0-beta",
		"v1.0.0-beta.2",
		"v1.0.0-beta.11",
		"v1.0.0-rc.1",
		"v1.0.0",
		"v12.0",
		"v12.4.1",
	}
	for i := range ordered {
		if got := compareSemver(ordered[i], ordered[i]); got != 0 {
			t.Errorf("compareSemver(%q, %q) = %d, want 0", ordered[i], ordered[i], got)
		}
		for j := i + 1; j < len(ordered); j++ {
			if got := compareSemver(ordered[i], ordered[j]); got >= 0 {
				t.Errorf("compareSemver(%q, %q) = %d, want < 0", ordered[i], ordered[j], got)
			}
			if got := compareSemver(ordered[j], ordered[i]); got <= 0 {
				t.Errorf("compareSemver(%q, %q) = %d, want > 0", ordered[j], ordered[i], got)
			}
		}
	}
	if got := compareSemver("v12.0+a", "v12.0.0+b"); got != 0 {
		t.Errorf("compareSemver build metadata = %d, want 0", got)
	}
}
