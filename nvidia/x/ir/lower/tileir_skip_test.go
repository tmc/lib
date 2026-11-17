package lower

import (
	"errors"
	"fmt"
	"testing"

	cudahostemu "github.com/tmc/lib/nvidia/x/nn/hostemu"
)

// verdictTB records whether a helper failed or skipped the test.
type verdictTB struct {
	testing.TB
	failed, skipped bool
}

func (v *verdictTB) Helper()               {}
func (v *verdictTB) Fatalf(string, ...any) { v.failed = true }
func (v *verdictTB) Skipf(string, ...any)  { v.skipped = true }

// TestSkipNoCompiler checks that a missing C++ compiler skips the test,
// except under CI, where it fails it.
func TestSkipNoCompiler(t *testing.T) {
	noCompiler := fmt.Errorf("verify: %w", cudahostemu.ErrNoCompiler)
	tests := []struct {
		name       string
		ci         string
		err        error
		fail, skip bool
	}{
		{"no compiler", "", noCompiler, false, true},
		{"no compiler under CI", "true", noCompiler, true, false},
		{"other error under CI", "true", errors.New("other"), false, false},
		{"nil under CI", "1", nil, false, false},
		{"nil", "", nil, false, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv("CI", tt.ci)
			v := &verdictTB{TB: t}
			skipNoCompiler(v, tt.err)
			if v.failed != tt.fail || v.skipped != tt.skip {
				t.Errorf("failed=%v skipped=%v, want failed=%v skipped=%v", v.failed, v.skipped, tt.fail, tt.skip)
			}
		})
	}
}
