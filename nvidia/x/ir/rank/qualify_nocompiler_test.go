package rank

import (
	"errors"
	"fmt"
	"os"
	"testing"

	cudahostemu "github.com/tmc/lib/nvidia/x/nn/hostemu"
)

// skipNoCompiler skips t when err says cudahostemu found no host C++
// compiler, and fails it instead when CI is set: a CI run that cannot
// emulate the kernel has checked nothing.
func skipNoCompiler(t testing.TB, err error) {
	t.Helper()
	if !errors.Is(err, cudahostemu.ErrNoCompiler) {
		return
	}
	if os.Getenv("CI") != "" {
		t.Fatalf("CI is set and cudahostemu has no C++ compiler: %v", err)
		return
	}
	t.Skipf("cudahostemu has no C++ compiler; the emulated kernel did not run: %v", err)
}

// verdictTB records whether a helper failed or skipped the test.
type verdictTB struct {
	testing.TB
	failed, skipped bool
}

func (v *verdictTB) Helper()               {}
func (v *verdictTB) Fatalf(string, ...any) { v.failed = true }
func (v *verdictTB) Skipf(string, ...any)  { v.skipped = true }

func TestSkipNoCompiler(t *testing.T) {
	noCompiler := fmt.Errorf("emulate: %w", cudahostemu.ErrNoCompiler)
	tests := []struct {
		name       string
		ci         string
		err        error
		fail, skip bool
	}{
		{"no compiler", "", noCompiler, false, true},
		{"no compiler under CI", "true", noCompiler, true, false},
		{"other error under CI", "true", errors.New("other"), false, false},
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
