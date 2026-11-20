package sass

import (
	"errors"
	"os"
	"os/exec"
	"strings"
	"sync"
	"testing"
)

// isaTablesTracked reports whether the git checkout holding this package
// tracks the generated decoder tables (isa_sm*.gen.go). The private trunk
// does, and there a missing table is a failure. A release module archive
// omits the tables and has no git metadata; there tests that need the
// tables skip.
var isaTablesTracked = sync.OnceValue(func() bool {
	if gitPath == "" {
		return false
	}
	out, err := exec.Command(gitPath, "-C", startWD, "ls-files", "--", "isa_sm*.gen.go").Output()
	return err == nil && strings.TrimSpace(string(out)) != ""
})

// startWD and gitPath are resolved when the test binary starts, before any
// test changes directory or clears PATH. Under go test, startWD is the
// package directory.
var (
	startWD, _ = os.Getwd()
	gitPath, _ = exec.LookPath("git")
)

// allowMissingISATables fails tb if err reports missing ISA tables in a
// checkout that tracks them. Otherwise it returns, and the caller may skip
// or fall back.
func allowMissingISATables(tb testing.TB, err error) {
	tb.Helper()
	if errors.Is(err, ErrNoISATables) && isaTablesTracked() {
		tb.Fatalf("ISA tables are tracked in this checkout but not linked: %v", err)
	}
}

// skipWithoutISATables skips tb if err reports missing ISA tables in a tree
// that has none, such as a release module archive, and fails it if the
// checkout tracks them.
func skipWithoutISATables(tb testing.TB, err error) {
	tb.Helper()
	allowMissingISATables(tb, err)
	if errors.Is(err, ErrNoISATables) {
		tb.Skipf("skipping without ISA tables (release archive): %v", err)
	}
}

// TestISATablesLinked checks that a checkout tracking the decoder tables
// links all three and decodes with each.
func TestISATablesLinked(t *testing.T) {
	if !isaTablesTracked() {
		t.Skip("decoder tables not tracked here (release archive)")
	}
	for _, tc := range []struct {
		sm  string
		tbl *isaArchTable
	}{
		{"sm_90a", &isaTableSM90},
		{"sm_100a", &isaTableSM100},
		{"sm_121a", &isaTableSM120},
	} {
		if len(tc.tbl.dispatch) == 0 {
			t.Errorf("%s: decoder table is tracked but not linked", tc.sm)
			continue
		}
		if _, err := Decode(tc.sm, [16]byte{}); errors.Is(err, ErrNoISATables) {
			t.Errorf("Decode(%q): %v", tc.sm, err)
		}
	}
}
