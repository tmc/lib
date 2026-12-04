package ptxhazard

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// TestGlobalFixtures checks the global-memory rules against the PTX in
// testdata/global. A line ending in "// want <rule> [text]" must be
// reported by that rule, with text in the message if given, and no other
// line may be. A line may carry several "// want" clauses.
func TestGlobalFixtures(t *testing.T) {
	files, err := filepath.Glob("testdata/global/*.ptx")
	if err != nil {
		t.Fatal(err)
	}
	if len(files) == 0 {
		t.Fatal("no fixtures")
	}
	for _, file := range files {
		t.Run(strings.TrimSuffix(filepath.Base(file), ".ptx"), func(t *testing.T) {
			src, err := os.ReadFile(file)
			if err != nil {
				t.Fatal(err)
			}
			var want []string
			text := map[string]string{}
			for i, line := range strings.Split(string(src), "\n") {
				clauses := strings.Split(line, "// want ")
				for _, w := range clauses[1:] {
					rule, msg, _ := strings.Cut(strings.TrimSpace(w), " ")
					key := fmt.Sprintf("%d %s", i+1, rule)
					want = append(want, key)
					text[key] = msg
				}
			}
			slices.Sort(want)
			findings, err := CheckPTX(src)
			if err != nil {
				t.Fatal(err)
			}
			var got []string
			for _, f := range findings {
				if f.Rule != ruleRMW && f.Rule != ruleCrossCTA {
					continue
				}
				key := fmt.Sprintf("%d %s", f.Line, f.Rule)
				got = append(got, key)
				if !strings.Contains(f.Message, text[key]) {
					t.Errorf("line %d: message %q does not contain %q", f.Line, f.Message, text[key])
				}
			}
			slices.Sort(got)
			if !slices.Equal(got, want) {
				t.Errorf("findings %q, want %q", got, want)
				for _, f := range findings {
					t.Logf("%+v", f)
				}
			}
		})
	}
}
