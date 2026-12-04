package ptxhazard

import (
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"
)

// wantRE matches an expected finding on its own line: // want rule "text".
var wantRE = regexp.MustCompile(`// want (\S+) "([^"]*)"`)

// checkFixtures checks every PTX file in dir against its want comments.
// A file without want comments must produce no finding of rules.
func checkFixtures(t *testing.T, dir string, rules ...string) {
	t.Helper()
	files, err := filepath.Glob(filepath.Join(dir, "*.ptx"))
	if err != nil || len(files) == 0 {
		t.Fatalf("no fixtures in %s: %v", dir, err)
	}
	for _, file := range files {
		t.Run(strings.TrimSuffix(filepath.Base(file), ".ptx"), func(t *testing.T) {
			src, err := os.ReadFile(file)
			if err != nil {
				t.Fatal(err)
			}
			var want []string
			for i, line := range strings.Split(string(src), "\n") {
				for _, m := range wantRE.FindAllStringSubmatch(line, -1) {
					want = append(want, fmt.Sprintf("%d %s %s", i+1, m[1], m[2]))
				}
			}
			findings, err := CheckPTX(src)
			if err != nil {
				t.Fatal(err)
			}
			var got []PTXFinding
			for _, f := range findings {
				if slices.Contains(rules, f.Rule) {
					got = append(got, f)
				}
			}
			used := make([]bool, len(got))
		next:
			for _, w := range want {
				var line int
				var rule, text string
				fmt.Sscanf(w, "%d %s", &line, &rule)
				text = strings.SplitN(w, " ", 3)[2]
				for i, f := range got {
					if !used[i] && f.Line == line && f.Rule == rule && strings.Contains(f.Message+" ", text) {
						used[i] = true
						continue next
					}
				}
				t.Errorf("line %d: missing %s finding containing %q", line, rule, text)
			}
			for i, f := range got {
				if !used[i] {
					t.Errorf("line %d: unexpected %s finding: %s", f.Line, f.Rule, f.Message)
				}
			}
		})
	}
}

func TestSmemRace(t *testing.T) {
	checkFixtures(t, "testdata/smemrace", ruleSmemRace)
}
