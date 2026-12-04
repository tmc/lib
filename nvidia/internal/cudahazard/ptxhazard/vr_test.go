package ptxhazard

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// TestValueRange checks the value-range rules on testdata/vr. A fixture
// marks each expected finding with a trailing "// want: rule ..." comment
// on its line. Every other finding of these rules is an error.
func TestValueRange(t *testing.T) {
	rules := []string{ruleScale, ruleCeilDiv, ruleBound, ruleLoop, ruleDiv}
	files, err := filepath.Glob("testdata/vr/*.ptx")
	if err != nil {
		t.Fatal(err)
	}
	if len(files) == 0 {
		t.Fatal("no fixtures")
	}
	positives := 0
	for _, file := range files {
		t.Run(strings.TrimSuffix(filepath.Base(file), ".ptx"), func(t *testing.T) {
			src, err := os.ReadFile(file)
			if err != nil {
				t.Fatal(err)
			}
			var want []string
			for i, line := range strings.Split(string(src), "\n") {
				_, w, ok := strings.Cut(line, "// want:")
				if !ok {
					continue
				}
				for _, r := range strings.Fields(w) {
					want = append(want, key(i+1, r))
					positives++
				}
			}
			findings, err := CheckPTX(src)
			if err != nil {
				t.Fatal(err)
			}
			var got []string
			for _, f := range findings {
				if slices.Contains(rules, f.Rule) {
					got = append(got, key(f.Line, f.Rule))
				}
			}
			slices.Sort(want)
			slices.Sort(got)
			if !slices.Equal(got, want) {
				t.Errorf("findings %v, want %v", got, want)
			}
		})
	}
	if positives == 0 {
		t.Error("no fixture expects a finding")
	}
}

func key(line int, rule string) string {
	return fmt.Sprintf("%s@%d", rule, line)
}
