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
	rules := []string{ruleScale, ruleCeilDiv, ruleBound, ruleLoop, ruleDiv, ruleShl, ruleAdd}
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

// TestScaleContract checks that ctaid-scale takes %nctaid.y from the
// entry's contract: a host that launches at most 1024 blocks in y keeps
// %ctaid.y << 15 below 2^25.
func TestScaleContract(t *testing.T) {
	src, err := os.ReadFile("testdata/vr/head_row.ptx")
	if err != nil {
		t.Fatal(err)
	}
	src = []byte(strings.Replace(string(src), "shl.b32 %r2, %r1, 9;", "shl.b32 %r2, %r1, 15;", 1))
	small := DefaultContract()
	small.Grid[1] = Interval{1, 1024}
	for _, tt := range []struct {
		name     string
		contract *Contract
		want     int
	}{
		{"default", nil, 1},
		{"grid-y-1024", small, 0},
	} {
		t.Run(tt.name, func(t *testing.T) {
			findings, err := CheckPTXContract(src, func(string) *Contract { return tt.contract })
			if err != nil {
				t.Fatal(err)
			}
			n := 0
			for _, f := range findings {
				if f.Rule == ruleScale {
					n++
				}
			}
			if n != tt.want {
				t.Errorf("%d ctaid-scale findings, want %d: %+v", n, tt.want, findings)
			}
		})
	}
}
