package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

// In testdata/wrap.ptx, entry wrap computes a 32-bit product of a
// parameter, widens it with cvt.s64.s32, and stores through it: ptxhazard
// reports index-overflow at the mul.lo.s32 and ptxaddr reports trunc32 at
// the st.global. Entry safe has no findings. Entry caller calls helper.

func TestRun(t *testing.T) {
	src, err := os.ReadFile("testdata/wrap.ptx")
	if err != nil {
		t.Fatal(err)
	}
	corpus := t.TempDir()
	// Each instance gets its own copy of the one file, as in a corpus
	// where several instances share a translation unit.
	instances := map[string]string{
		"lib/wrap/hit":    "wrap",
		"lib/wrap/flow":   "wrap",
		"lib/wrap/scope":  "safe",
		"lib/wrap/scope2": "safe",
		"lib/wrap/class":  "wrap",
		"lib/wrap/zero":   "wrap",
		"lib/wrap/unloc":  "wrap",
		"lib/wrap/neg":    "wrap",
		"lib/wrap/clean":  "safe",
	}
	var entries strings.Builder
	for name, entry := range instances {
		dir := filepath.Join(corpus, filepath.FromSlash(name))
		if err := os.MkdirAll(dir, 0o777); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "kernel.ptx"), src, 0o666); err != nil {
			t.Fatal(err)
		}
		entries.WriteString(name + "\t" + entry + "\n")
	}
	labels := strings.Join([]string{
		"# instance\tbug\tclass\tlocator",
		"lib/wrap/hit\tB-hit\tint-overflow\tre:^mul\\.lo\\.s32\\s",
		"lib/wrap/flow\tB-flow\tint-overflow\tre:^cvt\\.s64\\.s32\\s",
		"lib/wrap/flow\tB-flow-align\talign16\tre:^cvt\\.s64\\.s32\\s",
		"lib/wrap/scope\tB-scope\tint-overflow\tre:^st\\.global\\.u32\\s",
		"lib/wrap/scope2\tB-scope-site\tint-overflow\tre:^mul\\.lo\\.s32\\s",
		"lib/wrap/class\tB-class\tmbarrier-init\tre:^mul\\.lo\\.s32\\s",
		"lib/wrap/zero\tB-zero\tdiv-zero\tre:^div\\.s32\\s",
		"lib/wrap/unloc\tB-unloc\tlogic\tunlocated:host check",
		"lib/wrap/missing\tB-missing\tint-overflow\tre:^mul",
		"",
	}, "\n")
	lf := filepath.Join(t.TempDir(), "labels.tsv")
	ef := filepath.Join(t.TempDir(), "entries.tsv")
	if err := os.WriteFile(lf, []byte(labels), 0o666); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(ef, []byte(entries.String()), 0o666); err != nil {
		t.Fatal(err)
	}

	var jw, sw bytes.Buffer
	if err := run(corpus, lf, ef, nil, &jw, &sw); err != nil {
		t.Fatal(err)
	}
	summary := sw.String()

	tests := []struct {
		bug, want string
	}{
		{"B-hit", "yes"},              // finding on the site
		{"B-flow", "yes"},             // finding downstream of the site
		{"B-flow-align", "no"},        // located, but no align16 finding there
		{"B-scope", "no"},             // the finding is in another entry
		{"B-scope-site", "unlocated"}, // the site is in another entry
		{"B-class", "no"},             // right line, wrong class
		{"B-zero", "unlocated"},       // locator matches nothing
		{"B-unloc", "unlocated"},      // declared unlocated
		{"B-missing", "no-ptx"},       // no kernel.ptx
	}
	for _, tt := range tests {
		if got := bugStatus(t, summary, tt.bug); got != tt.want {
			t.Errorf("%s: status %q, want %q", tt.bug, got, tt.want)
		}
	}
	if !strings.Contains(summary, "| lib/wrap/zero | B-zero | div-zero | unlocated | 0 | 0 | 0 | locator matched 0 sites |") {
		t.Errorf("zero-match locator not reported as such:\n%s", summary)
	}
	for _, want := range []string{
		"- negative instances: 2\n",
		"| ptxhazard/index-overflow | 1 | 0 |",
		"| ptxaddr/trunc32 | 0 | 2 |",
		"| yes | 1 | 3 | 1 | ptxaddr/trunc32@27(flow) |",
		"| ptxhazard/index-overflow | int-overflow | 5 | 5 | 1 | 1 | 1 |",
		"- bugs: 2 yes, 3 no, 3 unlocated, 0 no-scope, 1 no-ptx; yes/(yes+no) = 2/5 = 40.0%; yes/all = 2/9 = 22.2%",
	} {
		if !strings.Contains(summary, want) {
			t.Errorf("summary lacks %q:\n%s", want, summary)
		}
	}

	// JSON lines: scoped findings only, so the safe instances add none.
	var rows []Finding
	dec := json.NewDecoder(&jw)
	for dec.More() {
		var f Finding
		if err := dec.Decode(&f); err != nil {
			t.Fatal(err)
		}
		rows = append(rows, f)
	}
	for _, f := range rows {
		if instances[f.Instance] != "wrap" || f.Function != "wrap" {
			t.Errorf("unscoped row %+v", f)
		}
	}
	if len(rows) == 0 {
		t.Error("no JSON rows")
	}
}

// bugStatus returns the status column of bug's row in the Bugs table.
func bugStatus(t *testing.T, summary, bug string) string {
	t.Helper()
	for _, line := range strings.Split(summary, "\n") {
		f := strings.Split(line, " | ")
		if len(f) > 4 && f[1] == bug {
			return f[3]
		}
	}
	t.Fatalf("no row for %s in:\n%s", bug, summary)
	return ""
}

func TestScope(t *testing.T) {
	src, err := os.ReadFile("testdata/wrap.ptx")
	if err != nil {
		t.Fatal(err)
	}
	m, err := ptxast.Parse(src)
	if err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		entry string
		want  []string
	}{
		{"wrap", []string{"wrap"}},
		{"caller", []string{"caller", "helper"}},
		{"absent", nil},
	}
	for _, tt := range tests {
		var got []string
		for name := range scope(m, tt.entry) {
			got = append(got, name)
		}
		slices.Sort(got)
		if !slices.Equal(got, tt.want) {
			t.Errorf("scope(%s) = %v, want %v", tt.entry, got, tt.want)
		}
	}
}
