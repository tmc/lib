package main

import (
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"
)

// graph builds a graph from compact lane specs: "id tier status dep:kind...".
func graph(specs ...string) *Graph {
	g := &Graph{}
	for _, s := range specs {
		f := strings.Fields(s)
		l := &Lane{ID: f[0], Tier: f[1], Status: f[2]}
		for _, d := range f[3:] {
			lane, kind, _ := strings.Cut(d, ":")
			l.Deps = append(l.Deps, Dep{Lane: lane, Kind: kind})
		}
		g.Lanes = append(g.Lanes, l)
	}
	return g
}

func TestCheck(t *testing.T) {
	tests := []struct {
		name  string
		lanes []string
		want  []string
	}{
		{"ok", []string{"01 supporting on-main", "02 supporting in-progress 01:needs", "70 bigger-bet not-started 02:needs 01:gate"}, nil},
		{"duplicate", []string{"01 supporting unknown", "01 supporting unknown"}, []string{"lane 01: listed twice"}},
		{"bad tier", []string{"01 support unknown"}, []string{`lane 01: unknown tier "support"`}},
		{"bad status", []string{"01 supporting landed"}, []string{`lane 01: unknown status "landed"`}},
		{"bad kind", []string{"01 supporting unknown", "02 supporting unknown 01:maybe"}, []string{`lane 02: dependency on 01 has unknown kind "maybe"`}},
		{"unknown dep", []string{"01 supporting unknown 09:needs"}, []string{"lane 01: depends on unknown lane 09"}},
		{"self", []string{"01 supporting unknown 01:soft"}, []string{"lane 01: depends on itself"}},
		{"landed before prereq", []string{"01 supporting not-started", "02 supporting on-main 01:needs"}, []string{"lane 02 is on-main, but lane 01 it needs is not started"}},
		{"done before gate", []string{"75 bigger-bet not-started", "77 bigger-bet done 75:gate"}, []string{"lane 77 is done, but lane 75 it waits on the gate of is not started"}},
		{"landed before soft prereq", []string{"01 supporting not-started", "02 supporting on-main 01:soft"}, nil},
		{"landed before unknown prereq", []string{"01 supporting unknown", "02 supporting on-main 01:needs"}, nil},
		{"supporting into bet", []string{"68 big-bet unknown", "05 supporting unknown 68:soft"}, []string{"lane 05 (supporting) depends on bet lane 68 (big-bet)"}},
		{"table stakes into bet", []string{"70 bigger-bet unknown", "13 table-stakes unknown 70:needs"}, []string{"lane 13 (table-stakes) depends on bet lane 70 (bigger-bet)"}},
		{"validation into bet", []string{"62 bigger-bet unknown", "87 validation unknown 62:needs"}, nil},
		{"bet into bet", []string{"68 big-bet unknown", "82 bigger-bet unknown 68:needs"}, nil},
		{"cycle", []string{"01 supporting unknown 03:needs", "02 supporting unknown 01:gate", "03 supporting unknown 02:needs"}, []string{"cycle of needs and gate dependencies: 01 -> 03 -> 02 -> 01"}},
		{"soft cycle", []string{"68 big-bet unknown 69:needs", "69 big-bet unknown 68:soft"}, nil},
		{"two cycles", []string{"01 supporting unknown 02:needs", "02 supporting unknown 01:needs", "03 supporting unknown 04:needs", "04 supporting unknown 03:needs"},
			[]string{"cycle of needs and gate dependencies: 01 -> 02 -> 01", "cycle of needs and gate dependencies: 03 -> 04 -> 03"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := graph(tt.lanes...).check(); !slices.Equal(got, tt.want) {
				t.Errorf("check:\n got %q\nwant %q", got, tt.want)
			}
		})
	}
}

// summary is a lane's extracted fields, apart from the reasons.
func summary(l *Lane) string {
	s := fmt.Sprintf("%s %s %s %s %s", l.ID, l.Tier, l.Bet, l.Status, l.StatusDate)
	for _, d := range l.Deps {
		s += " " + d.Lane + ":" + d.Kind
	}
	return strings.Join(strings.Fields(s), " ")
}

func TestExtract(t *testing.T) {
	g, err := extract("testdata/prompts")
	if err != nil {
		t.Fatal(err)
	}
	var got []string
	for _, l := range g.Lanes {
		got = append(got, summary(l))
	}
	want := []string{
		"05 supporting unknown",
		"13 table-stakes unknown 05:needs",
		"68 big-bet not-started 2026-11-08 69:needs 13:needs",
		"69 big-bet not-started 2026-11-08 68:soft",
		"75 bigger-bet II not-started 2026-11-08 87:needs",
		"77 bigger-bet II in-progress 2026-11-09 68:gate 69:gate 75:gate 13:soft",
		"87 validation not-started 2026-11-08 13:needs",
	}
	if !slices.Equal(got, want) {
		t.Errorf("extract:\n got %q\nwant %q", got, want)
	}
	if why := g.Lanes[2].Deps[0].Why; why != "**Lane 69**: the step descriptor and the abort word." {
		t.Errorf("continuation lines not joined into the reason: %q", why)
	}
	if g.Lanes[1].Title != "Prefix Cache" || g.Lanes[0].Title != "Hardware cvt Quantization" {
		t.Errorf("titles = %q, %q", g.Lanes[0].Title, g.Lanes[1].Title)
	}
	if probs := g.check(); len(probs) > 0 {
		t.Errorf("extracted graph does not check: %q", probs)
	}
}

func writeGraph(t *testing.T, g *Graph) string {
	t.Helper()
	var b bytes.Buffer
	if err := g.write(&b); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "lanes.json")
	if err := os.WriteFile(path, b.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestRun(t *testing.T) {
	good := writeGraph(t, graph("01 supporting not-started", "02 supporting unknown 01:needs"))
	bad := writeGraph(t, graph("01 supporting unknown 09:needs"))
	unknownField := filepath.Join(t.TempDir(), "lanes.json")
	os.WriteFile(unknownField, []byte(`{"lanes": [{"id": "01", "tier": "supporting", "status": "unknown", "depends": ["02"]}]}`), 0o644)
	tests := []struct {
		name   string
		args   []string
		code   int
		stdout string
		stderr string
	}{
		{"check ok", []string{"check", "-f", good}, 0, "2 lanes, 1 dependencies: ok", ""},
		{"check fails", []string{"check", "-f", bad}, 1, "lane 01: depends on unknown lane 09", ""},
		{"unknown field", []string{"check", "-f", unknownField}, 1, "", `unknown field "depends"`},
		{"extract", []string{"extract", "-prompts", "testdata/prompts"}, 0, `"id": "77"`, ""},
		{"extract without dir", []string{"extract"}, 2, "", "usage:"},
		{"no command", nil, 2, "", "usage:"},
		{"unknown command", []string{"graph"}, 2, "", "usage:"},
		{"status unknown lane", []string{"status", "-f", good, "07", "done"}, 1, "", "no lane 07"},
		{"status bad value", []string{"status", "-f", good, "01", "finished"}, 1, "", `unknown status "finished"`},
		{"status refused", []string{"status", "-f", good, "02", "on-main"}, 1, "", "lane 02 is on-main, but lane 01 it needs is not started"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var stdout, stderr bytes.Buffer
			if code := run(tt.args, &stdout, &stderr); code != tt.code {
				t.Errorf("exit %d, want %d\nstdout:\n%s\nstderr:\n%s", code, tt.code, &stdout, &stderr)
			}
			if !strings.Contains(stdout.String(), tt.stdout) || !strings.Contains(stderr.String(), tt.stderr) {
				t.Errorf("stdout:\n%s\nwant %q\nstderr:\n%s\nwant %q", &stdout, tt.stdout, &stderr, tt.stderr)
			}
		})
	}
}

func TestStatusWrites(t *testing.T) {
	now = func() time.Time { return time.Date(2026, 11, 10, 12, 0, 0, 0, time.UTC) }
	defer func() { now = time.Now }()
	path := writeGraph(t, graph("01 supporting not-started", "02 supporting unknown 01:needs"))
	before, _ := os.ReadFile(path)
	var stdout, stderr bytes.Buffer
	if code := run([]string{"status", "-f", path, "02", "on-main"}, &stdout, &stderr); code != 1 {
		t.Fatalf("refused status: exit %d", code)
	}
	if after, _ := os.ReadFile(path); !bytes.Equal(before, after) {
		t.Fatal("a refused status rewrote the file")
	}
	if code := run([]string{"status", "-f", path, "01", "on-main", "abc123", "report.md"}, &stdout, &stderr); code != 0 {
		t.Fatalf("exit %d: %s", code, &stderr)
	}
	g, err := readGraph(path)
	if err != nil {
		t.Fatal(err)
	}
	l := g.Lanes[0]
	if l.Status != "on-main" || l.StatusDate != "2026-11-10" || !slices.Equal(l.Evidence, []string{"abc123", "report.md"}) {
		t.Errorf("lane 01 = %+v", l)
	}
}
