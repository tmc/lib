//go:build unix

package main

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/examples/internal/llmbench"
)

// fakeArm returns an argv that writes a one-run process with the given
// TPOT in milliseconds and tokens, and appends a line to count each start.
func fakeArm(name string, tpotMS float64, tokens string, counter string) Arm {
	em := []int64{100e6, 100e6 + int64(tpotMS*1e6), 100e6 + int64(2*tpotMS*1e6)}
	js := fmt.Sprintf(`{"arm":%q,"prompt":[1,2],"warm":[{"emissions_ns":[%d,%d,%d],"tokens":%s}]}`, name, em[0], em[1], em[2], tokens)
	return Arm{Name: name, Argv: []string{"sh", "-c", fmt.Sprintf("echo x >> %s; printf '%%s' '%s' > {out}/llmbench.json", counter, js)}}
}

func writeSpec(t *testing.T, dir string, s Spec) string {
	t.Helper()
	b, err := json.Marshal(s)
	if err != nil {
		t.Fatal(err)
	}
	name := filepath.Join(dir, "spec.in.json")
	if err := os.WriteFile(name, b, 0o644); err != nil {
		t.Fatal(err)
	}
	return name
}

func lines(t *testing.T, name string) int {
	t.Helper()
	b, err := os.ReadFile(name)
	if err != nil {
		t.Fatal(err)
	}
	return strings.Count(string(b), "\n")
}

func TestABBA(t *testing.T) {
	dir := t.TempDir()
	counter := filepath.Join(dir, "starts")
	spec := writeSpec(t, dir, Spec{
		Blocks: 6,
		A:      fakeArm("slow", 230, "[4,5,6]", counter),
		B:      fakeArm("fast", 150, "[4,5,6]", counter),
	})
	out := filepath.Join(dir, "out")
	if err := abbaCmd([]string{"-spec", spec, "-out", out}); err != nil {
		t.Fatal(err)
	}
	if n := lines(t, counter); n != 24 {
		t.Fatalf("%d processes started, want 24", n)
	}
	for i, want := range []string{"00-slow", "01-fast", "02-fast", "03-slow"} {
		if _, err := os.Stat(filepath.Join(out, want, llmbench.ProcessFile)); err != nil {
			t.Errorf("slot %d: %v", i, err)
		}
	}
	s, err := summarize(out)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(s.TPOT.Ratio-230.0/150) > 1e-3 || !s.TPOT.Beats(0.05) {
		t.Errorf("tpot = %+v, want ratio %.4f that beats 0.05", s.TPOT, 230.0/150)
	}
	// Rerunning resumes: every slot is done, nothing starts.
	if err := abbaCmd([]string{"-spec", spec, "-out", out}); err != nil {
		t.Fatal(err)
	}
	if n := lines(t, counter); n != 24 {
		t.Errorf("resume started %d more processes, want 0", n-24)
	}
}

func TestABBATokenMismatch(t *testing.T) {
	dir := t.TempDir()
	counter := filepath.Join(dir, "starts")
	spec := writeSpec(t, dir, Spec{
		A: fakeArm("a", 200, "[4,5,6]", counter),
		B: fakeArm("b", 100, "[4,5,7]", counter),
	})
	err := abbaCmd([]string{"-spec", spec, "-out", filepath.Join(dir, "out")})
	if err == nil || !strings.Contains(err.Error(), "differ") {
		t.Fatalf("abba with different tokens = %v, want an error about differing tokens", err)
	}
}

func TestABBAFailedArm(t *testing.T) {
	dir := t.TempDir()
	counter := filepath.Join(dir, "starts")
	spec := writeSpec(t, dir, Spec{
		A: fakeArm("a", 200, "[4,5,6]", counter),
		B: Arm{Name: "b", Argv: []string{"sh", "-c", "exit 3"}},
	})
	if err := abbaCmd([]string{"-spec", spec, "-out", filepath.Join(dir, "out")}); err == nil {
		t.Fatal("abba with a failing arm = nil error")
	}
}

func TestReadSpecErrors(t *testing.T) {
	dir := t.TempDir()
	tests := []struct {
		name string
		spec string
	}{
		{"five blocks", `{"blocks":5,"a":{"name":"a","argv":["x"]},"b":{"name":"b","argv":["x"]}}`},
		{"same names", `{"blocks":6,"a":{"name":"a","argv":["x"]},"b":{"name":"a","argv":["x"]}}`},
		{"slash in name", `{"blocks":6,"a":{"name":"a/b","argv":["x"]},"b":{"name":"b","argv":["x"]}}`},
		{"no argv", `{"blocks":6,"a":{"name":"a"},"b":{"name":"b","argv":["x"]}}`},
		{"unknown field", `{"blocks":6,"c":1,"a":{"name":"a","argv":["x"]},"b":{"name":"b","argv":["x"]}}`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			name := filepath.Join(dir, "spec.json")
			os.WriteFile(name, []byte(tt.spec), 0o644)
			if _, err := readSpec(name); err == nil {
				t.Errorf("readSpec(%s) = nil error", tt.spec)
			}
		})
	}
}

func writeRef(t *testing.T, dir string, rows [][]float32, generated []int) {
	t.Helper()
	os.MkdirAll(dir, 0o755)
	f, err := os.Create(filepath.Join(dir, "logits.f32"))
	if err != nil {
		t.Fatal(err)
	}
	if err := llmbench.WriteLogits(f, rows); err != nil {
		t.Fatal(err)
	}
	f.Close()
	meta, _ := json.Marshal(map[string]int{"vocab": len(rows[0])})
	os.WriteFile(filepath.Join(dir, "meta.json"), meta, 0o644)
	toks, _ := json.Marshal(map[string][]int{"generated": generated})
	os.WriteFile(filepath.Join(dir, "tokens.json"), toks, 0o644)
}

func TestGate(t *testing.T) {
	dir := t.TempDir()
	ref := filepath.Join(dir, "ref")
	rows := [][]float32{{1, 2, 30}, {-1, 0, 5}}
	writeRef(t, ref, rows, []int{2, 2})

	write := func(name string, rows [][]float32) string {
		p := filepath.Join(dir, name)
		f, _ := os.Create(p)
		llmbench.WriteLogits(f, rows)
		f.Close()
		return p
	}
	tokens := filepath.Join(dir, "tokens.json")
	os.WriteFile(tokens, []byte("[2,2]"), 0o644)
	badTokens := filepath.Join(dir, "bad-tokens.json")
	os.WriteFile(badTokens, []byte("[2,1]"), 0o644)

	tests := []struct {
		name   string
		logits [][]float32
		tokens string
		pass   bool
	}{
		{"exact", rows, tokens, true},
		{"within tolerance", [][]float32{{1.004, 2, 30.01}, {-1, 0.004, 5}}, tokens, true},
		{"planted perturbation", [][]float32{{1, 2, 30}, {-1, 0.006, 5}}, tokens, false},
		{"rows swapped", [][]float32{rows[1], rows[0]}, "", false},
		{"tokens differ", rows, badTokens, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			args := []string{"-ref", ref, "-logits", write(tt.name+".f32", tt.logits)}
			if tt.tokens != "" {
				args = append(args, "-tokens", tt.tokens)
			}
			err := gateCmd(args)
			if (err == nil) != tt.pass {
				t.Errorf("gate = %v, want pass %v", err, tt.pass)
			}
		})
	}
	if err := gateCmd([]string{"-ref", ref, "-logits", write("short.f32", rows[:1])}); err == nil {
		t.Error("gate with a missing row = nil error")
	}
}

func TestReadSpecBlocks(t *testing.T) {
	dir := t.TempDir()
	name := filepath.Join(dir, "spec.json")
	arms := `"a":{"name":"a","argv":["x"]},"b":{"name":"b","argv":["x"]}`
	os.WriteFile(name, []byte(`{`+arms+`}`), 0o644)
	s, err := readSpec(name)
	if err != nil || s.Blocks != llmbench.MinBlocks {
		t.Fatalf("spec without blocks = %+v, %v; want %d blocks", s, err, llmbench.MinBlocks)
	}
	for _, n := range []int{1, 2, 4, 5} {
		os.WriteFile(name, []byte(fmt.Sprintf(`{"blocks":%d,%s}`, n, arms)), 0o644)
		if _, err := readSpec(name); err == nil || !strings.Contains(err.Error(), "need at least 6") {
			t.Errorf("spec with %d blocks: err = %v, want a refusal naming the minimum", n, err)
		}
	}
}
