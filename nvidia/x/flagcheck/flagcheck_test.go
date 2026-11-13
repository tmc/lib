package flagcheck

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// writeModule writes a module with:
//
//	a: a test flag -update (bool) and -n (int, the name of go's -n), in a
//	   test file; -linuxonly in a test file built only on linux; and -dep
//	   from package c, which its test imports; -tagged in a test file
//	   built only with -tags special; and -xflag in its external test
//	   package
//	b: no flags of its own
//	c: registers -dep with a constant name
//	cmd/tool: a command with -out on CommandLine and -k on a FlagSet
func writeModule(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	files := map[string]string{
		"go.mod": "module example.com/m\n\ngo 1.21\n",
		"a/a.go": "package a\n",
		"a/a_test.go": `package a

import (
	"flag"
	"testing"

	_ "example.com/m/c"
)

var update = flag.Bool("update", false, "")
var n = flag.Int("n", 1, "")

func TestA(t *testing.T) { _, _ = *update, *n }
`,
		"a/linux_test.go": `//go:build linux

package a

import "flag"

var linuxOnly = flag.String("linuxonly", "", "")
`,
		"a/tagged_test.go": "//go:build special\n\npackage a\n\nimport \"flag\"\n\nvar tagged = flag.Bool(\"tagged\", false, \"\")\n",
		"a/x_test.go":      "package a_test\n\nimport \"flag\"\n\nvar xflag = flag.String(\"xflag\", \"\", \"\")\n",
		"b/b_test.go":      "package b\n\nimport \"testing\"\n\nfunc TestB(t *testing.T) {}\n",
		"c/c.go": `package c

import fl "flag"

const depName = "dep"

var dep = fl.Duration(depName, 0, "")

// helper has a String method that is not a flag registration.
type helper struct{}

func (helper) String(s string) string { return s }

var _ = helper{}.String("notaflag")
`,
		"c/c_test.go": "package c\n\nimport \"flag\"\n\nvar ctest = flag.Bool(\"ctestonly\", false, \"\")\n",
		"cmd/tool/main.go": `package main

import "flag"

func main() {
	out := flag.String("out", "", "")
	fs := flag.NewFlagSet("sub", flag.ExitOnError)
	k := fs.Int("k", 0, "")
	var verbose bool
	fs.BoolVar(&verbose, "verbose", false, "")
	_, _ = out, k
}
`,
	}
	for name, data := range files {
		file := filepath.Join(dir, filepath.FromSlash(name))
		if err := os.MkdirAll(filepath.Dir(file), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(file, []byte(data), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return dir
}

func target(dir, goos string) Target {
	return Target{Dir: dir, GOOS: goos, GOARCH: "amd64", Env: []string{"GOWORK=off", "GOFLAGS=-mod=mod"}}
}

func TestLoad(t *testing.T) {
	dir := writeModule(t)
	ctx := context.Background()
	sets, err := Load(ctx, target(dir, "darwin"), Test, "./a")
	if err != nil {
		t.Fatal(err)
	}
	a := sets["example.com/m/a"]
	for name, isBool := range map[string]bool{"update": true, "n": false, "dep": false, "xflag": false, "test.run": false, "test.v": false} {
		if got, ok := a[name]; !ok || got != isBool {
			t.Errorf("a: flag %s = %v, %v; want defined, bool %v", name, got, ok, isBool)
		}
	}
	for _, name := range []string{"linuxonly", "ctestonly", "notaflag", "out"} {
		if a.Has(name) {
			t.Errorf("a: has flag %s", name)
		}
	}
	linux, err := Load(ctx, target(dir, "linux"), Test, "./a")
	if err != nil {
		t.Fatal(err)
	}
	if !linux["example.com/m/a"].Has("linuxonly") {
		t.Error("a for linux: no flag linuxonly")
	}
	cmd, err := Load(ctx, target(dir, "linux"), Command, "./cmd/tool")
	if err != nil {
		t.Fatal(err)
	}
	if tool := cmd["example.com/m/cmd/tool"]; !tool.Has("out") || !tool.Has("k") || !tool["verbose"] || tool.Has("test.run") {
		t.Errorf("tool flags %v, want out, k and boolean verbose", tool)
	}
	if _, err := Load(ctx, target(dir, "linux"), Command, "./a"); err == nil || !strings.Contains(err.Error(), "not a command") {
		t.Errorf("Load of a library as a command: %v", err)
	}
	all, err := Load(ctx, target(dir, "linux"), Test, "./...")
	if err != nil {
		t.Fatal(err)
	}
	if !all["example.com/m/b"].Has("test.run") || all["example.com/m/b"].Has("update") {
		t.Errorf("./... b flags %v", all["example.com/m/b"])
	}
}

func TestCheckArgs(t *testing.T) {
	s := Set{"v": true, "out": false}
	tests := []struct {
		args []string
		want []string
	}{
		{[]string{"-v", "-out", "x"}, nil},
		{[]string{"-out=x", "--v"}, nil},
		{[]string{"-out", "-bogus"}, nil}, // -bogus is -out's value
		{[]string{"-bogus", "-v"}, []string{"-bogus"}},
		{[]string{"-v", "file", "-bogus"}, nil}, // flags stop at the first non-flag
		{[]string{"-v", "--", "-bogus"}, nil},
		{[]string{"-h"}, nil},
	}
	for _, tt := range tests {
		var got []string
		for _, p := range CheckArgs(s, tt.args) {
			got = append(got, p.Flag)
		}
		if !slices.Equal(got, tt.want) {
			t.Errorf("CheckArgs(%q) = %q, want %q", tt.args, got, tt.want)
		}
	}
}

func TestParseGoTest(t *testing.T) {
	g, probs := ParseGoTest(strings.Fields("-count=1 -run ^TestA$ -tags cuda -C sub ./a ./b -update -n 3 -args -x"))
	if len(probs) != 0 {
		t.Errorf("problems %v", probs)
	}
	want := GoTest{
		Flags:    []string{"-count=1", "-run", "^TestA$", "-tags", "cuda", "-C", "sub", "-n"},
		Packages: []string{"./a", "./b"},
		Binary:   []string{"-update", "3"},
		Args:     []string{"-x"},
		Tags:     "cuda",
		Dir:      "sub",
	}
	if !slices.Equal(g.Flags, want.Flags) || !slices.Equal(g.Packages, want.Packages) || !slices.Equal(g.Binary, want.Binary) ||
		!slices.Equal(g.Args, want.Args) || g.Tags != want.Tags || g.Dir != want.Dir {
		t.Errorf("ParseGoTest = %+v\nwant %+v", g, want)
	}
	if _, probs := ParseGoTest(strings.Fields("-update ./a")); len(probs) != 1 || probs[0].Flag != "-update" {
		t.Errorf("unknown flag before packages: %v", probs)
	}
}

// TestCheckGoTestAgainstGoTest checks each command line with CheckGoTest
// and then runs it with go test on this host: CheckGoTest must report a
// problem exactly when go test fails.
func TestCheckGoTestAgainstGoTest(t *testing.T) {
	if testing.Short() {
		t.Skip("runs go test")
	}
	dir := writeModule(t)
	tests := []struct {
		line string
		want string // a substring of the one problem, or "" for none
	}{
		{"./a -update", ""},
		{"-count=1 ./a -update=true -v", ""},
		{"./a -args -update -n 3", ""},
		{"./a -dep 1s", ""},
		{"-run TestA ./a", ""},
		{"-update ./a", "before the package list"},
		{"./a -bogus", "not defined"},
		{"./a ./b -update", "example.com/m/b: -update: flag provided but not defined"},
		{"./a -n 3", "go test takes it as its own"},
		{"./a -args -ctestonly", "not defined"},
		{"./b -args -run TestB", "not defined"},
		{"-tags special ./a -tagged", ""},
		{"./a -tagged", "not defined"},
	}
	host := Target{Dir: dir, Env: []string{"GOWORK=off", "GOFLAGS=-mod=mod"}}
	for _, tt := range tests {
		t.Run(tt.line, func(t *testing.T) {
			args := strings.Fields(tt.line)
			probs, err := CheckGoTest(context.Background(), host, args)
			if err != nil {
				t.Fatal(err)
			}
			switch {
			case tt.want == "" && len(probs) != 0:
				t.Errorf("CheckGoTest = %v, want none", probs)
			case tt.want != "" && (len(probs) != 1 || !strings.Contains(probs[0].String(), tt.want)):
				t.Errorf("CheckGoTest = %v, want one problem containing %q", probs, tt.want)
			}
			cmd := exec.Command("go", append([]string{"test", "-count=1"}, args...)...)
			cmd.Dir = dir
			cmd.Env = append(os.Environ(), host.Env...)
			out, err := cmd.CombinedOutput()
			// go test ran the tests only if it passed and said ok for
			// every package: go's own -n prints commands and exits 0.
			ran := err == nil && strings.Count(string(out), "ok  \t") == strings.Count(tt.line, "./")
			if ran == (len(probs) > 0) {
				t.Errorf("go test ran=%v but CheckGoTest found %d problems:\n%s", ran, len(probs), out)
			}
		})
	}
}
