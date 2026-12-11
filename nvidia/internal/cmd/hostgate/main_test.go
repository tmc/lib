package main

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/gotest"
)

func report(tests ...gotest.Test) *gotest.Report { return &gotest.Report{Tests: tests} }

func TestStressChanges(t *testing.T) {
	pass := func(name string) gotest.Test { return gotest.Test{Package: "p", Name: name, Status: gotest.Pass} }
	fail := func(name string) gotest.Test { return gotest.Test{Package: "p", Name: name, Status: gotest.Fail} }
	skip := func(name string) gotest.Test { return gotest.Test{Package: "p", Name: name, Status: gotest.Skip} }
	results := []checkResult{
		// TestA passes everywhere. TestB fails at GOMAXPROCS=1. TestC does
		// not run when contended. TestD fails some runs in every arm.
		// TestE fails one of three contended runs. TestF always skips.
		{Name: "test/nvidia@base", report: report(pass("TestA"), pass("TestB"), pass("TestC"), fail("TestD"), pass("TestD"), pass("TestD"), pass("TestE"), pass("TestE"), pass("TestE"), skip("TestF"))},
		{Name: "test/nvidia@gomaxprocs1", report: report(pass("TestA"), fail("TestB"), pass("TestC"), pass("TestD"), fail("TestD"), pass("TestE"), pass("TestE"), pass("TestE"), skip("TestF"))},
		{Name: "test/nvidia@contended", report: report(pass("TestA"), pass("TestB"), fail("TestD"), fail("TestD"), pass("TestD"), pass("TestE"), fail("TestE"), pass("TestE"), skip("TestF"))},
		{Name: "gofmt", report: nil},
	}
	var got []string
	for _, c := range stressChanges(results) {
		got = append(got, fmt.Sprintf("%s base=%s gomaxprocs1=%s contended=%s", c.test, c.arms["base"], c.arms["gomaxprocs1"], c.arms["contended"]))
	}
	want := []string{
		"p.TestB base=pass gomaxprocs1=fail contended=pass",
		"p.TestC base=pass gomaxprocs1=pass contended=not run",
		"p.TestD base=fail 1, pass 2 gomaxprocs1=fail 1, pass 1 contended=fail 2, pass 1",
		"p.TestE base=pass gomaxprocs1=pass contended=fail 1, pass 2",
	}
	if strings.Join(got, "\n") != strings.Join(want, "\n") {
		t.Fatalf("changes:\n%s\nwant:\n%s", strings.Join(got, "\n"), strings.Join(want, "\n"))
	}
}

func TestSelectArms(t *testing.T) {
	c := goTestCheck("test/nvidia", ".", "")
	arms := stressChecks(c, 1, 1, 2)
	tests := []struct{ only, want string }{
		{"", "test/nvidia@base test/nvidia@gomaxprocs1 test/nvidia@contended test/nvidia@parallel"},
		{"parallel", "test/nvidia@parallel"},
		{"base,parallel", "test/nvidia@base test/nvidia@parallel"},
		{"bogus", ""},
	}
	for _, tt := range tests {
		var names []string
		for _, a := range selectArms(arms, tt.only) {
			names = append(names, a.name)
		}
		if got := strings.Join(names, " "); got != tt.want {
			t.Errorf("selectArms(%q) = %q, want %q", tt.only, got, tt.want)
		}
	}
}

func TestBurnCPU(t *testing.T) {
	if _, err := exec.LookPath("pgrep"); err != nil {
		t.Skip("no pgrep")
	}
	children := func() int {
		out, _ := exec.Command("pgrep", "-P", strconv.Itoa(os.Getpid()), "yes").Output()
		return len(strings.Fields(string(out)))
	}
	stop, err := burnCPU(3)
	if err != nil {
		t.Fatal(err)
	}
	if n := children(); n != 3 {
		stop()
		t.Fatalf("%d yes processes while burning 3", n)
	}
	stop()
	if n := children(); n != 0 {
		t.Fatalf("%d yes processes left after stop", n)
	}
}

// TestStress runs hostgate -stress on a module whose test passes only with
// more than one P, repeating each arm twice.
func TestStress(t *testing.T) {
	if testing.Short() {
		t.Skip("builds and runs hostgate")
	}
	dir := t.TempDir()
	bin := filepath.Join(dir, "hostgate")
	if out, err := exec.Command("go", "build", "-o", bin, ".").CombinedOutput(); err != nil {
		t.Fatalf("build hostgate: %v\n%s", err, out)
	}
	root := filepath.Join(dir, "root")
	files := map[string]string{
		"nvidia/go.mod":   "module example.com/nvidia\n\ngo 1.21\n",
		"examples/go.mod": "module example.com/examples\n\ngo 1.21\n",
		"nvidia/p/p_test.go": `package p

import (
	"runtime"
	"testing"
)

func TestSteady(t *testing.T) {}

func TestNeedsTwoPs(t *testing.T) {
	if runtime.GOMAXPROCS(0) < 2 {
		t.Fatal("GOMAXPROCS=1")
	}
}
`,
		"nvidia/p/example_test.go": `package p

import "fmt"

func Example() {
	fmt.Println("hi")
	// Output: hi
}
`,
	}
	for name, body := range files {
		p := filepath.Join(root, filepath.FromSlash(name))
		os.MkdirAll(filepath.Dir(p), 0o755)
		if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	cmd := exec.Command(bin, "-root", root, "-run", "test/nvidia,gofmt", "-pkg", "./p", "-stress", "-stress-burn", "1", "-stress-count", "2", "-stress-parallel", "3")
	cmd.Env = append(os.Environ(), "GOTOOLCHAIN=local", "GOFLAGS=")
	out, err := cmd.CombinedOutput()
	if err == nil {
		t.Fatalf("hostgate -stress succeeded with a failing arm:\n%s", out)
	}
	for _, want := range []string{
		"STRESS: 1 tests are unstable across runs and arms",
		"test/nvidia example.com/nvidia/p.TestNeedsTwoPs: base=pass gomaxprocs1=fail contended=pass parallel=pass",
		// Examples run once per go test whatever -count says, so each
		// repetition is its own go test.
		"PASS (", "tests: 6 passed",
		// Three concurrent instances, each running go test twice.
		"instances; tests: 18 passed",
		"[failed: example.com/nvidia/p.TestNeedsTwoPs (2 times)]",
		"HOST: ",
	} {
		if !strings.Contains(string(out), want) {
			t.Errorf("output lacks %q:\n%s", want, out)
		}
	}
	if strings.Contains(string(out), "==> gofmt") {
		t.Errorf("-stress ran a non-test check:\n%s", out)
	}
}

// TestVetTags shows that a test which compiles only under a custom tag is
// vetted under that tag, and that breaking it fails the check.
func TestVetTags(t *testing.T) {
	if testing.Short() {
		t.Skip("runs go vet")
	}
	dir := t.TempDir()
	write := func(name, body string) {
		t.Helper()
		if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	write("go.mod", "module example.com/m\n\ngo 1.21\n")
	write("p.go", "package m\n\nfunc F() int { return 1 }\n")
	write("plain_test.go", "//go:build !slow\n\npackage m\n\nimport \"testing\"\n\nfunc TestPlain(t *testing.T) {}\n")
	write("slow_test.go", "//go:build slow\n\npackage m\n\nimport \"testing\"\n\nfunc TestSlow(t *testing.T) { _ = F() }\n")
	// The slow tests do not build on darwin; the refusal says so.
	write("refuse.go", "//go:build darwin && slow\n\n//hostgate:refuse\n\npackage m\n\nvar _ = slowNeedsLinux\n")
	write("slow_linux_test.go", "//go:build linux && slow\n\npackage m\n\nfunc linuxOnly() {}\n")
	write("slow_other_test.go", "//go:build !linux && slow\n\npackage m\n\nvar _ = linuxOnly\n")
	write("plan9_test.go", "//go:build plan9 && slow\n\npackage m\n")
	targets := []target{{"linux", "amd64"}, {"darwin", "arm64"}}

	res := runVetTags(dir, targets)
	if !res.OK || res.Passed != 1 {
		t.Fatalf("clean tree: %s %s\n%s", res.Status, res.Detail, res.Output)
	}
	for _, want := range []string{"4 tagged files in 1 tag builds: 1 clean, 0 failed", "1 files no target builds (not checked): plan9_test.go", "1 refusal files not built: refuse.go", "1 tag builds refused: -tags=slow darwin/arm64"} {
		if !strings.Contains(res.Detail, want) {
			t.Errorf("detail %q lacks %q", res.Detail, want)
		}
	}

	// The mutant: the tagged test no longer compiles.
	write("slow_test.go", "//go:build slow\n\npackage m\n\nimport \"testing\"\n\nfunc TestSlow(t *testing.T) { _ = G() }\n")
	res = runVetTags(dir, targets)
	if res.OK || res.Failed != 1 || !strings.Contains(res.Detail, "-tags=slow linux/amd64") || !strings.Contains(res.Output, "undefined: G") {
		t.Fatalf("broken tagged test: %s %s\n%s", res.Status, res.Detail, res.Output)
	}

	// The second mutant: without the refusal, slow is built on darwin too,
	// where slow_other_test.go does not compile.
	write("slow_test.go", "//go:build slow\n\npackage m\n\nimport \"testing\"\n\nfunc TestSlow(t *testing.T) { _ = F() }\n")
	if err := os.Remove(filepath.Join(dir, "refuse.go")); err != nil {
		t.Fatal(err)
	}
	res = runVetTags(dir, targets)
	if res.OK || res.Failed != 1 || !strings.Contains(res.Detail, "-tags=slow darwin/arm64") || !strings.Contains(res.Output, "undefined: linuxOnly") {
		t.Fatalf("unrefused darwin build: %s %s\n%s", res.Status, res.Detail, res.Output)
	}
}

func TestBuildChecksIncludesXCmd(t *testing.T) {
	root := t.TempDir()
	for _, rel := range []string{
		"nvidia/go.mod",
		"nvidia/x/cmd/go.mod",
		"nvidia/x/cmd/cudahotswapmcp/go.mod",
		"examples/go.mod",
	} {
		p := filepath.Join(root, rel)
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte("module test\n\ngo 1.27.0\n"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	checks := buildChecks(root, "", "", false)
	seen := make(map[string]bool, len(checks))
	for _, c := range checks {
		seen[c.name] = true
	}
	for _, want := range []string{
		"nested-gomod",
		"vet/x/cmd/darwin-arm64",
		"vet/x/cmd/linux-amd64",
		"vet/x/cmd/linux-arm64",
		"build/x/cmd/linux-amd64",
		"build/x/cmd/linux-arm64",
		"vet-tags/x/cmd",
		"test/x/cmd",
		"vet/x/cmd/cudahotswapmcp/darwin-arm64",
		"vet/x/cmd/cudahotswapmcp/linux-amd64",
		"vet/x/cmd/cudahotswapmcp/linux-arm64",
		"build/x/cmd/cudahotswapmcp/linux-amd64",
		"build/x/cmd/cudahotswapmcp/linux-arm64",
		"vet-tags/x/cmd/cudahotswapmcp",
		"test/x/cmd/cudahotswapmcp",
	} {
		if !seen[want] {
			t.Errorf("missing check %q", want)
		}
	}
	for _, unwanted := range []string{
		"build/x/cmd/darwin-arm64",
		"vet/examples/darwin-arm64",
		"vet/examples/linux-amd64",
		"vet/examples/linux-arm64",
		"build/examples/linux-amd64",
		"build/examples/linux-arm64",
		"vet-tags/examples",
		"test/examples",
	} {
		if seen[unwanted] {
			t.Errorf("unexpected default check %q", unwanted)
		}
	}

	withExamples := buildChecks(root, "", "", true)
	seenExamples := make(map[string]bool, len(withExamples))
	for _, c := range withExamples {
		seenExamples[c.name] = true
	}
	for _, want := range []string{
		"vet/examples/darwin-arm64",
		"vet/examples/linux-amd64",
		"vet/examples/linux-arm64",
		"build/examples/linux-amd64",
		"build/examples/linux-arm64",
		"vet-tags/examples",
		"test/examples",
	} {
		if !seenExamples[want] {
			t.Errorf("includeExamples=true missing check %q", want)
		}
	}
}

func TestInitRepoWorkspace(t *testing.T) {
	root := t.TempDir()
	for _, rel := range []string{
		"ebpfhost/go.mod",
		"egraphcore/go.mod",
		"gguf/go.mod",
		"treesitter/go.mod",
		"nvidia/go.mod",
		"nvidia/x/cmd/go.mod",
		"nvidia/x/cmd/cudaeval/go.mod",
		"nvidia/x/cmd/cudahotswapmcp/go.mod",
		"nvidia/x/cmd/cudalspmcp/go.mod",
		"examples/go.mod",
		"openxla/go.mod",
		"tpu/go.mod",
	} {
		p := filepath.Join(root, filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte("module test\n\ngo 1.27.0\n"), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	orig := activeGoWork
	t.Cleanup(func() { activeGoWork = orig })

	cleanup, err := initRepoWorkspace(root, false)
	if err != nil {
		t.Fatalf("initRepoWorkspace(false): %v", err)
	}
	defer cleanup()

	raw, err := os.ReadFile(activeGoWork)
	if err != nil {
		t.Fatalf("read default go.work: %v", err)
	}
	work := string(raw)
	for _, want := range []string{
		"/ebpfhost\"",
		"/egraphcore\"",
		"/gguf\"",
		"/treesitter\"",
		"/nvidia\"",
		"/nvidia/x/cmd\"",
		"/nvidia/x/cmd/cudaeval\"",
		"/nvidia/x/cmd/cudahotswapmcp\"",
		"/nvidia/x/cmd/cudalspmcp\"",
	} {
		if !strings.Contains(work, want) {
			t.Errorf("default go.work missing %s:\n%s", want, work)
		}
	}
	for _, unwanted := range []string{"/examples\"", "/openxla\"", "/tpu\""} {
		if strings.Contains(work, unwanted) {
			t.Errorf("default go.work unexpectedly contains %s:\n%s", unwanted, work)
		}
	}

	cleanupWithExamples, err := initRepoWorkspace(root, true)
	if err != nil {
		t.Fatalf("initRepoWorkspace(true): %v", err)
	}
	defer cleanupWithExamples()

	rawWithExamples, err := os.ReadFile(activeGoWork)
	if err != nil {
		t.Fatalf("read include-examples go.work: %v", err)
	}
	workWithExamples := string(rawWithExamples)
	for _, want := range []string{
		"/nvidia/x/cmd/cudaeval\"",
		"/nvidia/x/cmd/cudalspmcp\"",
		"/examples\"",
		"/openxla\"",
		"/tpu\"",
	} {
		if !strings.Contains(workWithExamples, want) {
			t.Errorf("include-examples go.work missing %s:\n%s", want, workWithExamples)
		}
	}
}

// TestGoBuildWithoutCgo checks that the linux build check refuses a package
// that builds only because cgo is enabled.
func TestGoBuildWithoutCgo(t *testing.T) {
	dir := t.TempDir()
	files := map[string]string{
		"go.mod":   "module example.com/cgoonly\n\ngo 1.27.0\n",
		"main.go":  "package main\n\nfunc main() { f() }\n",
		"f_cgo.go": "//go:build cgo\n\npackage main\n\nfunc f() {}\n",
		"pure.go":  "package main\n",
	}
	for name, body := range files {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	t.Setenv("GOFLAGS", "")
	for _, arch := range []string{"amd64", "arm64"} {
		res := runGoBuild(dir, "linux", arch, "./...")
		if res.OK || !strings.Contains(res.Detail, "CGO_ENABLED=0") || !strings.Contains(res.Output, "undefined: f") {
			t.Errorf("linux/%s: cgo-only package accepted: %+v", arch, res)
		}
	}
	if err := os.WriteFile(filepath.Join(dir, "f_nocgo.go"), []byte("//go:build !cgo\n\npackage main\n\nfunc f() {}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if res := runGoBuild(dir, "linux", "arm64", "./..."); !res.OK {
		t.Errorf("pure-Go package refused: %+v", res)
	}
	if _, err := os.Stat(filepath.Join(dir, "cgoonly")); err == nil {
		t.Error("build check wrote a binary into the module")
	}
}

func TestNestedGoMod(t *testing.T) {
	nvidiaDir := t.TempDir()
	write := func(rel, body string) {
		t.Helper()
		p := filepath.Join(nvidiaDir, filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	write("x/cmd/go.mod", "module example.com/x/cmd\n\ngo 1.27.0\n// replace example.com/a => ../a\nreplace example.com/a => example.com/b v1.0.0\n")
	write("x/cmd/tool/go.mod", "module example.com/x/cmd/tool\n\ngo 1.27.0\n")
	if res := runNestedGoMod(nvidiaDir); !res.OK || res.Passed != 1 {
		t.Fatalf("clean nested go.mod files rejected: %+v", res)
	}

	write("x/cmd/tool/go.mod", "module example.com/x/cmd/tool\n\ngo 1.27.0\n\nreplace github.com/tmc/lib/nvidia => ../../..\n")
	res := runNestedGoMod(nvidiaDir)
	if res.OK || res.Failed != 1 || !strings.Contains(res.Output, "x/cmd/tool/go.mod: line 5:") {
		t.Fatalf("single-line relative replace accepted: %+v", res)
	}

	write("x/cmd/tool/go.mod", "module example.com/x/cmd/tool\n\ngo 1.27.0\n\nreplace (\n\tgithub.com/tmc/lib/nvidia => ../../..\n\tgithub.com/tmc/lib/gguf => ../../../../gguf\n)\n")
	res = runNestedGoMod(nvidiaDir)
	if res.OK || res.Failed != 2 || !strings.Contains(res.Output, "line 6:") || !strings.Contains(res.Output, "line 7:") {
		t.Fatalf("block relative replace accepted: %+v", res)
	}
}
