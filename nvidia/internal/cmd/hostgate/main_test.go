package main

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/gotest"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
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

func TestBuildChecksIncludesCompanions(t *testing.T) {
	root := t.TempDir()
	for _, rel := range []string{
		"nvidia/go.mod",
		"nvidia/x/cuda/doc.go",
		"nvidia/x/cmd/cudaprof/main.go",
		"nvidia/x/cmd/cudaeval/go.mod",
		"nvidia/x/cmd/cudahotswapmcp/go.mod",
		"nvidia/x/cmd/cudalspmcp/go.mod",
		"examples/go.mod",
	} {
		p := filepath.Join(root, rel)
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		body := "module test\n\ngo 1.27.0\n"
		switch filepath.Base(rel) {
		case "doc.go":
			body = "package cuda\n"
		case "main.go":
			body = "package main\n\nfunc main() {}\n"
		}
		if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	checks := buildChecks(root, "", "", false, false)
	seen := make(map[string]bool, len(checks))
	for _, c := range checks {
		seen[c.name] = true
	}
	for _, want := range []string{
		"nested-gomod",
		"portability",
		"race/nvidia",
		"vet/nvidia/darwin-arm64",
		"vet/nvidia/linux-amd64",
		"vet/nvidia/linux-arm64",
		"build/nvidia/linux-amd64",
		"build/nvidia/linux-arm64",
		"vet-tags/nvidia",
		"test/nvidia",
		"vet/x/cmd/cudaeval/linux-amd64",
		"test/x/cmd/cudaeval",
		"vet/x/cmd/cudahotswapmcp/darwin-arm64",
		"vet/x/cmd/cudahotswapmcp/linux-amd64",
		"vet/x/cmd/cudahotswapmcp/linux-arm64",
		"build/x/cmd/cudahotswapmcp/linux-amd64",
		"build/x/cmd/cudahotswapmcp/linux-arm64",
		"vet-tags/x/cmd/cudahotswapmcp",
		"test/x/cmd/cudahotswapmcp",
		"vet/x/cmd/cudalspmcp/linux-amd64",
		"test/x/cmd/cudalspmcp",
	} {
		if !seen[want] {
			t.Errorf("missing check %q", want)
		}
	}
	for _, unwanted := range []string{
		"build/nvidia/darwin-arm64",
		"vet/x/cmd/linux-amd64",
		"build/x/cmd/linux-amd64",
		"vet-tags/x/cmd",
		"test/x/cmd",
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

	withExamples := buildChecks(root, "", "", true, false)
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
	files := map[string]string{
		"ebpfhost/go.mod":   "module github.com/tmc/lib/ebpfhost\n\ngo 1.27.0\n",
		"egraphcore/go.mod": "module github.com/tmc/lib/egraphcore\n\ngo 1.27.0\n",
		"gguf/go.mod":       "module github.com/tmc/lib/gguf\n\ngo 1.27.0\n",
		"treesitter/go.mod": "module github.com/tmc/lib/treesitter\n\ngo 1.27.0\n",
		"nvidia/go.mod": "module github.com/tmc/lib/nvidia\n\ngo 1.27.0\n\nrequire (\n" +
			"\tgithub.com/tmc/lib/ebpfhost v0.1.0\n" +
			"\tgithub.com/tmc/lib/egraphcore v0.1.0\n" +
			"\tgithub.com/tmc/lib/gguf v0.1.0\n" +
			")\n",
		"nvidia/x/cmd/cudalspmcp/go.mod": "module github.com/tmc/lib/nvidia/x/cmd/cudalspmcp\n\ngo 1.27.0\n\nrequire (\n" +
			"\tgithub.com/tmc/lib/nvidia v0.1.2\n" +
			"\tgithub.com/tmc/lib/treesitter v0.1.0\n" +
			")\n",
		"examples/go.mod": "module github.com/tmc/lib/examples\n\ngo 1.27.0\n\nrequire github.com/tmc/lib/nvidia v0.1.2\n",
		"openxla/go.mod":  "module github.com/tmc/lib/openxla\n\ngo 1.27.0\n",
		"tpu/go.mod":      "module github.com/tmc/lib/tpu\n\ngo 1.27.0\n",
	}
	for rel, body := range files {
		p := filepath.Join(root, filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	origWork := activeGoWork
	origMap := moduleGoWorks
	t.Cleanup(func() {
		activeGoWork = origWork
		moduleGoWorks = origMap
	})

	cleanup, err := initRepoWorkspace(root, false)
	if err != nil {
		t.Fatalf("initRepoWorkspace(false): %v", err)
	}
	defer cleanup()

	// Per-module workspace for nvidia contains only nvidia + its transitive repo deps.
	nvWork := goWorkForModule(filepath.Join(root, "nvidia"))
	raw, err := os.ReadFile(nvWork)
	if err != nil {
		t.Fatalf("read nvidia go.work: %v", err)
	}
	work := string(raw)
	for _, want := range []string{"/ebpfhost\"", "/egraphcore\"", "/gguf\"", "/nvidia\""} {
		if !strings.Contains(work, want) {
			t.Errorf("nvidia go.work missing %s:\n%s", want, work)
		}
	}
	for _, unwanted := range []string{"/examples\"", "/openxla\"", "/tpu\"", "/treesitter\"", "replace ("} {
		if strings.Contains(work, unwanted) {
			t.Errorf("nvidia go.work unexpectedly contains %s:\n%s", unwanted, work)
		}
	}

	// Per-module workspace for cudalspmcp includes treesitter + nvidia + nvidia's transitive deps.
	lspWork := goWorkForModule(filepath.Join(root, "nvidia", "x", "cmd", "cudalspmcp"))
	rawLSP, err := os.ReadFile(lspWork)
	if err != nil {
		t.Fatalf("read cudalspmcp go.work: %v", err)
	}
	workLSP := string(rawLSP)
	for _, want := range []string{"/cudalspmcp\"", "/treesitter\"", "/nvidia\"", "/ebpfhost\""} {
		if !strings.Contains(workLSP, want) {
			t.Errorf("cudalspmcp go.work missing %s:\n%s", want, workLSP)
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

func TestVetTagsZeroBuildsFails(t *testing.T) {
	dir := t.TempDir()
	write := func(name, body string) {
		t.Helper()
		if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	write("go.mod", "module example.com/m\n\ngo 1.27.0\n")
	write("p.go", "package m\n")
	// Tagged file that no hostgate target can build -> 0 builds run.
	write("plan9_only_test.go", "//go:build plan9 && customtag\n\npackage m\n")
	targets := []target{{"linux", "amd64"}, {"darwin", "arm64"}}

	res := runVetTags(dir, targets)
	if res.OK {
		t.Fatalf("expected 0-build vet-tags with tagged files to fail, got PASS: %+v", res)
	}
}

func TestExamplesMissingReplaceFailsClosed(t *testing.T) {
	root := t.TempDir()
	for rel, body := range map[string]string{
		"nvidia/go.mod":   "module github.com/tmc/lib/nvidia\n\ngo 1.27.0\n",
		"examples/go.mod": "module github.com/tmc/lib/examples\n\ngo 1.27.0\n\nreplace example.com/missing => ../does-not-exist\n",
	} {
		p := filepath.Join(root, filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	checks := buildChecks(root, "", "", true, false)
	var found bool
	for _, c := range checks {
		if c.name == "examples/replaces" {
			found = true
			res := c.fn()
			if res.OK {
				t.Fatalf("examples/replaces unexpectedly passed: %+v", res)
			}
			if !strings.Contains(res.Detail, "does-not-exist") {
				t.Errorf("examples/replaces detail %q missing target path", res.Detail)
			}
		}
	}
	if !found {
		t.Fatal("missing examples/replaces fail-closed check when examples/go.mod has missing local replace")
	}
}

func TestPortabilityCheck(t *testing.T) {
	root := t.TempDir()
	write := func(rel, body string) {
		t.Helper()
		p := filepath.Join(root, filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	t.Setenv("HOSTGATE_BANNED_FILE", "")

	// Clean tree with exempt reference script and multi-arch sbsa+x86_64 file.
	write("nvidia/clean.go", "package nvidia\nconst dirs = \"sbsa-linux x86_64-linux\"\n")
	write("nvidia/x/cuda/lock/reference/gpu-lock.sh", "#!/bin/sh\n# TEST_GB10_NATIVE\n")
	write("nvidia/testdata/fixture.go", "package td\nconst s = \"TEST_GB10_NATIVE -arch=sm_121a\"\n")

	res := runPortability(root)
	if !res.OK {
		t.Fatalf("clean tree failed portability: %+v", res)
	}

	// Inject violations (hard-banned + ratchet) and verify each is caught.
	cases := []struct {
		name string
		rel  string
		body string
		rule string
	}{
		{"hard-banned TEST_GB10_NATIVE", "nvidia/bad4_test.go", "package nvidia\nvar _ = \"TEST_GB10_NATIVE\"\n", "test-gb10-native"},
		{"ratchet arch-sm121a", "nvidia/bad5.go", "package nvidia\nconst f = \"-arch=sm_121a\"\n", "arch-sm121a"},
		{"ratchet WithArch(12, 1)", "nvidia/bad6.go", "package nvidia\nvar _ = WithArch(12, 1)\n", "with-arch-12-1"},
		{"ratchet WithPhysicalArchTarget", "nvidia/bad7.go", "package nvidia\nvar _ = WithPhysicalArchTarget(\"sm_121a\")\n", "with-physical-sm121a"},
		{"ratchet default GB10", "nvidia/bad8.go", "package nvidia\nconst g = \"NVIDIA GB10\"\n", "default-gb10"},
		{"ratchet != sm_121", "nvidia/bad9.go", "package nvidia\nvar _ = arch != \"sm_121a\"\n", "not-eq-sm121"},
		{"ratchet versioned cuda", "nvidia/bad10.go", "package nvidia\nconst c = \"/usr/local/cuda-12.8/bin\"\n", "cuda-versioned-path"},
		{"ratchet bare sbsa-linux", "nvidia/bad11.go", "package nvidia\nconst p = \"/usr/local/cuda/targets/sbsa-linux/include\"\n", "bare-sbsa-linux"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			sub := t.TempDir()
			p := filepath.Join(sub, filepath.FromSlash(tc.rel))
			if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(p, []byte(tc.body), 0o644); err != nil {
				t.Fatal(err)
			}
			got := runPortability(sub)
			if got.OK {
				t.Fatalf("injected %s was not caught", tc.rule)
			}
			if !strings.Contains(got.Output, "["+tc.rule+"]") {
				t.Errorf("output %q does not name rule %q", got.Output, tc.rule)
			}
		})
	}
}

func TestPortabilityLocalBannedFile(t *testing.T) {
	banFile := filepath.Join(t.TempDir(), "banned.txt")
	const banSpec = "# site-local private patterns\nprivate-host \\bprivate-host-[0-9]{4}\\b\nprivate-lab private-lab/bin/lock\n"
	if err := os.WriteFile(banFile, []byte(banSpec), 0o600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("HOSTGATE_BANNED_FILE", banFile)

	root := t.TempDir()
	p := filepath.Join(root, "nvidia", "bad.go")
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p, []byte("package nvidia\nconst h = \"private-host-0001\"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	allowPath := filepath.Join(root, "nvidia", "internal", "cmd", "hostgate", "portability_allowlist.txt")
	if err := os.MkdirAll(filepath.Dir(allowPath), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(allowPath, []byte("nvidia/bad.go private-host\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	res := runPortability(root)
	if res.OK {
		t.Fatalf("expected failure for local banned rule, got PASS: %+v", res)
	}
	if !strings.Contains(res.Output, "[private-host]") || !strings.Contains(res.Output, "[hard-banned-allowlist]") {
		t.Errorf("output %q missing [private-host] or [hard-banned-allowlist]", res.Output)
	}
}

func TestPortabilityLocalBannedWorktreeCommonDir(t *testing.T) {
	// Unset HOSTGATE_BANNED_FILE so loadLocalBannedRules resolves .git/info.
	t.Setenv("HOSTGATE_BANNED_FILE", "")
	// Re-unset via os.Unsetenv after t.Setenv registers restoration.
	if err := os.Unsetenv("HOSTGATE_BANNED_FILE"); err != nil {
		t.Fatal(err)
	}
	t.Setenv("HOME", t.TempDir())

	base := t.TempDir()
	commonGit := filepath.Join(base, "repo.git")
	wtGit := filepath.Join(commonGit, "worktrees", "wt1")
	wtRoot := filepath.Join(base, "wt1")
	for _, d := range []string{
		filepath.Join(commonGit, "info"),
		wtGit,
		filepath.Join(wtRoot, "nvidia"),
	} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(wtRoot, ".git"), []byte("gitdir: "+wtGit+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(wtGit, "commondir"), []byte("../..\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(commonGit, "info", "portability-banned.txt"), []byte("wt-ban \\bwt-secret-[0-9]{4}\\b\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(wtRoot, "nvidia", "bad.go"), []byte("package nvidia\nconst h = \"wt-secret-1234\"\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	res := runPortability(wtRoot)
	if res.OK {
		t.Fatalf("expected worktree common-dir banlist to catch violation, got PASS: %+v", res)
	}
	if !strings.Contains(res.Output, "[wt-ban]") {
		t.Errorf("output %q missing [wt-ban]", res.Output)
	}
}

func TestPortabilityAllowlistHardBannedRejected(t *testing.T) {
	t.Setenv("HOSTGATE_BANNED_FILE", "")
	writeTree := func(t *testing.T, files map[string]string) string {
		t.Helper()
		root := t.TempDir()
		for rel, body := range files {
			p := filepath.Join(root, filepath.FromSlash(rel))
			if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
				t.Fatal(err)
			}
		}
		return root
	}

	t.Run("cannot suppress hard-banned hit", func(t *testing.T) {
		root := writeTree(t, map[string]string{
			"nvidia/bad.go": "package nvidia\nconst env = \"TEST_GB10_NATIVE\"\n",
			"nvidia/internal/cmd/hostgate/portability_allowlist.txt": "nvidia/bad.go test-gb10-native\n",
		})
		res := runPortability(root)
		if res.OK {
			t.Fatalf("expected failure when allowlisting hard-banned hit, got PASS: %+v", res)
		}
		if !strings.Contains(res.Output, "[test-gb10-native]") {
			t.Errorf("output %q should report unsuppressed [test-gb10-native] hit", res.Output)
		}
		if !strings.Contains(res.Output, "[hard-banned-allowlist]") {
			t.Errorf("output %q should report [hard-banned-allowlist]", res.Output)
		}
	})

	t.Run("hard-banned entry in allowlist fails even without source hit", func(t *testing.T) {
		root := writeTree(t, map[string]string{
			"nvidia/clean.go": "package nvidia\n",
			"nvidia/internal/cmd/hostgate/portability_allowlist.txt": "examples/missing.md test-gb10-native\n",
		})
		res := runPortability(root)
		if res.OK {
			t.Fatalf("expected failure for hard-banned allowlist entry, got PASS: %+v", res)
		}
		if !strings.Contains(res.Output, "[hard-banned-allowlist]") || !strings.Contains(res.Output, "test-gb10-native") {
			t.Errorf("output %q missing hard-banned allowlist diagnostic", res.Output)
		}
	})
}

func TestPortabilityAllowlistStaleEntries(t *testing.T) {
	t.Setenv("HOSTGATE_BANNED_FILE", "")
	writeTree := func(t *testing.T, files map[string]string) string {
		t.Helper()
		root := t.TempDir()
		for rel, body := range files {
			p := filepath.Join(root, filepath.FromSlash(rel))
			if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
				t.Fatal(err)
			}
		}
		return root
	}

	t.Run("rejects stale entry when top-level root is scanned", func(t *testing.T) {
		root := writeTree(t, map[string]string{
			"nvidia/clean.go": "package nvidia\n",
			"nvidia/internal/cmd/hostgate/portability_allowlist.txt": "nvidia/clean.go arch-sm121a\n",
		})
		res := runPortability(root)
		if res.OK {
			t.Fatalf("expected stale allowlist entry to fail, got PASS: %+v", res)
		}
		if !strings.Contains(res.Output, "[stale-allowlist]") || !strings.Contains(res.Output, "nvidia/clean.go") {
			t.Errorf("output %q missing stale-allowlist diagnostic", res.Output)
		}
	})

	t.Run("ignores examples entries when examples dir is absent", func(t *testing.T) {
		root := writeTree(t, map[string]string{
			"nvidia/ratchet.go": "package nvidia\nconst f = \"-arch=sm_121a\"\n",
			"nvidia/internal/cmd/hostgate/portability_allowlist.txt": "examples/only_in_repo.go arch-sm121a\nnvidia/ratchet.go arch-sm121a\n",
		})
		res := runPortability(root)
		if !res.OK {
			t.Fatalf("expected PASS when examples/ is absent, got %+v\n%s", res, res.Output)
		}

		// Once examples/ exists and is walked, the stale examples/ entry must fail.
		exPath := filepath.Join(root, "examples", "clean.go")
		if err := os.MkdirAll(filepath.Dir(exPath), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(exPath, []byte("package examples\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		res = runPortability(root)
		if res.OK {
			t.Fatalf("expected stale examples/ allowlist entry to fail once examples/ exists, got PASS: %+v", res)
		}
		if !strings.Contains(res.Output, "[stale-allowlist]") || !strings.Contains(res.Output, "examples/only_in_repo.go") {
			t.Errorf("output %q missing stale-allowlist diagnostic for examples/", res.Output)
		}
	})
}

func TestPortabilityRepoAllowlistHygiene(t *testing.T) {
	t.Setenv("HOSTGATE_BANNED_FILE", "")
	root, err := findRepoRoot("", false)
	if err != nil {
		t.Skipf("repo root not found: %v", err)
	}
	if info, err := os.Stat(filepath.Join(root, "examples")); err != nil || !info.IsDir() {
		t.Skip("examples/ is absent from test root")
	}

	allowPath := filepath.Join(root, "nvidia", "internal", "cmd", "hostgate", "portability_allowlist.txt")
	raw, err := os.ReadFile(allowPath)
	if err != nil {
		t.Fatalf("read %s: %v", allowPath, err)
	}
	hardBanned := hardBannedRuleSet(portabilityRules)
	var prev string
	for lineNo, line := range strings.Split(string(raw), "\n") {
		trimmed, _, _ := strings.Cut(line, "#")
		fields := strings.Fields(trimmed)
		if len(fields) == 0 {
			continue
		}
		if len(fields) != 2 {
			t.Fatalf("line %d: malformed allowlist entry %q", lineNo+1, line)
		}
		rel, ruleID := fields[0], fields[1]
		if !strings.HasPrefix(rel, "nvidia/") && !strings.HasPrefix(rel, "examples/") {
			t.Errorf("line %d: unexpected root in %q", lineNo+1, rel)
		}
		if hardBanned[ruleID] {
			t.Errorf("line %d: hard-banned rule %q must not appear in allowlist (%s)", lineNo+1, ruleID, rel)
		}
		entry := rel + " " + ruleID
		if prev != "" && entry <= prev {
			t.Errorf("line %d: allowlist not strictly sorted/unique: %q <= %q", lineNo+1, entry, prev)
		}
		prev = entry
	}

	res := runPortability(root)
	if !res.OK {
		t.Fatalf("repo portability check failed: %s\n%s", res.Detail, res.Output)
	}
}

func TestLockPortability(t *testing.T) {
	t.Setenv("XDG_RUNTIME_DIR", t.TempDir())
	t.Setenv("GPU_LOCKDIR", "")
	t.Setenv("GPU_LOCK_HELD", "")
	t.Setenv("CUDA_VISIBLE_DEVICES", "")
	dir := lock.DefaultDir()
	if strings.Contains(dir, "ml-explore") {
		t.Fatalf("lock.DefaultDir() = %q, must not contain ml-explore", dir)
	}
	ctx := context.Background()
	t.Setenv("CUDA_VISIBLE_DEVICES", "0")
	h0, err := lock.Acquire(ctx)
	if err != nil {
		t.Fatalf("Acquire(device 0): %v", err)
	}
	defer h0.Close()
	t.Setenv("CUDA_VISIBLE_DEVICES", "1")
	h1, err := lock.Acquire(ctx)
	if err != nil {
		t.Fatalf("Acquire(device 1): %v", err)
	}
	defer h1.Close()
	if strings.Contains(h0.Dir(), "ml-explore") || strings.Contains(h1.Dir(), "ml-explore") {
		t.Fatalf("device lock dirs must not contain ml-explore: %q, %q", h0.Dir(), h1.Dir())
	}
	if h0.Dir() == h1.Dir() {
		t.Fatalf("distinct CUDA_VISIBLE_DEVICES produced identical lock dir: %q", h0.Dir())
	}
}
