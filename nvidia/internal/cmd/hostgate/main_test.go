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
