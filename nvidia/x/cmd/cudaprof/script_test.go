//go:build (linux || darwin) && (amd64 || arm64)

package main

import (
	"context"
	"crypto/sha256"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"rsc.io/script"
	"rsc.io/script/scripttest"
)

// TestLanguageStackScript exercises only the reviewed offline fixture. Its
// commands delegate nested capture groups to the test's waitable group owner.
func TestLanguageStackScript(t *testing.T) {
	if testing.Short() {
		t.Skip("builds the CLI")
	}
	if runtime.GOOS != "linux" && runtime.GOOS != "darwin" || runtime.GOARCH != "amd64" && runtime.GOARCH != "arm64" {
		t.Skip("requires waitable process ownership")
	}
	if !strings.HasPrefix(runtime.Version(), "go1.27") {
		t.Skipf("requires local go1.27, got %s", runtime.Version())
	}
	python, err := exec.LookPath("python3")
	if err != nil {
		t.Skip("python3 is unavailable")
	}
	goTool := filepath.Join(runtime.GOROOT(), "bin", "go")
	home, err := os.UserHomeDir()
	if err != nil {
		t.Fatal(err)
	}
	cache, err := os.UserCacheDir()
	if err != nil {
		t.Fatal(err)
	}
	root := t.TempDir()
	for _, name := range []string{"home", "tmp", "bin"} {
		if err := os.Mkdir(filepath.Join(root, name), 0700); err != nil {
			t.Fatal(err)
		}
	}
	env := []string{
		"PATH=" + filepath.Dir(goTool) + string(os.PathListSeparator) + filepath.Dir(python) + string(os.PathListSeparator) + "/usr/bin:/bin",
		"HOME=" + filepath.Join(root, "home"), "TMPDIR=" + filepath.Join(root, "tmp"),
		"GOCACHE=" + filepath.Join(cache, "go-build"), "GOMODCACHE=" + filepath.Join(home, "go", "pkg", "mod"),
		"GOWORK=off", "GOTOOLCHAIN=local", "GOENV=off", "GOFLAGS=-mod=readonly", "GOPROXY=off", "GOSUMDB=off", "CGO_ENABLED=0", "PYTHONDONTWRITEBYTECODE=1",
	}
	// Leave a cleanup reserve before an enclosing testing deadline. Contexts
	// stay live through scripttest's parallel children via Cleanup, not defer.
	limit := time.Now().Add(170 * time.Second)
	if d, ok := t.Deadline(); ok && d.Add(-10*time.Second).Before(limit) {
		limit = d.Add(-10 * time.Second)
	}
	if time.Until(limit) < 5*time.Second {
		t.Fatal("insufficient cleanup reserve")
	}
	ctx, cancel := context.WithDeadline(context.Background(), limit)
	t.Cleanup(cancel)
	buildCtx, stop := context.WithTimeout(ctx, 120*time.Second)
	bin := filepath.Join(root, "bin", "cudaprof")
	out, stderr, err := languageRun(buildCtx, goTool, []string{"build", "-mod=readonly", "-o", bin, "."}, "", env)
	stop()
	if err != nil {
		t.Fatalf("build cudaprof: %v\n%s%s", err, out, stderr)
	}
	for _, path := range []string{goTool, python, bin, "testdata/script/language_stacks.txt"} {
		b, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("sha256 %x %s", sha256.Sum256(b), path)
	}
	scriptCtx, stopScript := context.WithTimeout(ctx, 40*time.Second)
	t.Cleanup(stopScript)
	env[0] = "PATH=" + filepath.Join(root, "bin") + string(os.PathListSeparator) + filepath.Dir(python) + ":/usr/bin:/bin"
	cmds := scripttest.DefaultCmds()
	cmds["exec"] = languageExec(bin, python)
	engine := &script.Engine{Cmds: cmds, Conds: scripttest.DefaultConds()}
	t.Log("offline source gate: build120s script40s total170s cleanup reserve10s; target groups inherited")
	scripttest.Test(t, scriptCtx, engine, env, "testdata/script/language_stacks.txt")
}

// TestIKETAndGINScript runs txtar CLI integration scripts for "cudaprof iket" and "cudaprof gin".
func TestIKETAndGINScript(t *testing.T) {
	if testing.Short() {
		t.Skip("builds the CLI")
	}
	bin := t.TempDir()
	build := exec.Command("go", "build", "-o", filepath.Join(bin, "cudaprof"), ".")
	build.Env = append(os.Environ(), "GOWORK=off")
	if out, err := build.CombinedOutput(); err != nil {
		t.Fatalf("build cudaprof: %v\n%s", err, out)
	}
	engine := &script.Engine{
		Cmds:  scripttest.DefaultCmds(),
		Conds: scripttest.DefaultConds(),
	}
	env := []string{
		"PATH=" + bin + string(os.PathListSeparator) + os.Getenv("PATH"),
		"HOME=" + os.Getenv("HOME"),
		"GOWORK=off",
	}
	scripttest.Test(t, context.Background(), engine, env, "testdata/script/*.txtar")
}
