//go:build (linux || darwin) && (amd64 || arm64)

package main

import (
	"context"
	"crypto/sha256"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cmd/internal/cmdwork"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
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
	// The build and the script run until the test deadline less its cleanup
	// reserve. Fixed budgets for them were guesses at how long a loaded host
	// takes to build the CLI and start its targets. The context stays live
	// through scripttest's parallel children: Cleanup cancels it, not defer.
	ctx := testdeadline.Context(t)
	bin := filepath.Join(root, "bin", "cudaprof")
	out, stderr, err := languageRun(ctx, goTool, []string{"build", "-mod=readonly", "-o", bin, "."}, "", cmdwork.Env(t, env))
	if err != nil {
		t.Fatalf("build cudaprof: %v\n%s%s", testdeadline.Err(ctx, err), out, stderr)
	}
	for _, path := range []string{goTool, python, bin, "testdata/script/language_stacks.txt"} {
		b, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("sha256 %x %s", sha256.Sum256(b), path)
	}
	env[0] = "PATH=" + filepath.Join(root, "bin") + string(os.PathListSeparator) + filepath.Dir(python) + ":/usr/bin:/bin"
	cmds := scripttest.DefaultCmds()
	cmds["exec"] = languageExec(bin, python)
	engine := &script.Engine{Cmds: cmds, Conds: scripttest.DefaultConds()}
	t.Log("offline source gate: build and script bounded by the test deadline; target groups inherited")
	scripttest.Test(t, ctx, engine, env, "testdata/script/language_stacks.txt")
}

// TestIKETAndGINScript runs txtar CLI integration scripts for cudaprof subcommands.
func TestIKETAndGINScript(t *testing.T) {
	if testing.Short() {
		t.Skip("builds the CLI")
	}
	bin := t.TempDir()
	build := exec.Command("go", "build", "-o", filepath.Join(bin, "cudaprof"), ".")
	build.Env = cmdwork.Env(t, os.Environ())
	if out, err := build.CombinedOutput(); err != nil {
		t.Fatalf("build cudaprof: %v\n%s", err, out)
	}
	cmds := scripttest.DefaultCmds()
	cmds["mkcubin"] = script.Command(
		script.CmdUsage{Summary: "create synthetic cubin", Args: "path"},
		func(s *script.State, args ...string) (script.WaitFunc, error) {
			if len(args) != 1 {
				return nil, errors.New("usage: mkcubin <path>")
			}
			p := s.Path(args[0])
			data := syntheticCubinBytes("rmsnorm", []int{8, 8, 4}, 4096, 72)
			if err := os.WriteFile(p, data, 0o600); err != nil {
				return nil, err
			}
			return nil, nil
		},
	)
	engine := &script.Engine{
		Cmds:  cmds,
		Conds: scripttest.DefaultConds(),
	}
	env := []string{
		"PATH=" + bin + string(os.PathListSeparator) + os.Getenv("PATH"),
		"HOME=" + os.Getenv("HOME"),
		"GOWORK=off",
	}
	scripttest.Test(t, context.Background(), engine, env, "testdata/script/*.txtar")
}
