package main

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"rsc.io/script"
	"rsc.io/script/scripttest"
)

func TestScript(t *testing.T) {
	if testing.Short() {
		t.Skip("builds the bundle binaries")
	}
	bin := t.TempDir()
	build := exec.Command("go", "build", "-o", filepath.Join(bin, "runbook"), ".")
	build.Env = append(os.Environ(), "GOWORK=off")
	if out, err := build.CombinedOutput(); err != nil {
		t.Fatalf("build runbook: %v\n%s", err, out)
	}
	src, err := fixtureModule(t)
	if err != nil {
		t.Fatal(err)
	}
	engine := &script.Engine{
		Cmds:  scripttest.DefaultCmds(),
		Conds: scripttest.DefaultConds(),
	}
	env := []string{
		"PATH=" + bin + string(os.PathListSeparator) + os.Getenv("PATH"),
		"HOME=" + os.Getenv("HOME"),
		"GOWORK=off",
		"SRC=" + src,
		"GIT_CONFIG_GLOBAL=" + os.DevNull,
		"GIT_CONFIG_NOSYSTEM=1",
		"PLATFORM=" + runtime.GOOS + "/" + runtime.GOARCH,
		"HOSTPLAT=" + runtime.GOOS + "-" + runtime.GOARCH,
	}
	for _, k := range []string{"GOCACHE", "GOMODCACHE", "GOPATH", "GOFLAGS", "GOPROXY"} {
		if v, ok := os.LookupEnv(k); ok {
			env = append(env, k+"="+v)
		}
	}
	scripttest.Test(t, context.Background(), engine, env, "testdata/script/*.txt")
}

// fixtureModule copies this command's non-test sources into a module of
// its own, so the script can pack it from a git repository it controls
// rather than from whatever state the enclosing checkout is in. The
// command imports only the standard library.
func fixtureModule(t *testing.T) (string, error) {
	dir := filepath.Join(t.TempDir(), "src")
	pkg := filepath.Join(dir, "x", "cmd", "runbook")
	if err := os.MkdirAll(pkg, 0o755); err != nil {
		return "", err
	}
	if err := os.WriteFile(filepath.Join(dir, "go.mod"), []byte("module example.com/fixture\n\ngo 1.27.0\n"), 0o644); err != nil {
		return "", err
	}
	files, err := filepath.Glob("*.go")
	if err != nil {
		return "", err
	}
	for _, f := range files {
		if strings.HasSuffix(f, "_test.go") {
			continue
		}
		data, err := os.ReadFile(f)
		if err != nil {
			return "", err
		}
		if err := os.WriteFile(filepath.Join(pkg, f), data, 0o644); err != nil {
			return "", err
		}
	}
	return dir, nil
}
