package runbookcmd

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cmd/internal/cmdwork"

	"rsc.io/script"
	"rsc.io/script/scripttest"
)

func TestScript(t *testing.T) {
	if testing.Short() {
		t.Skip("builds the bundle binaries")
	}
	bin := t.TempDir()
	build := exec.Command("go", "build", "-o", filepath.Join(bin, "runbook"), "./runbook")
	build.Env = cmdwork.Env(t, os.Environ())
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

// fixtureModule copies this command's non-test sources, and those of the
// one package of this module it imports, x/host/sys, into a module of its
// own, so the script can pack it from a git repository it controls rather
// than from whatever state the enclosing checkout is in. The fixture keeps
// the module path so the import resolves inside it.
func fixtureModule(t *testing.T) (string, error) {
	dir := filepath.Join(t.TempDir(), "src")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", err
	}
	goMod := "module github.com/tmc/lib/nvidia/x/cmd\n\ngo 1.27.0\n\nrequire github.com/tmc/lib/nvidia v0.0.0\n\nreplace github.com/tmc/lib/nvidia => ./nvidia\n"
	if err := os.WriteFile(filepath.Join(dir, "go.mod"), []byte(goMod), 0o644); err != nil {
		return "", err
	}
	if err := os.MkdirAll(filepath.Join(dir, "nvidia"), 0o755); err != nil {
		return "", err
	}
	if err := os.WriteFile(filepath.Join(dir, "nvidia", "go.mod"), []byte("module github.com/tmc/lib/nvidia\n\ngo 1.27.0\n"), 0o644); err != nil {
		return "", err
	}
	for from, to := range map[string]string{
		".":                                "cudaprof/internal/runbookcmd",
		"./runbook":                        "cudaprof/internal/runbookcmd/runbook",
		"../../../../host/sys":             "nvidia/x/host/sys",
		"../../../../../internal/cudatool": "nvidia/internal/cudatool",
	} {
		pkg := filepath.Join(dir, filepath.FromSlash(to))
		if err := os.MkdirAll(pkg, 0o755); err != nil {
			return "", err
		}
		files, err := filepath.Glob(filepath.Join(from, "*.go"))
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
			if err := os.WriteFile(filepath.Join(pkg, filepath.Base(f)), data, 0o644); err != nil {
				return "", err
			}
		}
	}
	if err := os.CopyFS(filepath.Join(dir, "nvidia", "internal", "cudatool", "optiondata"), os.DirFS("../../../../../internal/cudatool/optiondata")); err != nil {
		return "", err
	}
	return dir, nil
}
