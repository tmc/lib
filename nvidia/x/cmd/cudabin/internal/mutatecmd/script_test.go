package mutatecmd

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"testing"

	"github.com/tmc/lib/nvidia/x/cmd/internal/cmdwork"

	"rsc.io/script"
	"rsc.io/script/scripttest"
)

func TestScript(t *testing.T) {
	bin := t.TempDir()
	parentBin := filepath.Join(bin, "cudabin-parent")
	build := exec.Command("go", "build", "-o", parentBin, "../..")
	build.Env = cmdwork.Env(t, os.Environ())
	if out, err := build.CombinedOutput(); err != nil {
		t.Fatalf("build cudabin: %v\n%s", err, out)
	}
	wrapper := "#!/bin/sh\nexec \"" + parentBin + "\" mutate \"$@\"\n"
	if err := os.WriteFile(filepath.Join(bin, "mutate"), []byte(wrapper), 0o755); err != nil {
		t.Fatal(err)
	}
	engine := &script.Engine{
		Cmds:  scripttest.DefaultCmds(),
		Conds: scripttest.DefaultConds(),
	}
	env := []string{
		"PATH=" + bin + string(os.PathListSeparator) + os.Getenv("PATH"),
		"HOME=" + os.Getenv("HOME"),
		"GOCACHE=" + os.Getenv("GOCACHE"),
		"GOMODCACHE=" + os.Getenv("GOMODCACHE"),
		"GOPATH=" + os.Getenv("GOPATH"),
		"GOTOOLCHAIN=local",
		"GOWORK=off",
		"GOFLAGS=-mod=mod",
	}
	scripttest.Test(t, context.Background(), engine, env, "testdata/script/*.txt")
}
