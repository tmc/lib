package lineinfocmd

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

// TestScript runs the command the way a reader does: as a program, on files,
// with its output compared as text. The fixtures are the ones the package's
// own tests use, so a script and a Go test disagreeing about the same
// artifacts is a real disagreement.
//
// Every script runs offline. Compiling needs NVRTC and a GPU, which the
// scripts that ask for it guard with a condition.
func TestScript(t *testing.T) {
	bin := t.TempDir()
	parentBin := filepath.Join(bin, "cudabin-parent")
	build := exec.Command("go", "build", "-o", parentBin, "../..")
	build.Env = cmdwork.Env(t, os.Environ())
	if out, err := build.CombinedOutput(); err != nil {
		t.Fatalf("build cudabin: %v\n%s", err, out)
	}
	wrapper := "#!/bin/sh\nexec \"" + parentBin + "\" lineinfo \"$@\"\n"
	if err := os.WriteFile(filepath.Join(bin, "cudalineinfo"), []byte(wrapper), 0o755); err != nil {
		t.Fatal(err)
	}
	fixtures, err := filepath.Abs(testdata)
	if err != nil {
		t.Fatal(err)
	}
	engine := &script.Engine{
		Cmds:  scripttest.DefaultCmds(),
		Conds: scripttest.DefaultConds(),
	}
	// HOME is the real one: a script that runs a Go tool needs the module
	// and build caches under it, and no script writes there.
	env := []string{
		"PATH=" + bin + string(os.PathListSeparator) + os.Getenv("PATH"),
		"HOME=" + os.Getenv("HOME"),
		"GOWORK=off",
		"TESTDATA=" + fixtures,
	}
	scripttest.Test(t, context.Background(), engine, env, "testdata/script/*.txt")
}
