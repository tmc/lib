package nvl72doctorcmd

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
	build := exec.Command("go", "build", "-o", filepath.Join(bin, "nvl72doctor"), "./nvl72doctor")
	build.Env = cmdwork.Env(t, os.Environ())
	if out, err := build.CombinedOutput(); err != nil {
		t.Fatalf("build nvl72doctor: %v\n%s", err, out)
	}
	engine := &script.Engine{
		Cmds:  scripttest.DefaultCmds(),
		Conds: scripttest.DefaultConds(),
	}
	env := []string{"PATH=" + bin + string(os.PathListSeparator) + os.Getenv("PATH")}
	scripttest.Test(t, context.Background(), engine, env, "testdata/script/*.txt")
}
