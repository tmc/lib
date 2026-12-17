package main

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"testing"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
	"github.com/tmc/lib/nvidia/x/cmd/internal/cmdwork"
	"rsc.io/script"
	"rsc.io/script/scripttest"
)

// newCLIScript builds cudaprof and prepares an engine to run it. The
// build and the script share a deadline through the last parallel subtest.
func newCLIScript(t *testing.T) (context.Context, *script.Engine, []string) {
	t.Helper()
	ctx := testdeadline.Context(t)
	bin := t.TempDir()
	build := testdeadline.Command(ctx, "go", "build", "-o", filepath.Join(bin, "cudaprof"), ".")
	build.Env = cmdwork.Env(t, os.Environ())
	if out, err := build.CombinedOutput(); err != nil {
		t.Fatalf("build cudaprof: %v\n%s", testdeadline.Err(ctx, err), out)
	}

	// On a busy host the output reader can take longer than script's
	// default 100 ms to drain the pipes after a successful command.
	cmds := scripttest.DefaultCmds()
	cmds["exec"] = script.Exec(func(cmd *exec.Cmd) error {
		return cmd.Process.Signal(os.Interrupt)
	}, testdeadline.WaitDelay)
	engine := &script.Engine{Cmds: cmds, Conds: scripttest.DefaultConds()}
	env := []string{
		"PATH=" + bin + string(os.PathListSeparator) + os.Getenv("PATH"),
		"HOME=" + os.Getenv("HOME"),
		"GOWORK=off",
	}
	return ctx, engine, env
}
