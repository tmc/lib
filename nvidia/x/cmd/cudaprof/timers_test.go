package main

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

func TestTimersScript(t *testing.T) {
	hoist, err := filepath.Abs("../../isa/sass/testdata/timers/hoist.sm_121a.sass")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(hoist); err != nil {
		t.Fatal(err)
	}
	bin := t.TempDir()
	build := exec.Command("go", "build", "-o", filepath.Join(bin, "cudaprof"), ".")
	build.Env = cmdwork.Env(t, os.Environ())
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
		"HOIST=" + hoist,
	}
	scripttest.Test(t, context.Background(), engine, env, "testdata/timers/*.txtar")
}
