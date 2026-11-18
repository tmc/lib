package nvtopcmd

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

// TestScript runs nvtop as a program and checks what it prints. The
// scripts that need a GPU are guarded by the nvml condition.
func TestScript(t *testing.T) {
	bin := t.TempDir()
	parentBin := filepath.Join(bin, "nvtelemetry-parent")
	build := exec.Command("go", "build", "-o", parentBin, "../..")
	build.Env = cmdwork.Env(t, os.Environ())
	if out, err := build.CombinedOutput(); err != nil {
		t.Fatalf("build nvtelemetry: %v\n%s", err, out)
	}
	wrapper := "#!/bin/sh\nexec \"" + parentBin + "\" top \"$@\"\n"
	if err := os.WriteFile(filepath.Join(bin, "nvtop"), []byte(wrapper), 0o755); err != nil {
		t.Fatal(err)
	}
	conds := scripttest.DefaultConds()
	conds["nvml"] = script.BoolCondition("NVML reports a device", haveDevice())
	engine := &script.Engine{
		Cmds:  scripttest.DefaultCmds(),
		Conds: conds,
	}
	env := []string{
		"PATH=" + bin + string(os.PathListSeparator) + os.Getenv("PATH"),
		"HOME=" + os.Getenv("HOME"),
	}
	scripttest.Test(t, context.Background(), engine, env, "testdata/script/*.txt")
}

// haveDevice reports whether NVML loads and reports a device.
func haveDevice() bool {
	src, err := openNVML(newHost(os.DirFS("/proc")))
	if err != nil {
		return false
	}
	defer src.close()
	return len(src.devices()) > 0
}
