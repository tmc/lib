package main

import (
	"context"
	"encoding/hex"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cmd/internal/cmdwork"

	"rsc.io/script"
	"rsc.io/script/scripttest"
)

// TestThirdPartyWorkflowScript builds cudavet, cudabin, and cudaprof as
// standalone pure-Go binaries and runs testdata/script/third_party_workflow.txtar
// with PATH restricted to $WORK/bin (no nvdisasm, nvcc, go, or python3),
// verifying the language-neutral vetting workflow on a clean machine.
func TestThirdPartyWorkflowScript(t *testing.T) {
	if testing.Short() {
		t.Skip("builds CLI binaries")
	}
	thirdParty, err := filepath.Abs("../testdata/thirdparty")
	if err != nil {
		t.Fatal(err)
	}
	binDir := t.TempDir()
	for _, target := range []struct {
		name string
		pkg  string
	}{
		{"cudavet", "../cudavet"},
		{"cudabin", "."},
		{"cudaprof", "../cudaprof"},
	} {
		outPath := filepath.Join(binDir, target.name)
		cmd := exec.Command("go", "build", "-o", outPath, target.pkg)
		cmd.Env = append(cmdwork.Env(t, os.Environ()), "CGO_ENABLED=0")
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("build %s: %v\n%s", target.name, err, out)
		}
	}

	cmds := scripttest.DefaultCmds()
	cmds["unhex"] = script.Command(
		script.CmdUsage{Summary: "decode a hex cubin fixture into a raw .cubin file", Args: "src dst"},
		func(s *script.State, args ...string) (script.WaitFunc, error) {
			if len(args) != 2 {
				return nil, script.ErrUsage
			}
			text, err := os.ReadFile(s.Path(args[0]))
			if err != nil {
				return nil, err
			}
			raw, err := hex.DecodeString(strings.Join(strings.Fields(string(text)), ""))
			if err != nil {
				return nil, err
			}
			return nil, os.WriteFile(s.Path(args[1]), raw, 0o600)
		},
	)
	cmds["certifypin"] = script.Command(
		script.CmdUsage{Summary: "parse manifest ID from cudaprof certify stderr file into MANIFEST_ID env var", Args: "stderr_file"},
		func(s *script.State, args ...string) (script.WaitFunc, error) {
			if len(args) != 1 {
				return nil, script.ErrUsage
			}
			b, err := os.ReadFile(s.Path(args[0]))
			if err != nil {
				return nil, err
			}
			rest, ok := strings.CutPrefix(strings.TrimSpace(string(b)), "manifest ")
			if !ok {
				return nil, fmt.Errorf("unexpected certify stderr: %q", string(b))
			}
			id, _, ok := strings.Cut(rest, ":")
			if !ok || len(id) != 64 {
				return nil, fmt.Errorf("invalid manifest ID in %q", string(b))
			}
			s.Setenv("MANIFEST_ID", id)
			return nil, nil
		},
	)

	engine := &script.Engine{
		Cmds:  cmds,
		Conds: scripttest.DefaultConds(),
	}
	env := []string{
		"PATH=" + binDir,
		"HOME=" + t.TempDir(),
		"THIRDPARTY=" + thirdParty,
	}
	scripttest.Test(t, context.Background(), engine, env, "testdata/script/third_party_workflow.txtar")
}
