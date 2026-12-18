package tileir

import (
	"os"
	"path/filepath"
	"slices"
	"testing"
)

func TestTileirasEnv(t *testing.T) {
	t.Setenv("CUDA_HOME", "/older")
	root := t.TempDir()
	dir := filepath.Join(root, "bin")
	if err := os.Mkdir(dir, 0755); err != nil {
		t.Fatal(err)
	}
	bin := filepath.Join(dir, "tileiras")
	var cfg config
	if cfg.tileirasEnv(bin) != nil {
		t.Fatal("changed environment without companion tools")
	}
	if err := os.WriteFile(filepath.Join(dir, "ptxas"), nil, 0755); err != nil {
		t.Fatal(err)
	}
	if env := cfg.tileirasEnv(bin); len(env) == 0 || env[len(env)-1] != "CUDA_HOME="+root {
		t.Error("did not select the assembler's toolkit")
	}
	for _, env := range [][]string{{}, {"CUDA_HOME=/explicit"}} {
		WithAssemblerEnv(env)(&cfg)
		if got := cfg.tileirasEnv(bin); got == nil || !slices.Equal(got, env) {
			t.Errorf("explicit environment changed to %q", got)
		}
	}
}
