//go:build linux

package scoredartifact

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestSealedExecAndPreload(t *testing.T) {
	cc, err := exec.LookPath("cc")
	if err != nil {
		t.Skip("C compiler unavailable")
	}
	if err := canSeal(); err != nil {
		t.Skipf("memfd unavailable: %v", err)
	}
	harness := []byte(`#include <stdio.h>
#include <stdlib.h>
int main(int argc, char **argv) {
    if (argc != 2 || !getenv("GATE7_TEST_PRELOADED")) return 1;
    FILE *f = fopen(argv[1], "r");
    if (!f) return 2;
    printf("%c\n", fgetc(f));
    return 0;
}`)
	preload := []byte(`#include <stdlib.h>
__attribute__((constructor)) static void startup(void) {
    setenv("GATE7_TEST_PRELOADED", "1", 1);
}`)
	build := func(name string, source []byte, flags ...string) []byte {
		dir := t.TempDir()
		in, out := filepath.Join(dir, name+".c"), filepath.Join(dir, name)
		if err := os.WriteFile(in, source, 0o600); err != nil {
			t.Fatal(err)
		}
		args := append(flags, "-o", out, in)
		if b, err := exec.Command(cc, args...).CombinedOutput(); err != nil {
			t.Fatalf("build %s: %v: %s", name, err, b)
		}
		b, err := os.ReadFile(out)
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	var set Set
	t.Cleanup(func() { _ = set.Close() })
	for i, raw := range [][]byte{build("harness", harness), []byte("F"), []byte("P"), build("preload", preload, "-shared", "-fPIC")} {
		f, err := seal(fmt.Sprintf("test-%d", i), raw)
		if err != nil {
			t.Fatal(err)
		}
		set.files[i] = f
		if err := f.Chmod(0o700); err != nil {
			t.Fatal(err)
		}
		mutated, err := os.OpenFile(fmt.Sprintf("/proc/self/fd/%d", f.Fd()), os.O_WRONLY, 0)
		if err != nil {
			t.Fatal(err)
		}
		_, err = mutated.WriteAt([]byte("M"), 0)
		_ = mutated.Close()
		if err == nil {
			t.Fatal("sealed artifact allowed mutation")
		}
	}
	paths, files, err := set.Open(5)
	if err != nil {
		t.Fatal(err)
	}
	defer closeAll(files)
	cmd := exec.CommandContext(t.Context(), paths.Harness, paths.Fixture)
	pipePlaceholder, err := os.Open(os.DevNull)
	if err != nil {
		t.Fatal(err)
	}
	defer pipePlaceholder.Close()
	cmd.ExtraFiles = append([]*os.File{pipePlaceholder, pipePlaceholder}, files...)
	cmd.Env = []string{"LD_PRELOAD=" + paths.NVBit}
	out, err := cmd.CombinedOutput()
	if err != nil || strings.TrimSpace(string(out)) != "F" {
		t.Fatalf("execute inherited sealed harness and preload: %v: %s", err, out)
	}
}
