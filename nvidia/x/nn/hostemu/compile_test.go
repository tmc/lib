package hostemu

import (
	"errors"
	"os"
	"path/filepath"
	"strconv"
	"testing"
)

// TestRunCompilerOutputHeldOpen compiles through a wrapper that leaves a
// child holding the compiler's output open for three seconds after the
// compiler has exited 0, and requires Run to treat the compile as the
// success it was and go on to run the program.
func TestRunCompilerOutputHeldOpen(t *testing.T) {
	cxx, err := Compiler()
	if errors.Is(err, ErrNoCompiler) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	wrapper := filepath.Join(t.TempDir(), "cxx")
	script := "#!/bin/sh\n" + strconv.Quote(cxx) + " \"$@\"\nrc=$?\nsleep 3 &\nexit $rc\n"
	if err := os.WriteFile(wrapper, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("CXX", wrapper)
	res, err := Run(t.Context(), t.TempDir(), Program{
		Launch:  "v[0] = 7",
		Buffers: []Buffer{{Name: "v", CType: "uint8_t", Data: []byte{0}}},
	})
	if err != nil {
		t.Fatalf("Run with the compiler's output held open: %v", err)
	}
	if got := res["v"]; len(got) != 1 || got[0] != 7 {
		t.Errorf("v = %v, want [7]", got)
	}
}
