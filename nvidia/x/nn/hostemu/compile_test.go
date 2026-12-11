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

func TestRunErrorSentinels(t *testing.T) {
	if _, err := Compiler(); errors.Is(err, ErrNoCompiler) {
		t.Skip(err)
	} else if err != nil {
		t.Fatal(err)
	}

	t.Run("compile error", func(t *testing.T) {
		_, err := Run(t.Context(), t.TempDir(), Program{
			Source:  "__global__ void bad() { syntax error ",
			Launch:  "eg_emu_launch(dim3(1), dim3(1), 0, bad)",
			Buffers: []Buffer{{Name: "v", CType: "uint8_t", Data: []byte{0}}},
		})
		if !errors.Is(err, ErrCompile) {
			t.Fatalf("Run syntax error: err = %v, want errors.Is(_, ErrCompile)", err)
		}
		if errors.Is(err, ErrDeviceFault) {
			t.Fatalf("Run syntax error unexpectedly matched ErrDeviceFault: %v", err)
		}
	})

	t.Run("device fault", func(t *testing.T) {
		_, err := Run(t.Context(), t.TempDir(), Program{
			Launch:  "std::abort()",
			Buffers: []Buffer{{Name: "v", CType: "uint8_t", Data: []byte{0}}},
		})
		if !errors.Is(err, ErrDeviceFault) {
			t.Fatalf("Run abort: err = %v, want errors.Is(_, ErrDeviceFault)", err)
		}
		if errors.Is(err, ErrCompile) {
			t.Fatalf("Run abort unexpectedly matched ErrCompile: %v", err)
		}
	})
}
