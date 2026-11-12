//go:build linux

package cufile

import (
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"testing"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
)

func TestLoadOrderNative(t *testing.T) {
	if path := os.Getenv("CUFILE_ORDER_STUB"); path != "" {
		t.Setenv("CODEGEN_SKIP_BINDINGS", "")
		t.Setenv("CUFILE_LIB_PATH", path)
		for _, adopt := range []string{"", path} {
			if err := Close(); err != nil {
				t.Fatal(err)
			}
			if err := checkLib(); err != nil {
				t.Fatal(err)
			}
			conflict := func(want bool) {
				t.Helper()
				var e *LibraryConflictError
				if err := Load(path + ".other"); !errors.As(err, &e) {
					t.Fatalf("conflict=%v", err)
				}
				if e.Implicit != want {
					t.Fatalf("Implicit=%v, want %v", e.Implicit, want)
				}
			}
			conflict(true)
			conflict(true)
			if err := Load(adopt); err != nil {
				t.Fatal(err)
			}
			conflict(false)
		}
		if err := Close(); err != nil {
			t.Fatal(err)
		}
		if err := Load(path); err != nil {
			t.Fatal(err)
		}
		if !explicitLoad {
			t.Fatal("fresh explicit load not recorded")
		}
		if err := Close(); err != nil {
			t.Fatal(err)
		}
		t.Log("lazy conflicts, empty/same-path adoption, rejected calls, close reset, fresh explicit load passed")
		return
	}
	if runtime.GOOS != "darwin" && runtime.GOOS != "linux" {
		t.Skip("requires dlopen host")
	}
	cc, err := exec.LookPath("cc")
	if err != nil {
		t.Skip("requires C compiler")
	}
	home, err := os.UserHomeDir()
	if err != nil {
		t.Fatal(err)
	}
	base := filepath.Join(home, "tmp")
	if err := os.MkdirAll(base, 0700); err != nil {
		t.Fatal(err)
	}
	dir, err := os.MkdirTemp(base, "cufile-load-order-")
	if err != nil {
		t.Fatal(err)
	}
	defer os.RemoveAll(dir)
	src := filepath.Join(dir, "stub.c")
	if err := os.WriteFile(src, []byte("int cufile_test_stub(void) { return 42; }\n"), 0600); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "stub.so")
	flag := "-shared"
	if runtime.GOOS == "darwin" {
		flag = "-dynamiclib"
	}
	ctx := testdeadline.Context(t)
	if b, err := testdeadline.Command(ctx, cc, flag, "-fPIC", src, "-o", path).CombinedOutput(); err != nil {
		t.Fatalf("compile: %v\n%s", testdeadline.Err(ctx, err), b)
	}
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command(exe, "-test.run=^TestLoadOrderNative$", "-test.v")
	cmd.Env = append(os.Environ(), "CUFILE_ORDER_STUB="+path, "CUFILE_LIB_PATH="+path, "CODEGEN_SKIP_BINDINGS=")
	b, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("loader ordering: %v\n%s", err, b)
	}
	t.Log(string(b))
}
