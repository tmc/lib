//go:build (amd64 || arm64) && (darwin || freebsd || linux || netbsd)

package ffi_test

import (
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"syscall"
	"testing"

	ffi "github.com/tmc/lib/nvidia/internal/ffi"
)

func buildTestLib(t *testing.T, code string) string {
	t.Helper()
	dir := t.TempDir()
	src := filepath.Join(dir, "lib.c")
	if err := os.WriteFile(src, []byte(code), 0o644); err != nil {
		t.Fatal(err)
	}
	ext := ".so"
	if runtime.GOOS == "darwin" {
		ext = ".dylib"
	}
	lib := filepath.Join(dir, "libtest"+ext)
	cc := os.Getenv("CC")
	if cc == "" {
		cc = "cc"
	}
	ccArgs := []string{"-shared", "-fPIC", "-o", lib, src}
	if runtime.GOOS == "darwin" {
		arch := runtime.GOARCH
		if arch == "amd64" {
			arch = "x86_64"
		}
		ccArgs = append([]string{"-arch", arch}, ccArgs...)
	}
	if out, err := exec.Command(cc, ccArgs...).CombinedOutput(); err != nil {
		t.Fatalf("cc: %v\n%s", err, out)
	}
	return lib
}

func TestLoaderOpenSymClose(t *testing.T) {
	libPath := buildTestLib(t, `
#include <stdint.h>
int64_t add42(int64_t x) { return x + 42; }
`)

	h, err := ffi.Open(libPath)
	if errors.Is(err, ffi.ErrCgoDisabled) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatalf("Open(%q): %v", libPath, err)
	}

	fn, err := ffi.Sym(h, "add42")
	if err != nil {
		t.Fatalf("Sym(add42): %v", err)
	}

	var args [ffi.MaxArgs]uintptr
	args[0] = 8
	r1, _, _ := ffi.Call(fn, 1, &args, 0)
	if r1 != 50 {
		t.Fatalf("add42(8) = %d, want 50", r1)
	}

	if _, err := ffi.Sym(h, "nonexistent_symbol_v011"); err == nil {
		t.Fatal("Sym(nonexistent_symbol_v011) = nil, want error")
	}

	if err := ffi.Close(h); err != nil {
		t.Fatalf("Close(valid handle): %v", err)
	}

	if _, err := ffi.Open(filepath.Join(t.TempDir(), "does_not_exist.so")); err == nil {
		t.Fatal("Open(missing) = nil, want error")
	}

	// On darwin, dlclose(NULL) is defined to fail and populate dlerror().
	// (On glibc Linux, dlclose(NULL) is undefined behavior and can SIGSEGV.)
	if runtime.GOOS == "darwin" {
		err := ffi.Close(0)
		if err == nil {
			t.Fatal("Close(0) = nil, want error on darwin")
		}
		if !strings.Contains(err.Error(), "dlclose failed") {
			t.Fatalf("Close(0) error = %q, want substring %q", err.Error(), "dlclose failed")
		}
	}
}

func TestCallErrno_WidthAndReturn(t *testing.T) {
	if runtime.GOOS != "darwin" && runtime.GOOS != "linux" {
		t.Skipf("CallErrno width test runs on darwin/linux, got %s", runtime.GOOS)
	}
	fn := buildSym(t, `
#include <errno.h>
#include <stdint.h>
uint64_t set_errno_ret(int64_t v) {
	errno = (int)v;
	return UINT64_C(0x1122334455667788);
}
`, "set_errno_ret")

	wants := []syscall.Errno{syscall.ENOENT, syscall.EIO, syscall.EINVAL, 0}
	for _, want := range wants {
		var args [ffi.MaxArgs]uintptr
		args[0] = uintptr(want)
		r1, _, errno := ffi.CallErrno(fn, 1, &args, 0)
		if uint64(r1) != 0x1122334455667788 {
			t.Fatalf("CallErrno set_errno_ret(%d): r1 = %#x, want 0x1122334455667788", want, r1)
		}
		if syscall.Errno(errno) != want {
			t.Errorf("CallErrno set_errno_ret(%d): errno = %d, want %d", want, errno, want)
		}
		if runtime.GOOS == "darwin" {
			r1, _, r3 := ffi.Call(fn, 1, &args, 0)
			if uint64(r1) != 0x1122334455667788 {
				t.Fatalf("Call set_errno_ret(%d): r1 = %#x, want 0x1122334455667788", want, r1)
			}
			if r3>>32 != 0 {
				t.Fatalf("Call set_errno_ret(%d): upper 32 bits of r3 non-zero: %#x", want, r3)
			}
			if syscall.Errno(r3) != want {
				t.Errorf("Call set_errno_ret(%d): r3 = %d, want %d", want, r3, want)
			}
		}
	}
}
