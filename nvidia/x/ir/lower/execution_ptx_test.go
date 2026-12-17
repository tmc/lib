package lower

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
)

func TestExecutionPTXRetry(t *testing.T) {
	version := fmt.Errorf("load PTX: %w", &driver.CallError{Func: "cuModuleLoadDataEx", Result: driver.ErrUnsupportedPtxVersion})
	pending := &executionPendingCleanup{cause: version}
	for _, tc := range []struct {
		name string
		err  error
		want bool
	}{
		{"accepted", nil, false},
		{"unsupported", version, true},
		{"invalid PTX", driver.ErrInvalidPtx, false},
		{"unrelated", errors.New("unsupported PTX version"), false},
		{"pending unload", fmt.Errorf("module: %w", pending), false},
		{"restore failure", errors.Join(version, errors.New("restore current context")), false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := retryExecutionPTX(tc.err); got != tc.want {
				t.Fatalf("retry = %v, want %v", got, tc.want)
			}
		})
	}
	if pending.calls != 0 {
		t.Fatalf("cleanup ran %d times", pending.calls)
	}
}

func TestExecutionPTXCompiler(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("requires a POSIX shell")
	}
	dir := t.TempDir()
	compiler := filepath.Join(dir, "nvcc")
	compile := func(ctx context.Context) (string, error) {
		ptx, err := compileExecutionPTX(ctx, compiler, "compute_121", "test kernel")
		return string(ptx), err
	}
	if _, err := compile(t.Context()); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("missing compiler: %v", err)
	}
	write := func(script string) {
		t.Helper()
		if err := os.WriteFile(compiler, []byte("#!/bin/sh\nset -eu\n"+script), 0700); err != nil {
			t.Fatal(err)
		}
	}
	write(`test "$*" = "--ptx --fmad=false -arch=compute_121 -o kernel.ptx kernel.cu"
test "$(cat kernel.cu)" = "test kernel"
pwd > "$0.dir"
echo ".version 9.0" > kernel.ptx
`)
	for _, ctx := range []context.Context{nil, t.Context()} {
		got, err := compile(ctx)
		if err != nil || got != ".version 9.0\n" {
			t.Fatalf("compile: got %q, %v", got, err)
		}
		scratch, err := os.ReadFile(compiler + ".dir")
		if err != nil {
			t.Fatal(err)
		}
		if _, err := os.Stat(strings.TrimSpace(string(scratch))); !os.IsNotExist(err) {
			t.Fatalf("scratch directory left behind: %v", err)
		}
	}
	write(`echo compiler diagnostic >&2
exit 1
`)
	if _, err := compile(t.Context()); err == nil || !strings.Contains(err.Error(), "compiler diagnostic") {
		t.Fatalf("lost compiler diagnostic: %v", err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := compile(ctx); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled compile: %v", err)
	}
	write(": > kernel.ptx\n")
	if _, err := compile(t.Context()); err == nil {
		t.Fatal("accepted empty compiler output")
	}
}
