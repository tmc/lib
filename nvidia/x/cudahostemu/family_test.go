package cudahostemu

import (
	"os"
	"path/filepath"
	"runtime"
	"testing"
)

// TestCompilerFamily runs stand-in compilers that print the first lines of
// real --version banners.
func TestCompilerFamily(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("stand-in compilers are shell scripts")
	}
	for _, tt := range []struct {
		banner, want string
	}{
		{"Apple clang version 21.0.0 (clang-2100.1.1.101)", "clang"},
		{"Ubuntu clang version 18.1.3 (1ubuntu1)", "clang"},
		{"g++ (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0\nCopyright (C) 2023 Free Software Foundation, Inc.", "gcc"},
		{"g++-16 (Homebrew GCC 16.1.0) 16.1.0\nCopyright (C) 2026 Free Software Foundation, Inc.", "gcc"},
		{"icpx (R) 2025.0.0", ""},
	} {
		cxx := filepath.Join(t.TempDir(), "cxx")
		if err := os.WriteFile(cxx, []byte("#!/bin/sh\ncat <<'EOF'\n"+tt.banner+"\nEOF\n"), 0o755); err != nil {
			t.Fatal(err)
		}
		got, err := CompilerFamily(cxx)
		if err != nil {
			t.Fatal(err)
		}
		if got != tt.want {
			t.Errorf("banner %q: family %q, want %q", tt.banner, got, tt.want)
		}
	}
	if _, err := CompilerFamily(filepath.Join(t.TempDir(), "missing")); err == nil {
		t.Error("missing compiler: no error")
	}
}
