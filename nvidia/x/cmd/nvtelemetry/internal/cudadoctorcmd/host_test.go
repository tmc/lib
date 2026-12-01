package cudadoctorcmd

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestHowFound(t *testing.T) {
	tests := []struct {
		name, opened, file, envValue, ldPath, want string
	}{
		{"env", "/opt/libcuda.so.1", "/opt/libcuda.so.1", "/opt/libcuda.so.1", "", "env CUDA_LIB_PATH"},
		{"candidate", "/usr/lib64-nvidia/libcuda.so.1", "/usr/lib64-nvidia/libcuda.so.550.54.15", "", "", "candidate /usr/lib64-nvidia/libcuda.so.1"},
		{"LD_LIBRARY_PATH", "libcuda.so.1", "/usr/lib64-nvidia/libcuda.so.550.54.15", "", "/usr/local/lib:/usr/lib64-nvidia/", "LD_LIBRARY_PATH /usr/lib64-nvidia/"},
		{"ldconfig", "libcuda.so.1", "/usr/lib/x86_64-linux-gnu/libcuda.so.580.95.05", "", "/usr/lib64-nvidia", "ldconfig libcuda.so.1"},
		{"unmapped", "libcuda.so.1", "", "", "", "dynamic loader libcuda.so.1"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := howFound("CUDA_LIB_PATH", tt.opened, tt.file, tt.envValue, tt.ldPath); got != tt.want {
				t.Errorf("howFound = %q, want %q", got, tt.want)
			}
		})
	}
}

func TestMappedPathIn(t *testing.T) {
	maps := []string{
		"7f00-7f10 r--p 00000000 00:2a 11 /usr/local/cuda-13.0/lib64/libnvrtc.so.13.0.88",
		"7f10-7f20 r-xp 00010000 00:2a 11 /usr/local/cuda-13.0/lib64/libnvrtc.so.13.0.88",
		"7f20-7f30 r--p 00000000 00:2a 12 /usr/local/cuda-13.0/lib64/libnvrtc-builtins.so.13.0.88",
		"7f30-7f40 r-xp 00000000 00:2a 13 /usr/lib64-nvidia/libcuda.so.550.54.15",
		"7f40-7f50 r-xp 00000000 00:2a 14 /a/libdup.so.1",
		"7f50-7f60 r-xp 00000000 00:2a 15 /b/libdup.so.1",
	}
	tests := []struct{ name, want string }{
		{"libnvrtc.so.13", "/usr/local/cuda-13.0/lib64/libnvrtc.so.13.0.88"},
		{"libcuda.so.1", "/usr/lib64-nvidia/libcuda.so.550.54.15"},
		{"libdup.so.1", ""},
		{"libcupti.so.13", ""},
	}
	for _, tt := range tests {
		if got := mappedPathIn(maps, tt.name); got != tt.want {
			t.Errorf("mappedPathIn(%s) = %q, want %q", tt.name, got, tt.want)
		}
	}
}

func TestFindLibrary(t *testing.T) {
	dir := t.TempDir()
	colab := filepath.Join(dir, "usr/lib64-nvidia")
	if err := os.MkdirAll(colab, 0o755); err != nil {
		t.Fatal(err)
	}
	lib := filepath.Join(colab, "libcuda.so.1")
	if err := os.WriteFile(lib, nil, 0o644); err != nil {
		t.Fatal(err)
	}
	dirs := []string{filepath.Join(dir, "missing"), colab}
	if got := findLibrary(dirs, "libcuda.so.1"); got != lib {
		t.Errorf("findLibrary = %q, want %q", got, lib)
	}
	if got := findLibrary(dirs, "libnvrtc.so.13"); got != "" {
		t.Errorf("findLibrary(libnvrtc) = %q, want none", got)
	}
}

func TestIdentityRemedy(t *testing.T) {
	tests := []struct{ file, fs, want string }{
		{"/usr/local/cuda-13.0/lib64/libnvrtc.so.13.0.88", "overlay", "cp /usr/local/cuda-13.0/lib64/libnvrtc*.so* /mnt/nvrtc/ && export NVRTC_LIB_PATH=/mnt/nvrtc/libnvrtc.so.13.0.88"},
		{"/opt/libnvrtc.so.13", "nfs", "set NVRTC_LIB_PATH to the copy"},
		{"", "", "cache stays off"},
	}
	for _, tt := range tests {
		if got := identityRemedy(tt.file, tt.fs); !strings.Contains(got, tt.want) {
			t.Errorf("identityRemedy(%q, %q) = %q, want it to contain %q", tt.file, tt.fs, got, tt.want)
		}
	}
}
