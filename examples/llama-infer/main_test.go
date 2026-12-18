package main

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
)

func TestCrossPlatformLlamaInfer(t *testing.T) {
	// dlerror reports the last load failure on the calling thread.
	if runtime.GOOS == "linux" {
		runtime.LockOSThread()
		defer runtime.UnlockOSThread()
	}
	cfg := DefaultTinyLlamaConfig()
	if err := runPlatform(context.Background(), cfg); err != nil {
		skipIfNoTPU(t, err)
		if missingCUDADriver(err) {
			for _, name := range []string{"LIB_CUDA_HARDWARE_TEST", "CUDA_NATIVE_TESTS", "LLAMA_NATIVE_TESTS", "LLAMA_INFER_NATIVE_TEST"} {
				if os.Getenv(name) == "1" {
					t.Fatalf("%s requires CUDA: %v", name, err)
				}
			}
			t.Skipf("CUDA driver unavailable: %v", err)
		}
		t.Fatalf("runPlatform failed: %v", err)
	}
}

// missingCUDADriver reports whether every default lookup failed because
// libcuda itself was absent. A broken driver or explicit path is an error.
func missingCUDADriver(err error) bool {
	load, ok := errors.AsType[*driver.LibraryError](err)
	if !ok || load.Library != "libcuda" || load.Path != "" || len(load.Attempts) == 0 {
		return false
	}
	for _, a := range load.Attempts {
		if a.Err == nil || a.Err.Error() != a.Name+": cannot open shared object file: No such file or directory" {
			return false
		}
	}
	return true
}

func TestMissingCUDADriver(t *testing.T) {
	const name = "libcuda.so.1"
	const absent = ": cannot open shared object file: No such file or directory"
	load := func(path string, messages ...string) error {
		e := &driver.LibraryError{Library: "libcuda", Path: path}
		for _, msg := range messages {
			e.Attempts = append(e.Attempts, driver.LibraryAttempt{Name: name, Err: errors.New(msg)})
		}
		return fmt.Errorf("cuda initialization: %w", e)
	}
	for _, tt := range []struct {
		name string
		err  error
		want bool
	}{
		{"missing", load("", name+absent), true},
		{"explicit", load(name, name+absent), false},
		{"dependency", load("", "libother.so"+absent), false},
		{"broken", load("", name+": invalid ELF header", name+absent), false},
		{"unknown", load("", ""), false},
		{"no attempts", load(""), false},
		{"initialization", errors.New("driver initialization failed"), false},
	} {
		if got := missingCUDADriver(tt.err); got != tt.want {
			t.Errorf("%s: missingCUDADriver(%v) = %v, want %v", tt.name, tt.err, got, tt.want)
		}
	}
}

func TestContextLength(t *testing.T) {
	tests := []struct {
		name      string
		requested int
		modelMax  int
		explicit  bool
		want      int
		wantErr   bool
	}{
		{"under model", 4096, 131072, true, 4096, false},
		{"model max", 131072, 131072, true, 131072, false},
		{"explicit over model", 262144, 131072, true, 0, true},
		{"default over model", 2048, 1024, false, 1024, false},
		{"unknown model", 65536, 0, true, 65536, false},
		{"zero takes model", 0, 131072, true, 131072, false},
		{"zero without model", 0, 0, true, 0, true},
		{"negative", -1, 131072, true, 0, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := contextLength(tt.requested, tt.modelMax, tt.explicit)
			if (err != nil) != tt.wantErr || got != tt.want {
				t.Errorf("contextLength(%d, %d, %v) = %d, %v; want %d, error %v", tt.requested, tt.modelMax, tt.explicit, got, err, tt.want, tt.wantErr)
			}
		})
	}
}

func TestModelContext(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(`{"max_position_embeddings":131072}`), 0o644); err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		name string
		path string
		want int
	}{
		{"checkpoint", dir, 131072},
		{"no checkpoint", "", 8192},
		{"missing config", t.TempDir(), 8192},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := modelContext(Llama3_2_1BConfig(tt.path)); got != tt.want {
				t.Errorf("modelContext = %d, want %d", got, tt.want)
			}
		})
	}
}
