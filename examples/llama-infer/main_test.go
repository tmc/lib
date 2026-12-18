package main

import (
	"context"
	"os"
	"path/filepath"
	"runtime"
	"testing"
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
