package main

import (
	"os"
	"regexp"
	"strings"
	"testing"
)

// TestCUDACompressedCacheStoresFP32 pins the compressed cache row store to
// ds4's CUDA build, which keeps both the attention and the indexer compressed
// cache in fp32 (DS4_GPU_ATTN_COMP_CACHE_F16 is 0 off Apple, ds4.c:16148-16157
// at 11e8cad; the indexer cache is allocated as float, ds4.c:18382-18385). It
// reads the kernel source, so it runs without a GPU; the stored values are
// checked on a device by TestCUDACompressedCompressor.
func TestCUDACompressedCacheStoresFP32(t *testing.T) {
	src, err := os.ReadFile("cuda_compressed.cu")
	if err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct {
		fn    string
		width string
	}{
		{"ds4_compressor_attention_row", "512"},
		{"ds4_compressor_indexer_row", "128"},
	} {
		t.Run(tt.fn, func(t *testing.T) {
			body := cudaDeviceFunctionBody(t, string(src), tt.fn)
			if !strings.Contains(body, "float *cache") {
				t.Fatalf("%s: cache is not a float buffer", tt.fn)
			}
			store := regexp.MustCompile(`cache\[row\*`+tt.width+`\+t\]=([^;]*);`).FindAllStringSubmatch(body, -1)
			if len(store) != 1 {
				t.Fatalf("%s: found %d cache row stores, want 1", tt.fn, len(store))
			}
			if got := store[0][1]; got != "x[t]" {
				t.Fatalf("%s stores %s, want x[t] unrounded as ds4's fp32 cache", tt.fn, got)
			}
		})
	}
}

// cudaDeviceFunctionBody returns the text from the definition of the named
// function to the next top-level closing brace.
func cudaDeviceFunctionBody(t *testing.T, src, name string) string {
	t.Helper()
	i := strings.Index(src, " "+name+"(")
	if i < 0 {
		t.Fatalf("%s not found", name)
	}
	end := strings.Index(src[i:], "\n}\n")
	if end < 0 {
		t.Fatalf("%s: no closing brace", name)
	}
	return src[i : i+end]
}
