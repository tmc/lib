//go:build !tpu

package main

import (
	"fmt"
	"os"
)

// serveSourcePath is the file compiler.serve_source_path names, whose
// contents replace the embedded serve.cu, or "". serveSourceErr is why it
// could not be read; serve steps fail to compile with it.
var serveSourcePath string
var serveSourceErr error

func init() {
	p := os.Getenv("LLAMA_INFER_SERVE_SOURCE")
	if p == "" {
		return
	}
	b, err := os.ReadFile(p)
	if err != nil {
		serveSourceErr = fmt.Errorf("compiler.serve_source_path: %w", err)
		return
	}
	serveKernelsCUDA, serveSourcePath = string(b), p
}
