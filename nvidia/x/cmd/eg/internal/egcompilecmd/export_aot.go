package egcompilecmd

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
)

func handleAOT(opts compileOptions, out compiledOutput) error {
	plan, err := json.MarshalIndent(out, "", "  ")
	if err != nil {
		return fmt.Errorf("encode AOT plan: %w", err)
	}
	artifacts := []struct {
		name string
		data []byte
	}{
		{"kernels.cu", []byte(out.CUDASource)},
		{"kernels_tvmffi.h", []byte(out.TVMFFISource)},
		{"plan.json", append(plan, '\n')},
	}
	if opts.aotCheck != "" {
		for _, artifact := range artifacts {
			path := filepath.Join(opts.aotCheck, artifact.name)
			info, err := os.Lstat(path)
			if err != nil {
				return fmt.Errorf("check AOT artifact: %w", err)
			}
			if !info.Mode().IsRegular() {
				return fmt.Errorf("check AOT artifact %s: expected regular file", path)
			}
			got, err := os.ReadFile(path)
			if err != nil {
				return fmt.Errorf("check AOT artifact: %w", err)
			}
			if !bytes.Equal(got, artifact.data) {
				return fmt.Errorf("AOT artifact drift: %s differs from regenerated output", path)
			}
		}
		return nil
	}
	// Claim a new directory. Refuse existing destinations so a failed or
	// concurrent generation cannot replace previously generated artifacts.
	if err := os.Mkdir(opts.aotOut, 0o755); err != nil {
		return fmt.Errorf("create AOT directory: %w", err)
	}
	for _, artifact := range artifacts {
		path := filepath.Join(opts.aotOut, artifact.name)
		if err := os.WriteFile(path, artifact.data, 0o644); err != nil {
			// The directory was created by this invocation. A partial set is
			// never a successful check, even if cleanup also fails.
			for _, partial := range artifacts {
				_ = os.Remove(filepath.Join(opts.aotOut, partial.name))
			}
			_ = os.Remove(opts.aotOut)
			return fmt.Errorf("write AOT artifact: %w", err)
		}
	}
	return nil
}
