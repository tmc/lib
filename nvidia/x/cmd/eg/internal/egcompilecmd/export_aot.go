package egcompilecmd

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"

	"github.com/tmc/lib/nvidia/x/ir/lower"
)

var tileIRArtifactName = regexp.MustCompile(`^m[0-9]+-kernel[0-9]+\.tileir$`)

func handleAOT(opts compileOptions, out compiledOutput) error {
	plan, err := json.MarshalIndent(out, "", "  ")
	if err != nil {
		return fmt.Errorf("encode AOT plan: %w", err)
	}
	artifacts := []aotArtifact{
		{"kernels.cu", []byte(out.CUDASource)},
		{"kernels_tvmffi.h", []byte(out.TVMFFISource)},
		{"plan.json", append(plan, '\n')},
	}
	if opts.aotTileIR {
		for _, m := range out.Buckets {
			files, err := lowerAOTBucket(m, out.Layers[m].Plan)
			if err != nil {
				return err
			}
			artifacts = append(artifacts, files...)
		}
	}

	return publishAOT(opts, artifacts, nil)
}

func publishAOT(opts compileOptions, artifacts []aotArtifact, stageOwned func(string) bool) error {
	if opts.aotCheck != "" {
		expected := make(map[string]bool, len(artifacts))
		for _, artifact := range artifacts {
			expected[artifact.name] = true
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
		entries, err := os.ReadDir(opts.aotCheck)
		if err != nil {
			return fmt.Errorf("list AOT artifacts: %w", err)
		}
		for _, entry := range entries {
			name := entry.Name()
			if expected[name] {
				continue
			}
			if tileIRArtifactName.MatchString(name) {
				return fmt.Errorf("AOT artifact drift: unexpected Tile IR artifact %s", filepath.Join(opts.aotCheck, name))
			}
			if stageOwned != nil && stageOwned(name) {
				return fmt.Errorf("AOT artifact drift: unexpected staged artifact %s", filepath.Join(opts.aotCheck, name))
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

type aotArtifact struct {
	name string
	data []byte
}

func lowerAOTBucket(m int, plan *lower.Plan) ([]aotArtifact, error) {
	mods, err := lower.LowerPlan(plan)
	if err != nil {
		return nil, fmt.Errorf("Tile IR export M=%d: %w", m, err)
	}
	artifacts := make([]aotArtifact, 0, len(mods))
	for i, mod := range mods {
		artifacts = append(artifacts, aotArtifact{
			name: fmt.Sprintf("m%d-kernel%03d.tileir", m, i),
			data: []byte(mod.String()),
		})
	}
	return artifacts, nil
}
