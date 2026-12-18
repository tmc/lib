package tileir

import (
	"context"
	"fmt"
	"os/exec"
	"strings"
)

// Version returns the path of the tileiras that Assemble would run with
// opts and the line of its --version output that names the toolkit
// release, such as "Cuda compilation tools, release 13.5, V13.5.37", or
// the first line if no line does, so that a record of an assembly can say
// which assembler made it. It honors WithPath and WithAssemblerEnv.
// It returns ErrNotFound if there is no tileiras.
func Version(ctx context.Context, opts ...Option) (path, version string, err error) {
	var cfg config
	for _, opt := range opts {
		opt(&cfg)
	}
	path = findTileiras(cfg.tileirasPath)
	if path == "" {
		return "", "", ErrNotFound
	}
	cmd := exec.CommandContext(ctx, path, "--version")
	cmd.Env = cfg.tileirasEnv(cmd.Path)
	out, err := cmd.CombinedOutput()
	if err != nil {
		return path, "", fmt.Errorf("tileiras: reading version: %w", err)
	}
	for line := range strings.Lines(string(out)) {
		line = strings.TrimSpace(line)
		if strings.Contains(line, ", release ") {
			return path, line, nil
		}
		if version == "" {
			version = line
		}
	}
	if version == "" {
		return path, "", fmt.Errorf("tileiras: reading version: %s --version printed nothing", path)
	}
	return path, version, nil
}
