package main

import (
	"bytes"
	"fmt"
	"os/exec"
	"strings"
)

// testShards partitions a full test run. Keep explicit -run selections in
// one command: the regexp need not match any tests in an individual shard.
func testShards(dir string, env []string, race bool, run string, pkgs []string) ([][]string, error) {
	args := []string{"test", "-json", "-count=1"}
	list := []string{"list"}
	if race {
		args = append(args, "-race")
		list = append(list, "-race")
	}
	if run != "" {
		args = append(args, "-run", run)
	}
	if run != "" || len(pkgs) == 0 {
		return [][]string{append(args, pkgs...)}, nil
	}
	if len(pkgs) == 1 && pkgs[0] == "./..." {
		// Ask Go for the module's actual packages, including test-only
		// packages. A failed or empty expansion must not shrink the gate.
		cmd := exec.Command("go", append(list, "./...")...)
		cmd.Dir, cmd.Env = dir, env
		var stderr bytes.Buffer
		cmd.Stderr = &stderr
		out, err := cmd.Output()
		if err != nil {
			return nil, fmt.Errorf("go list ./...: %w: %s", err, strings.TrimSpace(stderr.String()))
		}
		pkgs = strings.Fields(string(out))
		if len(pkgs) == 0 {
			return nil, fmt.Errorf("go list ./...: no packages")
		}
	}

	var ordinary, compiler, telemetry []string
	for _, pkg := range pkgs {
		// The full module scan gives import paths. The race tier and
		// -pkg also accept relative package names.
		name := strings.TrimPrefix(pkg, "github.com/tmc/lib/nvidia/")
		switch strings.TrimPrefix(name, "./") {
		case "x/ir/lower", "x/ir/rank", "x/nn/hostemu", "x/nn/train", "x/cmd/internal/emuconf":
			compiler = append(compiler, pkg)
		case "x/obs/telemetry":
			telemetry = append(telemetry, pkg)
		default:
			ordinary = append(ordinary, pkg)
		}
	}
	var shards [][]string
	add := func(pkgs []string, flags ...string) {
		if len(pkgs) > 0 {
			shard := append([]string(nil), args...)
			shard = append(shard, flags...)
			shards = append(shards, append(shard, pkgs...))
		}
	}
	add(ordinary)
	// Compiler subprocesses compete for CPU on small runners. These suites
	// exhausted Go's 10m package timeout, leaving late compiles no time.
	add(compiler, "-p=2", "-parallel=2", "-timeout=30m")
	// Give the 65,536-point round trip a fresh process and deadline.
	const boundary = "^TestOTLPHistogramReadingBoundaries$"
	add(telemetry, "-skip="+boundary)
	add(telemetry, "-run="+boundary, "-timeout=30m")
	return shards, nil
}
