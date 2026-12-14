package main

import (
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"
)

func TestVetEnv(t *testing.T) {
	for _, tgt := range []target{{"darwin", "amd64"}, {"darwin", "arm64"}, {"linux", "amd64"}, {"linux", "arm64"}} {
		want := "0"
		if runtime.GOOS == "darwin" && tgt.goos == "darwin" && tgt.goarch == runtime.GOARCH {
			want = "1"
		}
		t.Setenv("CGO_ENABLED", "1")
		var settings []string
		for _, pair := range tgt.vetEnv("off") {
			if strings.HasPrefix(pair, "CGO_ENABLED=") {
				settings = append(settings, pair)
			}
		}
		if !slices.Equal(settings, []string{"CGO_ENABLED=" + want}) || tgt.satisfies("cgo") != (want == "1") {
			t.Errorf("%v: %v, cgo tag %t, want CGO_ENABLED=%s", tgt, settings, tgt.satisfies("cgo"), want)
		}
	}
}

func TestRaceShards(t *testing.T) {
	shards, err := testShards("", nil, true, "", raceNvidiaCandidates)
	if err != nil {
		t.Fatal(err)
	}
	if len(shards) != 3 {
		t.Fatalf("got %d shards, want 3", len(shards))
	}
	for _, args := range shards {
		if !slices.Contains(args, "-race") {
			t.Errorf("missing -race in %q", args)
		}
	}
	for _, pkg := range []string{"./x/cuda/handoff", "./x/cuda/lock", "./x/cuda/nvtx", "./x/cuda/vmmarena"} {
		if !slices.Contains(shards[0], pkg) {
			t.Errorf("missing race coverage of %s", pkg)
		}
	}
	// An explicit test selection need not match every shard.
	shards, err = testShards("", nil, true, "^TestFoo$", raceNvidiaCandidates)
	if err != nil || len(shards) != 1 || !slices.Contains(shards[0], "^TestFoo$") || !slices.Contains(shards[0], "./x/obs/telemetry") {
		t.Fatalf("focused run: %v, %v", shards, err)
	}
}

func TestShardCoverage(t *testing.T) {
	if testing.Short() {
		t.Skip("runs go test")
	}
	dir := t.TempDir()
	files := map[string]string{
		"go.mod": "module github.com/tmc/lib/nvidia\n\ngo 1.27.0\n",
		"p/p_test.go": `package p
import "testing"
func TestOrdinary(t *testing.T) {}
`,
		"x/ir/lower/lower_test.go": `package lower
import ("testing"; "time")
func TestCompiler(t *testing.T) {
	if dl, ok := t.Deadline(); !ok || time.Until(dl) < 15*time.Minute {
		t.Fatal("missing extended compiler deadline")
	}
}
`,
		"x/obs/telemetry/telemetry_test.go": `package telemetry
import ("os"; "testing"; "time")
func TestSmall(t *testing.T) {}
func TestOTLPHistogramReadingBoundaries(t *testing.T) {
	if dl, ok := t.Deadline(); !ok || time.Until(dl) < 15*time.Minute {
		t.Fatal("missing extended telemetry deadline")
	}
	if os.Getenv("SKIP_BOUNDARY") == "1" {
		t.Skip("missing boundary")
	}
}
`,
	}
	for name, contents := range files {
		path := filepath.Join(dir, filepath.FromSlash(name))
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(contents), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	res := runGoTest(dir, "", 1, 1, false, nil, "./...")
	if !res.OK || res.Passed != 4 || !strings.Contains(res.Detail, "package runs: 4 passed") {
		t.Fatalf("full run: %s\n%s", res.Detail, res.Output)
	}
	res = runGoTest(dir, "", 1, 1, false, []string{"SKIP_BOUNDARY=1"}, "./...")
	if res.OK || res.Passed != 3 || res.Skipped != 1 || res.Failed != 1 || !strings.Contains(res.Output, "no test passed") {
		t.Fatalf("skipped boundary: %s\n%s", res.Detail, res.Output)
	}
}

func TestShardListError(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "go.mod"), []byte("bad module\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	res := runGoTest(dir, "", 1, 1, false, nil, "./...")
	if res.OK || res.Failed != 1 || !strings.Contains(res.Detail, "go list ./...") {
		t.Fatalf("broken module: %s\n%s", res.Detail, res.Output)
	}
}
