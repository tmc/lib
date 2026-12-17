package tileir

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/ir/graph"
)

func TestSemanticLineInfoFallback(t *testing.T) {
	g, _ := memoryGraph(t)
	g.Outputs()[0].SourceLoc = graph.SourceLocation{File: "incomplete.go"}
	snap, err := g.Snapshot()
	if err != nil {
		t.Fatal(err)
	}
	for _, width := range []int64{1, 16} { // pointer bytecode and analysis AST
		r, err := LowerSemanticRegion(snap, LowerOptions{TileM: width, LineInfo: true})
		if err != nil {
			t.Fatal(err)
		}
		fn := r.Module.Functions[0]
		want := Location{File: "input.go", Line: 11, Column: 1, Scope: "build"}
		if fn.Loc != want {
			t.Fatalf("scope = %#v, want %#v", fn.Loc, want)
		}
		want.Scope = ""
		var located int
		for _, op := range fn.Operations {
			if op.LocRef != "" {
				t.Fatalf("unexpected symbolic location %q", op.LocRef)
			}
			if op.Loc != (Location{}) {
				if !strings.HasPrefix(op.OpCode, "cuda_tile.load_") || op.Loc != want {
					t.Fatalf("%s at %#v, want only the first input at %#v", op.OpCode, op.Loc, want)
				}
				located++
			}
		}
		if located != 1 {
			t.Errorf("found %d located operations, want 1", located)
		}
	}
}

func TestSemanticLineInfoAssembly(t *testing.T) {
	// Echo the durable flags seen by the subprocess and return a synthetic
	// metadata-only ELF. This exercises the command without a CUDA toolkit.
	dir := t.TempDir()
	bin := filepath.Join(dir, "bin")
	if err := os.Mkdir(bin, 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "elf"), syntheticMemoryELF(t, "singleton", 90), 0600); err != nil {
		t.Fatal(err)
	}
	const script = `#!/bin/sh
set -eu
for arg do
	case "$arg" in
	--remarks-output-file=*) ;;
	--*) echo "$arg" ;;
	esac
done
test "$3" = -o
/bin/cp "$CUDA_HOME/elf" "$4"
`
	path := filepath.Join(bin, "tileiras")
	if err := os.WriteFile(path, []byte(script), 0700); err != nil {
		t.Fatal(err)
	}
	t.Setenv("CUDA_HOME", dir)
	t.Setenv("PATH", bin)
	if got := findTileiras(""); got != path {
		t.Fatalf("selected %q, want %q", got, path)
	}

	g, snap := memoryGraph(t)
	for _, node := range g.Nodes() {
		node.SourceLoc = graph.SourceLocation{}
	}
	empty, err := g.Snapshot()
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name     string
		snap     *graph.Snapshot
		lineInfo bool
	}{
		{"default", snap, false},
		{"line info", snap, true},
		{"no coordinates", empty, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r, err := LowerSemanticMemory(tc.snap, LowerOptions{KernelName: "singleton", LineInfo: tc.lineInfo})
			if err != nil {
				t.Fatal(err)
			}
			if tc.snap == empty && r.Memory.BytecodeDigest() != memoryLowering(t).Memory.BytecodeDigest() {
				t.Error("absent coordinates changed the bytecode")
			}
			got, err := AssembleSemanticMemory(t.Context(), r, "sm_90")
			if err != nil {
				t.Fatal(err)
			}
			args := strings.Fields(got.Log)
			if slices.Contains(args, "--lineinfo") != tc.lineInfo || !slices.Equal(args, got.Artifact.CompilerOptions()) {
				t.Errorf("assembler saw %q, recorded %q, LineInfo=%v", args, got.Artifact.CompilerOptions(), tc.lineInfo)
			}
			r.Memory.lineInfo = !tc.lineInfo
			if r.Memory.Verify(r) == nil {
				t.Error("changed assembly options retained the binding")
			}
		})
	}
}
