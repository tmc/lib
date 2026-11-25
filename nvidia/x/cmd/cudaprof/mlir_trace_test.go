package main

import (
	"bytes"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/internal/cudaview"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func TestMLIRUpgradeDiff(t *testing.T) {
	fixture := filepath.Join("..", "..", "..", "internal", "cudaview", "testdata", "mlir")
	dir := t.TempDir()
	write := func(side string) (*cudaprof.Capture, string) {
		t.Helper()
		cap := &cudaprof.Capture{
			Profile:         &profile.Profile{SampleType: []*profile.ValueType{{Type: "samples", Unit: "count"}}},
			CodeUnavailable: map[string]string{"source": "synthetic MLIR fixture", "cubin": "synthetic SASS fixture"},
			Files:           make(map[string][]byte),
			Code:            cudaprof.CodeFiles{TileIR: "fa4.mlir", PTX: "fa4.ptx", SASS: side + ".sass"},
		}
		for _, file := range []string{"fa4.mlir", "fa4.ptx", side + ".sass"} {
			b, err := os.ReadFile(filepath.Join(fixture, file))
			if err != nil {
				t.Fatal(err)
			}
			cap.Files[file] = b
		}
		f, err := os.Create(filepath.Join(dir, side+".pprof"))
		if err != nil {
			t.Fatal(err)
		}
		if err := cudaprof.Write(f, cap); err != nil {
			f.Close()
			t.Fatal(err)
		}
		if err := f.Close(); err != nil {
			t.Fatal(err)
		}
		return cap, f.Name()
	}
	_, base := write("before")
	cap, target := write("after")
	view, err := buildSinglePipelineViewData(cap, "after", "fa4")
	if err != nil {
		t.Fatal(err)
	}
	if len(view.Tiers) != 4 || len(view.KernelTiers["fa4"]) != 4 {
		t.Fatalf("MLIR pipeline has %d tiers or missing kernel", len(view.Tiers))
	}
	diff, err := buildDiffViewData(base, target, "fa4", cudaprof.Limits{})
	if err != nil {
		t.Fatal(err)
	}
	if diff.Summary.NewSpillSites != 2 {
		t.Errorf("new spill count %d, want 2", diff.Summary.NewSpillSites)
	}
	for _, row := range diff.ActiveRows {
		if !row.NewSpill {
			continue
		}
		trace := row.Candidate.SpillTrace
		if trace == nil || len(trace.Origins) != 1 || trace.SASSLine == 0 || !slices.Equal(trace.PTXLines, []int{7}) {
			t.Fatalf("missing trace for %s: %+v", row.Candidate.Opcode, trace)
		}
		origin := trace.Origins[0]
		if origin.RawLine != 3 || origin.CleanLine != 3 || origin.Source[0].Line != 42 || !strings.Contains(origin.Operation, "cute.load_tile") {
			t.Errorf("wrong origin: %+v", origin)
		}
	}
	var page bytes.Buffer
	if err := cudaview.RenderDiff(&page, diff); err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{`"new_spill":true`, `"ptx_lines":[7]`, "next-spill", "cute.load_tile"} {
		if !strings.Contains(page.String(), want) {
			t.Errorf("diff export missing %q", want)
		}
	}
}
