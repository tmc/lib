package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/internal/cudaview"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func writeMLIRFixture(t *testing.T, fixture, dir, side string) (*cudaprof.Capture, string) {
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

func TestMLIRUpgradeDiff(t *testing.T) {
	fixture := filepath.Join("..", "..", "..", "internal", "cudaview", "testdata", "mlir")
	dir := t.TempDir()
	_, base := writeMLIRFixture(t, fixture, dir, "before")
	cap, target := writeMLIRFixture(t, fixture, dir, "after")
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

func TestMLIRExplorerMultiKernel(t *testing.T) {
	fixture := filepath.Join("..", "..", "..", "internal", "cudaview", "testdata", "mlir", "upgrade")
	dir := t.TempDir()
	_, base := writeMLIRFixture(t, fixture, dir, "before")
	cap, target := writeMLIRFixture(t, fixture, dir, "after")
	view, err := buildSinglePipelineViewData(cap, "after", "fa4_fwd")
	if err != nil {
		t.Fatal(err)
	}
	for _, kernel := range []string{"fa4_fwd", "fa4_bwd_epilogue"} {
		tiers := view.KernelTiers[kernel]
		if len(tiers) != 4 {
			t.Fatalf("%s tiers = %d", kernel, len(tiers))
		}
		for _, tier := range tiers {
			if len(tier.Lines) == 0 {
				t.Errorf("%s has empty %s", kernel, tier.Name)
			}
			for _, line := range tier.Lines {
				if line.Kernel != "" && line.Kernel != kernel {
					t.Errorf("%s includes %s in %s", kernel, line.Kernel, tier.Name)
				}
			}
		}
	}
	diff, err := buildDiffViewData(base, target, "fa4_fwd", cudaprof.Limits{})
	if err != nil {
		t.Fatal(err)
	}
	if len(diff.AddedSpills) != 1 || diff.KernelSummaries["fa4_bwd_epilogue"].NewSpillSites != 0 {
		t.Fatalf("added spills = %+v", diff.AddedSpills)
	}
	add := diff.AddedSpills[0]
	if add.Kernel != "fa4_fwd" || add.SourceLine != 118 || add.RawMLIRLine != 7 || add.CleanMLIRLine != 7 ||
		!strings.Contains(add.MLIROp, "cute_nvgpu.mma") || add.Before.STL != 1 || add.After.STL != 2 || add.After.LDL != 1 ||
		add.Added.STL != 1 || add.Added.LDL != 1 || !slices.Equal(add.Added.PTXLines, []int{12}) ||
		!slices.Equal(add.Added.SASSOffsets, []string{"0020", "0030"}) {
		t.Fatalf("spill summary = %+v", add)
	}
	var buf bytes.Buffer
	if err := runDiff(&buf, []string{"--json", base, target}); err != nil {
		t.Fatal(err)
	}
	var result struct {
		AddedSpills []cudaview.SpillDelta `json:"added_spills"`
	}
	if err := json.Unmarshal(buf.Bytes(), &result); err != nil || len(result.AddedSpills) != 1 {
		t.Fatalf("JSON diff %s, %v", buf.String(), err)
	}
	buf.Reset()
	if err := runDiff(&buf, []string{"--json", "--kernel=fa4_bwd_epilogue", base, target}); err != nil {
		t.Fatal(err)
	}
	if strings.TrimSpace(buf.String()) != `{"added_spills":[]}` {
		t.Fatalf("clean kernel JSON %s", buf.String())
	}
}
