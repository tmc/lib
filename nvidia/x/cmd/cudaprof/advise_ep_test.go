package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
)

func writeSyntheticEPRankCapture(t *testing.T, path string, dispatchDur, combineDur uint64) {
	t.Helper()
	var samples []*profile.Sample
	var locs []*profile.Location
	var funcs []*profile.Function
	addKernel := func(id uint64, name string, start, end uint64) {
		fn := &profile.Function{ID: id, Name: name}
		loc := &profile.Location{ID: id, Line: []profile.Line{{Function: fn}}}
		funcs = append(funcs, fn)
		locs = append(locs, loc)
		samples = append(samples, &profile.Sample{
			Location: []*profile.Location{loc},
			Value:    []int64{int64(end - start)},
			Label: map[string][]string{
				"subtype": {"kernel"},
				"kernel":  {name},
			},
			NumLabel: map[string][]int64{
				"stream": {7},
				"start":  {int64(start)},
				"end":    {int64(end)},
			},
		})
	}
	id := uint64(1)
	for step := uint64(0); step < 2; step++ {
		base := 1_000_000 + step*2_000_000
		addKernel(id, "_ZN7deep_ep12internode_ll8dispatchILi128ELi32EEEvPvPKvPKlPiii", base, base+dispatchDur)
		id++
		addKernel(id, "_ZN7deep_ep12internode_ll7combineILi128ELi32EEEvPvPKvPKfi", base+800_000, base+800_000+combineDur)
		id++
	}
	cap := &cudaprof.Capture{
		Profile: &profile.Profile{
			SampleType: []*profile.ValueType{{Type: "kernel_time", Unit: "nanoseconds"}},
			Sample:     samples,
			Location:   locs,
			Function:   funcs,
		},
		Code: cudaprof.CodeFiles{
			Source: "kernels.cu",
			PTX:    "kernels.ptx",
			CUBIN:  "kernels.cubin",
			SASS:   "kernels.sass",
		},
		Files: map[string][]byte{
			"kernels.cu":    []byte("// synthetic EP capture\n"),
			"kernels.ptx":   []byte("// PTX\n"),
			"kernels.cubin": []byte("CUBIN_MOCK"),
			"kernels.sass":  []byte(".section .text.ep\n/*0000*/ EXIT;\n"),
		},
	}
	f, err := os.Create(path)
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
}

func TestAdviseCLI_EPDistribution(t *testing.T) {
	tmpDir := t.TempDir()
	r0 := filepath.Join(tmpDir, "rank0.pprof")
	r1 := filepath.Join(tmpDir, "rank1.pprof")
	writeSyntheticEPRankCapture(t, r0, 100_000, 100_000)
	writeSyntheticEPRankCapture(t, r1, 400_000, 400_000)

	distPath := filepath.Join(tmpDir, "ep_dist.json")
	distJSON := `{
		"num_ranks": 2,
		"experts_per_rank": 2,
		"hidden_bytes_per_token": 14336,
		"steps": [
			{"step": 0, "tokens_per_expert": [40, 40, 60, 260]},
			{"step": 1, "tokens_per_expert": [40, 40, 60, 260]}
		]
	}`
	if err := os.WriteFile(distPath, []byte(distJSON), 0o644); err != nil {
		t.Fatal(err)
	}

	// JSON output.
	outJSON := captureStdout(t, func() error {
		return runAdviseCommand([]string{"--format=json", "-align=clock", "-ep-distribution", distPath, r0, r1})
	})
	var report advise.Report
	if err := json.NewDecoder(strings.NewReader(outJSON)).Decode(&report); err != nil {
		t.Fatalf("decode advise json: %v\n%s", err, outJSON)
	}
	if report.Ranks == nil || report.Ranks.EP == nil {
		t.Fatalf("expected Ranks.EP in JSON report")
	}
	if report.Ranks.EP.BusiestRank != "rank1" || report.Ranks.EP.HottestExpertID != 3 {
		t.Errorf("EP busiest=%q expert=%d, want rank1, 3", report.Ranks.EP.BusiestRank, report.Ranks.EP.HottestExpertID)
	}

	// Markdown output.
	outMD := captureStdout(t, func() error {
		return runAdviseCommand([]string{"-align=clock", "-ep-distribution=" + distPath, r0, r1})
	})
	for _, want := range []string{"Expert-parallel dispatch/combine", "rank1", "expert 3", "EPLB"} {
		if !strings.Contains(outMD, want) {
			t.Errorf("markdown missing %q:\n%s", want, outMD)
		}
	}

	// Single capture without -per-process should reject -ep-distribution.
	if err := runAdviseCommand([]string{"-ep-distribution", distPath, r0}); err == nil {
		t.Error("expected error when using -ep-distribution with single capture")
	}

	// .pt file should return clear error.
	ptPath := filepath.Join(tmpDir, "dist.pt")
	if err := os.WriteFile(ptPath, []byte("PK\x03\x04"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := runAdviseCommand([]string{"-align=clock", "-ep-distribution", ptPath, r0, r1}); err == nil || !strings.Contains(err.Error(), "JSON") {
		t.Errorf("expected clear JSON export error for .pt file, got: %v", err)
	}
}
