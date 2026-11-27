package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudaview"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/limiter"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/stallmap"
)

func TestViewStallmapFlags(t *testing.T) {
	dir := t.TempDir()
	fixture := filepath.Join("..", "..", "..", "internal", "cudaview", "testdata", "mlir")
	_, capture := writeMLIRFixture(t, fixture, dir, "before")
	stalls, verdict := writeViewStallmapSidecars(t, dir, "before", limiter.Latency, "long_scoreboard", 60)
	for _, tc := range []struct {
		name string
		args []string
	}{
		{"capture", []string{capture}},
		{"standalone", []string{
			filepath.Join(fixture, "fa4.mlir"),
			filepath.Join(fixture, "fa4.ptx"),
			filepath.Join(fixture, "before.sass"),
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			out := filepath.Join(dir, tc.name+".html")
			args := append(tc.args, "-stallmap", stalls, "-limiter", verdict, "-html", out)
			if err := runViewCommand(args); err != nil {
				t.Fatal(err)
			}
			page, err := os.ReadFile(out)
			if err != nil {
				t.Fatal(err)
			}
			for _, want := range []string{"Limiter verdict", "long_scoreboard", "reduce-bytes", "mlir-raw", "60.00% of 100 kernel PC samples"} {
				if !bytes.Contains(page, []byte(want)) {
					t.Errorf("pipeline HTML missing %q", want)
				}
			}
		})
	}
	bad := filepath.Join(dir, "wrong.json")
	writeViewJSON(t, bad, stallmap.Map{Schema: "cudaprof-stallmap/v2"})
	if err := runViewCommand([]string{capture, "-stallmap", bad, "-html", filepath.Join(dir, "wrong.html")}); err == nil || !strings.Contains(err.Error(), "unsupported schema") || !strings.Contains(err.Error(), bad) {
		t.Fatalf("unknown schema error = %v", err)
	}
}

func TestViewStallmapChoosesRetainedModule(t *testing.T) {
	fixture := filepath.Join("..", "..", "..", "internal", "cudaview", "testdata", "mlir")
	dir := t.TempDir()
	cap, _ := writeMLIRFixture(t, fixture, dir, "before")
	cap.Modules = []cudaprof.Module{
		{ID: "unrelated-image", Code: cap.Code, ImageSHA256: strings.Repeat("a", 64)},
		{ID: "sampled-image", Code: cap.Code, ImageSHA256: strings.Repeat("b", 64)},
	}
	data, err := buildPipelineViewData(cap, "two modules", "")
	if err != nil {
		t.Fatal(err)
	}

	stalls, verdict := writeViewStallmapSidecars(t, dir, "matching", limiter.Barrier, "barrier", 10)
	prof, _, err := readViewProfile(viewProfilePaths{stallmap: stalls})
	if err != nil {
		t.Fatal(err)
	}
	prof.CubinSHA256 = cap.Modules[1].ImageSHA256
	writeViewJSON(t, stalls, prof)
	if err := attachViewProfile(data, cap, viewProfilePaths{stallmap: stalls, limiter: verdict}); err != nil {
		t.Fatal(err)
	}
	if data.Modules[0].ID != "sampled-image" || data.Modules[0].Data != data ||
		data.Modules[1].ID != "unrelated-image" || data.Modules[1].Data.Limiter != nil ||
		data.ActiveKernel != "fa4" || data.Limiter == nil {
		t.Fatalf("profile incorrectly bound to modules: %+v", data.Modules)
	}
}

func TestDiffStallmapFlags(t *testing.T) {
	dir := t.TempDir()
	fixture := filepath.Join("..", "..", "..", "internal", "cudaview", "testdata", "mlir")
	_, base := writeMLIRFixture(t, fixture, dir, "before")
	_, target := writeMLIRFixture(t, fixture, dir, "after")
	baseStalls, baseVerdict := writeViewStallmapSidecars(t, dir, "before", limiter.Latency, "long_scoreboard", 60)
	targetStalls, targetVerdict := writeViewStallmapSidecars(t, dir, "after", limiter.Barrier, "barrier", 10)
	args := []string{base, target, "-base-stallmap", baseStalls, "-base-limiter=" + baseVerdict, "-stallmap", targetStalls, "-limiter=" + targetVerdict}
	var output bytes.Buffer
	out := filepath.Join(dir, "diff.html")
	if err := runDiff(&output, append(args, "-html="+out)); err != nil {
		t.Fatal(err)
	}
	page, err := os.ReadFile(out)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Contains(page, []byte("Limiter verdict")) || !bytes.Contains(page, []byte("long_scoreboard")) || !bytes.Contains(page, []byte("barrier")) {
		t.Fatalf("missing limiter banner or shift")
	}

	output.Reset()
	if err := runDiff(&output, append(args, "-json")); err != nil {
		t.Fatal(err)
	}
	var data cudaview.DiffViewData
	if err := json.Unmarshal(output.Bytes(), &data); err != nil {
		t.Fatal(err)
	}
	if c := data.LimiterComparison; c == nil || !c.LimiterChanged || c.Base != limiter.Latency || c.Candidate != limiter.Barrier {
		t.Fatalf("limiter comparison = %+v", c)
	}
	if row := data.KernelRows["fa4"][0]; !row.StallDeltaKnown || row.StallDelta != -50 {
		t.Fatalf("first SASS row = %+v, want -50 pp", row)
	}
	for _, language := range []string{"ptx", "mlir-raw", "mlir-clean"} {
		found := false
		for _, tier := range data.SpillContext {
			if tier.Language != language {
				continue
			}
			for _, line := range tier.Lines {
				if line.StallDelta != nil && *line.StallDelta == -50 {
					found = true
				}
			}
		}
		if !found {
			t.Errorf("%s lacks -50 pp delta", language)
		}
	}

	output.Reset()
	if err := runDiff(&output, []string{base, target, "-stallmap", targetStalls, "-json"}); err != nil {
		t.Fatal(err)
	}
	if bytes.Contains(output.Bytes(), []byte(`"stall_delta_known":true`)) {
		t.Fatal("one-sided stallmap claimed an A/B delta")
	}
}

func TestDiffStallmapRelativePCAndDigest(t *testing.T) {
	d, err := sass.Parse(strings.NewReader("Function : k\n/*0100*/ LDG.E R0, [R2];\n/*0110*/ EXIT;\n"))
	if err != nil {
		t.Fatal(err)
	}
	cap := &cudaprof.Capture{
		Code:  cudaprof.CodeFiles{CUBIN: "kernel.cubin"},
		Files: map[string][]byte{"kernel.cubin": []byte("retained image identity")},
	}
	m := &stallmap.Map{
		Kernel: "k", CubinSHA256: fmt.Sprintf("%x", sha256.Sum256(cap.Files[cap.Code.CUBIN])),
		TotalSamples: 100,
		PCs: []stallmap.PC{{Offset: 0x10, Opcode: "EXIT", Samples: 100,
			Stalls: map[string]uint64{"drain": 10, "selected": 90}}},
	}
	stalls, err := externalDiffStalls(cap, d, m)
	if err != nil {
		t.Fatal(err)
	}
	info, total := stalls.lookup("k", 0x110)
	if info == nil || info.totalStalls != 10 || total != 100 {
		t.Fatalf("relative PC binding = %+v with %d total; want 10 of 100 samples", info, total)
	}
	for _, tc := range []struct {
		name string
		edit func(*stallmap.Map)
		want string
	}{
		{"wrong opcode", func(m *stallmap.Map) { m.PCs[0].Opcode = "LDG.E" }, "opcode"},
		{"wrong image", func(m *stallmap.Map) { m.CubinSHA256 = strings.Repeat("0", 64) }, "CUBIN digest"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			copy := *m
			copy.PCs = append([]stallmap.PC(nil), m.PCs...)
			tc.edit(&copy)
			if _, err := externalDiffStalls(cap, d, &copy); err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error = %v, want %q", err, tc.want)
			}
		})
	}
}

func writeViewStallmapSidecars(t *testing.T, dir, name string, kind limiter.Limiter, reason string, count uint64) (stalls, verdict string) {
	t.Helper()
	stalls = filepath.Join(dir, name+"-stalls.json")
	verdict = filepath.Join(dir, name+"-limiter.json")
	writeViewJSON(t, stalls, stallmap.Map{
		Schema:       stallmap.Schema,
		Kernel:       "fa4",
		TotalSamples: 100,
		PCs: []stallmap.PC{{
			Offset: 0, Opcode: "LDG.E", Samples: 100,
			Stalls: map[string]uint64{reason: count, "selected": 100 - count},
		}},
	})
	writeViewJSON(t, verdict, limiter.Verdict{
		Kernel: "fa4", Limiter: kind, Confidence: 0.75,
		Actions: []limiter.Action{{ID: "reduce-bytes", Relieves: kind, Text: "Reduce bytes."}},
	})
	return stalls, verdict
}

func writeViewJSON(t *testing.T, path string, data any) {
	t.Helper()
	body, err := json.Marshal(data)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, body, 0600); err != nil {
		t.Fatal(err)
	}
}
