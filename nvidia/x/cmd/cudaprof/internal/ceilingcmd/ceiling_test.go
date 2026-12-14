// Copyright 2026 The Authors. All rights reserved.

package ceilingcmd

import (
	"bytes"
	"encoding/json"
	"github.com/tmc/lib/nvidia/x/isa/devicetable"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/diag/obsmodel"
)

func gb10Device(t *testing.T) string {
	t.Helper()
	a, ok := devicetable.Lookup("sm_121")
	if !ok || a.Probe == nil {
		t.Fatal("missing GB10 probe")
	}
	return a.Probe.Device
}

func TestRunRooflineTableSVGAndHTML(t *testing.T) {
	dir := t.TempDir()
	inPath := filepath.Join(dir, "phases.json")
	svgPath := filepath.Join(dir, "roofline.svg")
	htmlPath := filepath.Join(dir, "roofline.html")

	inp := RooflineInput{
		Title:  "GB10 Test Step",
		WallMs: 12188.5,
		Phases: []obsmodel.PhaseSpec{
			{
				Name:       "lm_head+ce",
				Precision:  obsmodel.BF16Tensor,
				FLOPs:      206.571e12,
				MinBytes:   7.90e9,
				AlgBytes:   814.82e9,
				MeasuredMs: 5144.0,
				RefMs:      5729.4,
			},
			{
				Name:       "attn_bwd",
				Precision:  obsmodel.BF16Tensor,
				FLOPs:      209.157e12,
				MinBytes:   25.97e9,
				MeasuredMs: 3791.9,
				RefMs:      2545.8,
			},
		},
		RefArms: []RefArmInput{
			{
				Name: "PyTorch",
				Phases: []obsmodel.PhaseSpec{
					{Name: "lm_head+ce", Precision: obsmodel.BF16Tensor, FLOPs: 206.571e12, MinBytes: 7.90e9, AlgBytes: 814.82e9, MeasuredMs: 5729.4},
					{Name: "attn_bwd", Precision: obsmodel.BF16Tensor, FLOPs: 209.157e12, MinBytes: 25.97e9, MeasuredMs: 2545.8},
				},
			},
		},
	}
	b, err := json.Marshal(inp)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(inPath, b, 0o644); err != nil {
		t.Fatal(err)
	}

	var out bytes.Buffer
	if err := runRoofline(inPath, "", gb10Device(t), obsmodel.BF16Tensor, svgPath, htmlPath, false, &out); err != nil {
		t.Fatalf("runRoofline: %v", err)
	}
	table := out.String()
	for _, want := range []string{"lm_head+ce", "attn_bwd", "103.1x", "RESIDUAL(wall-sum)", "TOTAL_STEP"} {
		if !strings.Contains(table, want) {
			t.Errorf("table missing %q:\n%s", want, table)
		}
	}
	if _, err := os.Stat(svgPath); err != nil {
		t.Fatalf("svg not written: %v", err)
	}
	if _, err := os.Stat(htmlPath); err != nil {
		t.Fatalf("html not written: %v", err)
	}
}
