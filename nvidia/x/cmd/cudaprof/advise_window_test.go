package main

import (
	"strings"
	"testing"
)

func TestAdviseWindow(t *testing.T) {
	for _, tt := range []struct {
		args   []string
		kernel string
	}{
		{[]string{"-window", "nvtx:load", "capture.pprof"}, "compile_probe"},
		{[]string{"-phase", "0", "-warmup-until", "attn", "capture.pprof"}, "attn"},
	} {
		opts, err := parseAdviseArgs(tt.args)
		if err != nil {
			t.Fatal(err)
		}
		report, err := analyzeAdviseWindow(decodeCapture(t, nil), opts)
		if err != nil {
			t.Fatal(err)
		}
		found := false
		for _, item := range report.Items {
			if item.Rule == "window-kernel" && item.Location.Kernel == tt.kernel {
				found = true
			}
			if opts.window.spec != "" && item.Rule == "window-kernel" && item.Location.Kernel != "compile_probe" {
				t.Fatalf("found out-of-window kernel: %+v", item.Location)
			}
			if opts.warmup != nil && item.Location.Kernel == "compile_probe" {
				t.Fatal("prologue kernel leaked into warmup report")
			}
		}
		if !found || !strings.Contains(report.EvidenceGuidance, "Whole-capture profile and code audits are omitted") {
			t.Fatalf("report=%+v", report)
		}
	}
}
