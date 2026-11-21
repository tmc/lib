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

func TestAdviseNamedWindowCaptureWarmup(t *testing.T) {
	cap := decodeCapture(t, nil)
	for _, tt := range []struct {
		name, window, until string
		span                int64
		err                 string
	}{
		{name: "clip first named range only", window: "nvtx:decode", until: "^argmax$", span: 3100},
		{name: "anchor outside named ranges", window: "nvtx:decode", until: "^compile_probe$", span: 3600},
		{name: "warmup supersedes selection", window: "nvtx:load", until: "^argmax$", err: "no occurrence remains"},
		{name: "no anchor", window: "nvtx:decode", until: "^absent$", err: "warmup"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			opts, err := parseAdviseArgs([]string{"-window", tt.window, "-warmup-until", tt.until, "capture.pprof"})
			if err != nil {
				t.Fatal(err)
			}
			report, err := analyzeAdviseWindow(cap, opts)
			if tt.err != "" {
				if err == nil || !strings.Contains(err.Error(), tt.err) {
					t.Fatalf("error = %v, want %q", err, tt.err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if report.CaptureWindows != 4 || report.SpanNanos != tt.span {
				t.Fatalf("selection = %d windows over %d ns, want 4 over %d ns", report.CaptureWindows, report.SpanNanos, tt.span)
			}
		})
	}
}
