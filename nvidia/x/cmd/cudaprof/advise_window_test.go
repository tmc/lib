package main

import (
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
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
		if !found || !strings.Contains(report.EvidenceGuidance, "scoped to window-dispatched kernels") {
			t.Fatalf("report=%+v", report)
		}
	}
}

func TestAdviseBaselineWindow(t *testing.T) {
	base := writeDecodeCapture(t, nil)
	target := writeDecodeCapture(t, func(row map[string]any) bool {
		if row["name"] == "compile_probe" && row["start"] == json.Number("2000") {
			row["end"] = 2750
		}
		if row["name"] == "attn" && row["start"] == json.Number("5100") {
			row["end"] = 5450
		}
		return true
	})
	for _, tt := range []struct {
		name      string
		args      []string
		phase     int
		start     int64
		kernel    string
		kernelGap int64
		exclude   string
	}{
		// A duration cut excludes activities at the first timestamp.
		{"zero warmup", []string{"-phase=0", "-warmup-ms=0"}, 0, 2000, "compile_probe", 250, ""},
		{"marker warmup", []string{"-phase=0", "-warmup-until=^attn$"}, 0, 5100, "attn", 50, "compile_probe"},
		{"explicit phase", []string{"-phase=1"}, 1, 9900, "attn", 0, "compile_probe"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			args := append([]string{"--format=json", "-base", base}, tt.args...)
			out := captureStdout(t, func() error { return runAdviseCommand(append(args, target)) })
			var got struct {
				Base      Comparison    `json:"base"`
				Items     []advise.Item `json:"items"`
				SpanNanos int64         `json:"span_nanos"`
			}
			if err := json.Unmarshal([]byte(out), &got); err != nil {
				t.Fatal(err)
			}
			for _, side := range []*CompareSide{got.Base.Base, got.Base.Target} {
				if side == nil || side.PhaseIndex != tt.phase || side.StartTimestamp != tt.start {
					t.Fatalf("comparison side = %+v, want phase %d starting at %d", side, tt.phase, tt.start)
				}
			}
			if got.SpanNanos != got.Base.Target.WindowNanos {
				t.Fatalf("advice span %d, comparison span %d", got.SpanNanos, got.Base.Target.WindowNanos)
			}
			i := slices.IndexFunc(got.Items, func(item advise.Item) bool {
				return item.Rule == "window-kernel" && item.Location.Kernel == tt.kernel
			})
			if i < 0 || got.Items[i].Gap == nil || got.Items[i].Gap.TermDeltaNanos != tt.kernelGap {
				t.Fatalf("advice lacks %q with kernel delta %d: %+v", tt.kernel, tt.kernelGap, got.Items)
			}
			if tt.exclude != "" && slices.ContainsFunc(got.Items, func(item advise.Item) bool {
				return item.Location.Kernel == tt.exclude
			}) {
				t.Fatalf("advice includes out-of-window kernel %q", tt.exclude)
			}
		})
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

func TestAdviseWindowCodeSize(t *testing.T) {
	j := newCaseJournal()
	j.moduleNode("startup", 7, 5, 1, 11, 1000*us, 20*us)
	j.moduleNode("decode_large", 7, 6, 2, 12, 2000*us, 20*us)
	j.moduleNode("decode_equal", 7, 6, 2, 13, 2020*us, 20*us)
	j.nvtx("decode", 2000*us, 2040*us)
	cap := j.capture(completeStatus())
	cap.Files["m7.cubin"] = cubinSections(121,
		section{".text.startup", 8192},
		section{".text.decode_large", 4096},
		section{".text.decode_equal", 1024},
	)
	cap.Modules = []cudaprof.Module{{ID: "m7", DriverID: 7, Code: cudaprof.CodeFiles{CUBIN: "m7.cubin"}}}
	path := writeCaseCapture(t, t.TempDir(), "code.pprof", cap)
	out := captureStdout(t, func() error {
		return runAdviseCommand([]string{"--format=json", "-window", "nvtx:decode", "-code-size-bytes", "1024", path})
	})
	var report advise.Report
	if err := json.Unmarshal([]byte(out), &report); err != nil {
		t.Fatal(err)
	}
	count := 0
	for _, item := range report.Items {
		if item.Rule != "code-size" {
			continue
		}
		count++
		if item.Location.Kernel != "decode_large" || item.DeviceTimeNanos != 20*us ||
			!strings.Contains(item.Finding, "4096 bytes of ELF text") {
			t.Errorf("unexpected code-size finding: %+v", item)
		}
	}
	if count != 1 {
		t.Errorf("got %d code-size findings, want 1", count)
	}
}

func TestAdviseWindowCodeSizeModuleIdentity(t *testing.T) {
	j := newCaseJournal()
	j.moduleNode("decode", 7, 5, 1, 11, 1000*us, 20*us)
	j.moduleNode("decode", 8, 6, 2, 12, 2000*us, 40*us)
	j.nvtx("both", 1000*us, 2040*us)
	j.nvtx("retained", 1000*us, 1020*us)
	j.nvtx("unretained", 2000*us, 2040*us)
	cap := j.capture(completeStatus())
	cap.Files["m7.cubin"] = cubinSections(121, section{".text.decode", 4096})
	cap.Code.CUBIN = "m7.cubin"
	cap.Modules = []cudaprof.Module{{ID: "m7", DriverID: 7, Code: cap.Code}}
	for _, tt := range []struct {
		window string
		timed  int64
		code   int64
	}{
		{window: "both", timed: 60 * us},
		{window: "retained", timed: 20 * us, code: 20 * us},
		{window: "unretained", timed: 40 * us},
	} {
		t.Run(tt.window, func(t *testing.T) {
			opts, err := parseAdviseArgs([]string{"-window", "nvtx:" + tt.window, "-code-size-bytes", "1024", "capture.pprof"})
			if err != nil {
				t.Fatal(err)
			}
			report, err := analyzeAdviseWindow(cap, opts)
			if err != nil {
				t.Fatal(err)
			}
			var timed, code int64
			for _, item := range report.Items {
				if item.Location.Kernel != "decode" {
					continue
				}
				switch item.Rule {
				case "window-kernel":
					timed += item.DeviceTimeNanos
				case "code-size":
					code += item.DeviceTimeNanos
				}
			}
			if timed != tt.timed || code != tt.code {
				t.Errorf("decode timing = %d ns, code-size attribution = %d ns; want %d ns and %d ns", timed, code, tt.timed, tt.code)
			}
		})
	}
}

func TestAdviseCodeSizeDefault(t *testing.T) {
	for _, tc := range []struct {
		name, arch string
		sm         uint32
		limit      []string
		want       string
	}{
		{name: "gb20b", arch: "GB20B", sm: 121, want: "131072-byte screening threshold"},
		{name: "blackwell image", sm: 121, want: "131072-byte screening threshold"},
		{name: "hopper", arch: "sm_90a", sm: 90, want: "65536-byte screening threshold"},
		{name: "unknown", arch: "sm_77", sm: 77},
		{name: "disabled", arch: "sm_121a", sm: 121, limit: []string{"-code-size-bytes", "0"}},
		{name: "overridden", arch: "sm_121a", sm: 121, limit: []string{"-code-size-bytes", "140000"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			j := newCaseJournal()
			j.moduleNode("target", 7, 6, 2, 12, 2000*us, 20*us)
			j.nvtx("decode", 2000*us, 2020*us)
			cap := j.capture(completeStatus())
			if tc.arch != "" {
				cap.SystemInfo = &cudaprof.SystemInfo{SMArch: tc.arch}
			}
			cap.Files["m7.cubin"] = cubinSections(tc.sm, section{".text.target", 132096})
			cap.Modules = []cudaprof.Module{{ID: "m7", DriverID: 7, Code: cudaprof.CodeFiles{CUBIN: "m7.cubin"}}}
			path := writeCaseCapture(t, t.TempDir(), "code.pprof", cap)
			out := captureStdout(t, func() error {
				args := []string{"--format=json", "-window", "nvtx:decode"}
				args = append(args, tc.limit...)
				return runAdviseCommand(append(args, path))
			})
			var report advise.Report
			if err := json.Unmarshal([]byte(out), &report); err != nil {
				t.Fatal(err)
			}
			var found string
			for _, item := range report.Items {
				if item.Rule == "code-size" {
					if found != "" || item.Location.Kernel != "target" || item.DeviceTimeNanos != 20*us {
						t.Fatalf("unexpected finding %+v", item)
					}
					found = item.Finding
				}
			}
			if tc.want == "" && found != "" || tc.want != "" && !strings.Contains(found, tc.want) {
				t.Fatalf("finding %q, want %q", found, tc.want)
			}
		})
	}
}

func TestAdviseWindowScopedCodeAndFeatures(t *testing.T) {
	j := newCaseJournal()
	// Out-of-window kernel (in nvtx:prologue)
	j.moduleNode("out_of_window_gemm", 7, 5, 1, 11, 1000*us, 800*us)
	j.nvtx("prologue", 1000*us, 1800*us)
	// In-window kernel (in nvtx:decode)
	j.moduleNode("in_window_tile", 7, 6, 2, 12, 2000*us, 600*us)
	j.nvtx("decode", 2000*us, 2600*us)

	cap := j.capture(completeStatus())
	cap.SystemInfo = &cudaprof.SystemInfo{SMArch: "sm_103", SMCount: 160}

	var b strings.Builder
	b.WriteString("\t.target sm_103\n")
	for _, name := range []string{"out_of_window_gemm", "in_window_tile"} {
		b.WriteString(".text." + name + ":\n")
		pc := 0
		for range 16 {
			b.WriteString(fmt.Sprintf("        /*%04x*/                   LDG.E.128 R0, [R2] ;\n", pc))
			pc += 16
		}
		for range 12 {
			b.WriteString(fmt.Sprintf("        /*%04x*/                   STS.128 [R4], R0 ;\n", pc))
			pc += 16
		}
		for range 32 {
			b.WriteString(fmt.Sprintf("        /*%04x*/                   FFMA R6, R0, R1, R6 ;\n", pc))
			pc += 16
		}
		b.WriteString(fmt.Sprintf("        /*%04x*/                   EXIT ;\n", pc))
	}
	cap.Files["kernel.sass"] = []byte(b.String())
	cap.Code.SASS = "kernel.sass"

	opts, err := parseAdviseArgs([]string{"-window", "nvtx:decode", "capture.pprof"})
	if err != nil {
		t.Fatal(err)
	}
	report, err := analyzeAdviseWindow(cap, opts)
	if err != nil {
		t.Fatal(err)
	}

	var sawInWindowFeature, sawOutOfWindow bool
	checkItem := func(it advise.Item) {
		if it.Location.Kernel == "out_of_window_gemm" {
			sawOutOfWindow = true
		}
		if it.Location.Kernel == "in_window_tile" && (it.Rule == "arch-features-unused" || it.Rule == "no-tma-utmaldg") {
			sawInWindowFeature = true
		}
	}
	for _, it := range report.Items {
		checkItem(it)
		for _, p := range it.Patterns {
			checkItem(p)
		}
	}
	if !sawInWindowFeature {
		t.Fatalf("expected SASS/feature finding for in_window_tile under -window; items=%+v", report.Items)
	}
	if sawOutOfWindow {
		t.Fatalf("out_of_window_gemm leaked into -window advise report; items=%+v", report.Items)
	}
}
