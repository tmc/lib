package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"regexp"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

// decodeCapture is the golden multi-window capture of testdata/kernels:
// decode.records.jsonl holds its activity payloads, one per line, and
// decode.status.json its status.
//
// NVTX range "load" [1000,5000] holds two compile_probe launches and a
// memcpy; "warmup" [5000,6000] holds a slow first attn, an mlp, and a kernel
// that crosses its end. "decode" occurs four times, [b,b+900] for b = 10000,
// 11000, 12000, 13000, and each occurrence holds one replay of graph 5 (attn
// [b+10,b+10+d], mlp [b+30,b+60], mlp [b+100,b+120]) then argmax [b+500,b+505]
// and, in the first three steps only, sampler [b+600,b+610]. d is 40, 42, 44
// and 400. The profiler ranges are [900,6100) and [9900,14100).
func decodeCapture(t *testing.T, mutate func(payload map[string]any) bool) *cudaprof.Capture {
	t.Helper()
	f, err := os.Open(filepath.Join("testdata", "kernels", "decode.records.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	b := newJournalBuilder()
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		var payload map[string]any
		dec := json.NewDecoder(bytes.NewReader(sc.Bytes()))
		dec.UseNumber()
		if err := dec.Decode(&payload); err != nil {
			t.Fatal(err)
		}
		if mutate != nil && !mutate(payload) {
			continue
		}
		b.append(wire.KindActivity, payload)
	}
	if err := sc.Err(); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(filepath.Join("testdata", "kernels", "decode.status.json"))
	if err != nil {
		t.Fatal(err)
	}
	var status map[string]any
	if err := json.Unmarshal(data, &status); err != nil {
		t.Fatal(err)
	}
	prov, err := json.Marshal(map[string]string{"device": "synthetic", "arch": "sm_121", "compute_capability": "12.1"})
	if err != nil {
		t.Fatal(err)
	}
	return testCapture(map[string][]byte{"capture.journal": b.finalize(), "capture-provenance.json": prov}, status)
}

func windowOpts(spec string) compareOptions {
	return compareOptions{phase: -1, allowUnresolved: true, window: &windowRequest{spec: spec}}
}

// row is the exact statistics of one kernel.
type row struct {
	kernel                                       string
	launches                                     int
	summed, mean, median, min, max               int64
	launchesPerStep, nanosPerStep                float64
	whole                                        bool
	regs, static, dynamic, threads, blocks, note string
}

func rowsOf(r *KernelReport) []row {
	var rows []row
	for _, k := range r.Kernels {
		x := row{kernel: k.Kernel, launches: k.Launches, summed: k.SummedNanos, mean: k.MeanNanos, median: k.MedianNanos, min: k.MinNanos, max: k.MaxNanos,
			regs: k.Resources.RegistersPerThread.String(), static: k.Resources.StaticSharedBytes.String(), dynamic: k.Resources.DynamicSharedBytes.String(),
			threads: k.Resources.ThreadsPerBlock.String(), blocks: k.Resources.blocksCell(), note: k.Resources.BlocksPerSMUnknown}
		if p := k.PerStep; p != nil {
			x.launchesPerStep, x.nanosPerStep, x.whole = p.Launches, p.SumNanos, p.Whole
		}
		rows = append(rows, x)
	}
	return rows
}

const noImage = "the shared memory an SM is charged is in the module image, which the capture does not hold"

// TestKernelWindows checks the exact statistics of the golden capture's
// windows, every number worked out by hand from decodeCapture's comment.
func TestKernelWindows(t *testing.T) {
	cap := decodeCapture(t, nil)
	all := regexp.MustCompile("")
	tests := []struct {
		name    string
		opts    compareOptions
		kopts   kernelOptions
		nanos   int64
		steps   int
		rows    []row
		graphs  []cudaprof.KernelStatGraph
		notes   []string
		wantErr string
	}{
		{
			// The claim: with no window, the load and warmup kernels are in
			// the totals, and attn's mean and maximum are the warmup's.
			name: "whole capture", opts: compareOptions{phase: 1, allowUnresolved: true},
			nanos: 4200,
			rows: []row{
				{kernel: "attn", launches: 4, summed: 526, mean: 131, median: 42, min: 40, max: 400, regs: "40", static: "0", dynamic: "0", threads: "256", blocks: "6"},
				{kernel: "mlp", launches: 8, summed: 200, mean: 25, median: 20, min: 20, max: 30, regs: "32", static: "64", dynamic: "0", threads: "128", blocks: "unknown", note: noImage},
				{kernel: "sampler", launches: 3, summed: 30, mean: 10, median: 10, min: 10, max: 10, regs: "unknown", static: "unknown", dynamic: "unknown", threads: "unknown", blocks: "unknown", note: "threads per block unknown"},
				{kernel: "argmax", launches: 4, summed: 20, mean: 5, median: 5, min: 5, max: 5, regs: "unknown", static: "unknown", dynamic: "unknown", threads: "unknown", blocks: "unknown", note: "threads per block unknown"},
			},
		},
		{
			name: "nvtx decode per step", opts: windowOpts("decode"), kopts: kernelOptions{perStep: "nvtx:decode"},
			nanos: 3600, steps: 4,
			rows: []row{
				{kernel: "attn", launches: 4, summed: 526, mean: 131, median: 42, min: 40, max: 400, launchesPerStep: 1, nanosPerStep: 131.5, whole: true, regs: "40", static: "0", dynamic: "0", threads: "256", blocks: "6"},
				{kernel: "mlp", launches: 8, summed: 200, mean: 25, median: 20, min: 20, max: 30, launchesPerStep: 2, nanosPerStep: 50, whole: true, regs: "32", static: "64", dynamic: "0", threads: "128", blocks: "unknown", note: noImage},
				{kernel: "sampler", launches: 3, summed: 30, mean: 10, median: 10, min: 10, max: 10, launchesPerStep: 0.75, nanosPerStep: 7.5, regs: "unknown", static: "unknown", dynamic: "unknown", threads: "unknown", blocks: "unknown", note: "threads per block unknown"},
				{kernel: "argmax", launches: 4, summed: 20, mean: 5, median: 5, min: 5, max: 5, launchesPerStep: 1, nanosPerStep: 5, whole: true, regs: "unknown", static: "unknown", dynamic: "unknown", threads: "unknown", blocks: "unknown", note: "threads per block unknown"},
			},
			// Replays 0 to 2: span 110, sum d+50 = 90, 92, 94, busy 70.
			// Replay 3: span 400, sum 450, busy 400. The sum is under the
			// span where the device idles between nodes and over it where
			// they overlap.
			graphs: []cudaprof.KernelStatGraph{{Journal: "capture.journal", GraphID: 5, Replays: 4, Resolved: 4, Nodes: 12, SpanSumNanos: 730, SpanMedianNanos: 110, ResolvedSpanSumNanos: 730, KernelSumNanos: 726, KernelSumMedianNanos: 92, KernelBusyNanos: 610, KernelOverlapNanos: 116, IdleNanos: 120}},
			notes: []string{
				"6 device record(s) lie outside the selected window",
				"1 kernel(s), marked *, have a launch count that is not a multiple of the 4 steps",
				"the most launched kernel, mlp (8 launches), ranks 2 of 4 by summed time",
			},
		},
		{
			name: "one occurrence", opts: windowOpts("nvtx:decode#3"), kopts: kernelOptions{perStep: "replays"},
			nanos: 900, steps: 1,
			rows: []row{
				{kernel: "attn", launches: 1, summed: 400, mean: 400, median: 400, min: 400, max: 400, launchesPerStep: 1, nanosPerStep: 400, whole: true, regs: "40", static: "0", dynamic: "0", threads: "256", blocks: "6"},
				{kernel: "mlp", launches: 2, summed: 50, mean: 25, median: 20, min: 20, max: 30, launchesPerStep: 2, nanosPerStep: 50, whole: true, regs: "32", static: "64", dynamic: "0", threads: "128", blocks: "unknown", note: noImage},
				{kernel: "argmax", launches: 1, summed: 5, mean: 5, median: 5, min: 5, max: 5, launchesPerStep: 1, nanosPerStep: 5, whole: true, regs: "unknown", static: "unknown", dynamic: "unknown", threads: "unknown", blocks: "unknown", note: "threads per block unknown"},
			},
			graphs: []cudaprof.KernelStatGraph{{Journal: "capture.journal", GraphID: 5, Replays: 1, Resolved: 1, Nodes: 3, SpanSumNanos: 400, SpanMedianNanos: 400, ResolvedSpanSumNanos: 400, KernelSumNanos: 450, KernelSumMedianNanos: 450, KernelBusyNanos: 400, KernelOverlapNanos: 50}},
		},
		{
			// The warmup's slow attn is in the warmup window and nowhere
			// else; the kernel that crosses the window's end is in none.
			name: "nvtx warmup", opts: windowOpts("warmup"),
			nanos: 1000,
			rows: []row{
				{kernel: "attn", launches: 1, summed: 300, mean: 300, median: 300, min: 300, max: 300, regs: "40", static: "0", dynamic: "0", threads: "256", blocks: "6"},
				{kernel: "mlp", launches: 1, summed: 50, mean: 50, median: 50, min: 50, max: 50, regs: "32", static: "64", dynamic: "0", threads: "128", blocks: "unknown", note: noImage},
			},
			notes: []string{"1 device record(s) cross a window edge"},
		},
		{
			name: "named profiler range", opts: compareOptions{phase: -1, allowUnresolved: true, window: &windowRequest{spec: "startup", names: []string{"startup", "serve"}}}, kopts: kernelOptions{sort: "launches"},
			nanos: 5200,
			rows: []row{
				{kernel: "compile_probe", launches: 2, summed: 800, mean: 400, median: 300, min: 300, max: 500, regs: "unknown", static: "unknown", dynamic: "unknown", threads: "unknown", blocks: "unknown", note: "threads per block unknown"},
				{kernel: "attn", launches: 1, summed: 300, mean: 300, median: 300, min: 300, max: 300, regs: "40", static: "0", dynamic: "0", threads: "256", blocks: "6"},
				{kernel: "mlp", launches: 1, summed: 50, mean: 50, median: 50, min: 50, max: 50, regs: "32", static: "64", dynamic: "0", threads: "128", blocks: "unknown", note: noImage},
				{kernel: "late", launches: 1, summed: 20, mean: 20, median: 20, min: 20, max: 20, regs: "unknown", static: "unknown", dynamic: "unknown", threads: "unknown", blocks: "unknown", note: "threads per block unknown"},
			},
		},
		{
			name: "supplied count", opts: windowOpts("phase1"), kopts: kernelOptions{perStep: "8"},
			nanos: 4200, steps: 8,
			rows: []row{
				{kernel: "attn", launches: 4, summed: 526, mean: 131, median: 42, min: 40, max: 400, launchesPerStep: 0.5, nanosPerStep: 65.75, regs: "40", static: "0", dynamic: "0", threads: "256", blocks: "6"},
				{kernel: "mlp", launches: 8, summed: 200, mean: 25, median: 20, min: 20, max: 30, launchesPerStep: 1, nanosPerStep: 25, whole: true, regs: "32", static: "64", dynamic: "0", threads: "128", blocks: "unknown", note: noImage},
				{kernel: "sampler", launches: 3, summed: 30, mean: 10, median: 10, min: 10, max: 10, launchesPerStep: 0.375, nanosPerStep: 3.75, regs: "unknown", static: "unknown", dynamic: "unknown", threads: "unknown", blocks: "unknown", note: "threads per block unknown"},
				{kernel: "argmax", launches: 4, summed: 20, mean: 5, median: 5, min: 5, max: 5, launchesPerStep: 0.5, nanosPerStep: 2.5, regs: "unknown", static: "unknown", dynamic: "unknown", threads: "unknown", blocks: "unknown", note: "threads per block unknown"},
			},
			graphs: []cudaprof.KernelStatGraph{{Journal: "capture.journal", GraphID: 5, Replays: 4, Resolved: 4, Nodes: 12, SpanSumNanos: 730, SpanMedianNanos: 110, ResolvedSpanSumNanos: 730, KernelSumNanos: 726, KernelSumMedianNanos: 92, KernelBusyNanos: 610, KernelOverlapNanos: 116, IdleNanos: 120}},
		},
		{name: "marker kernel steps", opts: windowOpts("decode"), kopts: kernelOptions{perStep: "kernel:^argmax$"}, nanos: 3600, steps: 4},
		{name: "replay steps by graph", opts: windowOpts("decode"), kopts: kernelOptions{perStep: "replays:5"}, nanos: 3600, steps: 4},
		{name: "no such window", opts: windowOpts("prefill"), wantErr: `no window matches "prefill"; the capture has profiler:phase0 (1), nvtx:load (1), nvtx:warmup (1), profiler:phase1 (1), nvtx:decode (4)`},
		{name: "no such step", opts: windowOpts("decode"), kopts: kernelOptions{perStep: "nvtx:token"}, wantErr: "the window holds no such step"},
		{name: "no such graph", opts: windowOpts("decode"), kopts: kernelOptions{perStep: "replays:6"}, wantErr: "the window holds no such step"},
		{name: "zero steps", opts: windowOpts("decode"), kopts: kernelOptions{perStep: "0"}, wantErr: "must be positive"},
		{name: "bad steps", opts: windowOpts("decode"), kopts: kernelOptions{perStep: "tokens"}, wantErr: "want a count"},
		{name: "window and phase", opts: compareOptions{phase: 0, window: &windowRequest{spec: "decode"}}, wantErr: "-window is exclusive with -phase"},
		{name: "window and warmup", opts: compareOptions{phase: -1, warmup: &gapOptions{warmupMS: 1}, window: &windowRequest{spec: "decode"}}, wantErr: "-window is exclusive"},
		{name: "too many names", opts: compareOptions{phase: -1, window: &windowRequest{spec: "a", names: []string{"a", "b", "c"}}}, wantErr: "3 window names for 2 profiler ranges"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r, err := kernelReport(cap, all, tt.opts, tt.kopts)
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("error = %v, want one containing %q", err, tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if r.Side.WindowNanos != tt.nanos {
				t.Errorf("window = %d ns, want %d", r.Side.WindowNanos, tt.nanos)
			}
			if got := 0; r.Steps != nil {
				got = r.Steps.Steps
				if got != tt.steps {
					t.Errorf("steps = %d, want %d", got, tt.steps)
				}
			} else if tt.steps != 0 {
				t.Errorf("no steps, want %d", tt.steps)
			}
			if tt.rows != nil {
				got := rowsOf(r)
				if len(got) != len(tt.rows) {
					t.Fatalf("rows =\n%+v\nwant\n%+v", got, tt.rows)
				}
				for i := range got {
					if got[i] != tt.rows[i] {
						t.Errorf("row %d =\n%+v\nwant\n%+v", i, got[i], tt.rows[i])
					}
				}
			}
			if tt.graphs != nil && !reflect.DeepEqual(r.Graphs, tt.graphs) {
				t.Errorf("graphs =\n%+v\nwant\n%+v", r.Graphs, tt.graphs)
			}
			for _, want := range tt.notes {
				if !strings.Contains(strings.Join(r.Coverage, "\n"), want) {
					t.Errorf("coverage lacks %q:\n%s", want, strings.Join(r.Coverage, "\n"))
				}
			}
		})
	}
}

// TestKernelWindowsSupplied checks windows supplied by a controller, and that
// they are refused when the capture's clocks are not unified.
func TestKernelWindowsSupplied(t *testing.T) {
	wf := windowFlags{spec: "steady", file: filepath.Join("testdata", "kernels", "decode.windows.txt")}
	req, err := wf.request(true)
	if err != nil {
		t.Fatal(err)
	}
	cap := decodeCapture(t, nil)
	r, err := kernelReport(cap, regexp.MustCompile("^attn$"), compareOptions{phase: -1, allowUnresolved: true, window: req}, kernelOptions{perStep: "nvtx:decode"})
	if err != nil {
		t.Fatal(err)
	}
	// Steps 1 to 3: attn ran for 42, 44 and 400 ns.
	want := row{kernel: "attn", launches: 3, summed: 486, mean: 162, median: 44, min: 42, max: 400, launchesPerStep: 1, nanosPerStep: 162, whole: true, regs: "40", static: "0", dynamic: "0", threads: "256", blocks: "6"}
	if got := rowsOf(r); len(got) != 1 || got[0] != want {
		t.Errorf("rows =\n%+v\nwant\n%+v", got, want)
	}
	if r.Side.WindowNanos != 2900 || r.Steps.Steps != 3 {
		t.Errorf("window %d ns, %d steps, want 2900 and 3", r.Side.WindowNanos, r.Steps.Steps)
	}

	wf.spec = "step"
	if req, err = wf.request(true); err != nil {
		t.Fatal(err)
	}
	r, err = kernelReport(cap, regexp.MustCompile("^attn$"), compareOptions{phase: -1, allowUnresolved: true, window: req}, kernelOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if n := len(r.Side.Selection.Windows); n != 4 || r.Side.WindowNanos != 3600 || r.Kernels[0].Launches != 4 {
		t.Errorf("step: %d windows, %d ns, %d attn launches, want 4, 3600, 4", n, r.Side.WindowNanos, r.Kernels[0].Launches)
	}

	// The same file against a capture whose clocks are not unified.
	data := cap.Files["capture-status.json"]
	cap.Files["capture-status.json"] = bytes.Replace(data, []byte(`"clocks_unified":true`), []byte(`"clocks_unified":false`), 1)
	if bytes.Equal(data, cap.Files["capture-status.json"]) {
		t.Fatal("status holds no clocks_unified to clear")
	}
	if _, err := kernelReport(cap, regexp.MustCompile(""), compareOptions{phase: -1, window: req}, kernelOptions{}); err == nil || !strings.Contains(err.Error(), "clocks_unified") {
		t.Errorf("clocks not unified: error = %v, want a clocks_unified refusal", err)
	}

	for _, tt := range []struct {
		flags windowFlags
		want  string
	}{
		{windowFlags{names: "a,b"}, "select one with -window"},
		{windowFlags{spec: "a", file: filepath.Join("testdata", "kernels", "absent.txt")}, "-window-file"},
	} {
		if _, err := tt.flags.request(true); err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("request(%+v) error = %v, want one containing %q", tt.flags, err, tt.want)
		}
	}
	if req, err := (&windowFlags{}).request(true); req != nil || err != nil {
		t.Errorf("no flags: request = %v, %v, want nil, nil", req, err)
	}
}

// TestKernelWindowEnvelopes checks that a replay known only by its envelope
// is reported as a coverage gap: a span, no kernels.
func TestKernelWindowEnvelopes(t *testing.T) {
	// Graph trace mode graph: each replay's node kernels become one
	// graph_trace record spanning them.
	seen := make(map[string]bool)
	cap := decodeCapture(t, func(p map[string]any) bool {
		if p["subtype"] != "kernel" || p["graph_id"] == nil {
			return true
		}
		corr := p["correlation"].(json.Number).String()
		if seen[corr] {
			return false
		}
		seen[corr] = true
		start, _ := p["start"].(json.Number).Int64()
		for k := range p {
			delete(p, k)
		}
		// The envelope runs from the replay's first node, b+10, for 500 ns.
		p["kind"], p["subtype"], p["valid"], p["graph_id"], p["start"], p["end"] = "activity", "graph_trace", true, 5, start, start+500
		return true
	})
	r, err := kernelReport(cap, regexp.MustCompile(""), windowOpts("decode"), kernelOptions{perStep: "replays"})
	if err != nil {
		t.Fatal(err)
	}
	want := []cudaprof.KernelStatGraph{{Journal: "capture.journal", GraphID: 5, Replays: 4, SpanSumNanos: 2000, SpanMedianNanos: 500}}
	if !reflect.DeepEqual(r.Graphs, want) {
		t.Errorf("graphs = %+v, want %+v", r.Graphs, want)
	}
	if r.Steps.Steps != 4 {
		t.Errorf("steps = %d, want 4 replays", r.Steps.Steps)
	}
	for _, k := range r.Kernels {
		if k.Kernel == "attn" || k.Kernel == "mlp" {
			t.Errorf("kernel %s is listed, but its replays are envelopes", k.Kernel)
		}
	}
	// One occurrence of the window holds one envelope, not the capture's four.
	one, err := kernelReport(cap, regexp.MustCompile(""), windowOpts("decode#0"), kernelOptions{perStep: "replays"})
	if err != nil {
		t.Fatal(err)
	}
	if len(one.Graphs) != 1 || one.Graphs[0].Replays != 1 || one.Steps.Steps != 1 {
		t.Errorf("decode#0: graphs = %+v, steps = %d, want one replay", one.Graphs, one.Steps.Steps)
	}
	// The envelopes cover [b+10,b+510), of which argmax resolves 5 ns.
	const note = "4 graph replay(s) covering 1980 ns are known only by their envelope"
	coverage := strings.Join(r.Coverage, "\n")
	for _, want := range []string{note, "--graph-trace=node"} {
		if !strings.Contains(coverage, want) {
			t.Errorf("coverage lacks %q:\n%s", want, coverage)
		}
	}
}

// TestKernelWindowsGolden checks the text, ledger and JSON output of kernels
// on the golden capture, and the window listing. Run with -update to rewrite
// the golden files.
func TestKernelWindowsGolden(t *testing.T) {
	cap := decodeCapture(t, nil)
	r, err := kernelReport(cap, regexp.MustCompile(""), windowOpts("decode"), kernelOptions{perStep: "nvtx:decode"})
	if err != nil {
		t.Fatal(err)
	}
	r.Capture, r.CaptureSHA256 = "decode.pprof", strings.Repeat("c", 64)
	r.Validity, r.Cudaprof = Validity{}, buildStamp{}
	var text, ledger, list bytes.Buffer
	if err := r.write(&text); err != nil {
		t.Fatal(err)
	}
	if err := r.writeLedger(&ledger); err != nil {
		t.Fatal(err)
	}
	js, err := json.MarshalIndent(r, "", "\t")
	if err != nil {
		t.Fatal(err)
	}
	l, err := listWindows(cap, compareOptions{window: &windowRequest{names: []string{"startup", "serve"}}})
	if err != nil {
		t.Fatal(err)
	}
	l.Capture = "decode.pprof"
	if err := l.write(&list); err != nil {
		t.Fatal(err)
	}
	wantNames := []cudaprof.Name{
		{Name: "startup", Source: cudaprof.Profiler, Count: 1, Nanos: 5200, First: 900},
		{Name: "load", Source: cudaprof.NVTX, Count: 1, Nanos: 4000, First: 1000},
		{Name: "warmup", Source: cudaprof.NVTX, Count: 1, Nanos: 1000, First: 5000},
		{Name: "serve", Source: cudaprof.Profiler, Count: 1, Nanos: 4200, First: 9900},
		{Name: "decode", Source: cudaprof.NVTX, Count: 4, Nanos: 3600, First: 10000},
	}
	if !reflect.DeepEqual(l.Windows, wantNames) {
		t.Errorf("windows =\n%+v\nwant\n%+v", l.Windows, wantNames)
	}
	dir := filepath.Join("testdata", "kernels")
	checkGolden(t, filepath.Join(dir, "decode-window.txt"), text.Bytes())
	checkGolden(t, filepath.Join(dir, "decode-window.ledger"), ledger.Bytes())
	checkGolden(t, filepath.Join(dir, "decode-window.json"), append(js, '\n'))
	checkGolden(t, filepath.Join(dir, "windows.txt"), list.Bytes())
}

// writeDecodeCapture writes the golden capture to a file and returns its path.
func writeDecodeCapture(t *testing.T, mutate func(map[string]any) bool) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "decode.pprof")
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := cudaprof.Write(f, decodeCapture(t, mutate)); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestKernelsCommandWindows(t *testing.T) {
	path := writeDecodeCapture(t, nil)
	sum, err := fileSHA256(path)
	if err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		name    string
		args    []string
		want    []string
		absent  []string
		wantErr string
	}{
		{"list", []string{"-windows", path}, []string{"4 3600 10000 nvtx:decode", "1 5200 900 profiler:phase0"}, nil, ""},
		{"list named", []string{"-windows", "-name-windows", "startup,serve", path}, []string{"profiler:startup", "profiler:serve"}, []string{"phase0"}, ""},
		{"window", []string{"-window", "decode", "-per-step", "nvtx:decode", path},
			[]string{"4 526 526 131 42 400 40 400 1 131.5 40 0+0 6", "steps: 4 (nvtx:decode)", "5 4 4 12 730 110 726 92 610"}, []string{"compile_probe", "late"}, ""},
		{"by launches", []string{"-window", "decode", "-sort", "launches", path}, []string{"order: launch count"}, nil, ""},
		{"ledger", []string{"-window", "decode", "-per-step", "4", "-ledger", "-grep", "^attn$", path},
			[]string{"cudaprof-ledger window=decode launches=4 sum_ns=526 exclusive_ns=526 mean_ns=131 median_ns=42 min_ns=40 max_ns=400 steps=4 launches_per_step=1 ns_per_step=131.5 regs=40 smem_static=0 smem_dynamic=0 threads=256 blocks_per_sm=6 code_bytes=unknown const_bytes=unknown reuse_median_bytes=unknown reuse_max_bytes=unknown capture_sha256=" + sum + " cudaprof_revision=unknown agent_revision=unknown module_sha256=unknown source_sha256=unknown kernel=\"attn\"",
				// The capture line keeps the window's totals whatever -grep keeps.
				"cudaprof-ledger-capture window=decode window_ns=3600 busy_ns=660 coverage=0.1833 kernel_exclusive_ns=660 kernel_launches=19 unresolved_ns=0 capture_sha256=" + sum},
			[]string{"mlp", "Validity"}, ""},
		{"json", []string{"-window", "decode", "-json", path}, []string{`"capture_sha256": "` + sum + `"`, `"min_ns": 40`, `"max_ns": 400`, `"device_span_sum_ns": 730`, `"kernel_sum_ns": 726`}, nil, ""},
		{"names without window", []string{"-name-windows", "a,b", path}, nil, nil, "select one with -window"},
		{"bad sort", []string{"-sort", "name", path}, nil, nil, "-sort is time or launches"},
		{"ledger and json", []string{"-ledger", "-json", path}, nil, nil, "exclusive"},
		{"window and phase", []string{"-window", "decode", "-phase", "1", path}, nil, nil, "-window is exclusive with -phase"},
		{"several phases", []string{path}, nil, nil, "capture has 2 phases"},
		{"absent census", []string{"-phase", "1", "-census", filepath.Join(t.TempDir(), "none"), path}, nil, nil, "-census"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var out bytes.Buffer
			err := runKernelsCommand(tt.args, &out)
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("error = %v, want one containing %q", err, tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			got := squash(out.String())
			for _, want := range tt.want {
				if !strings.Contains(got, squash(want)) {
					t.Errorf("output lacks %q:\n%s", want, out.String())
				}
			}
			for _, absent := range tt.absent {
				if strings.Contains(got, absent) {
					t.Errorf("output holds %q:\n%s", absent, out.String())
				}
			}
		})
	}
}

// TestCompareWindow reproduces the consumer's complaint and its remedy: a
// target that differs from the base only in its warmup compares as slower
// over the whole capture and as identical over the decode window.
func TestCompareWindow(t *testing.T) {
	base := decodeCapture(t, nil)
	target := decodeCapture(t, func(p map[string]any) bool {
		if p["name"] == "attn" && p["start"].(json.Number).String() == "5100" {
			p["end"] = 5480 // the warmup's attn runs 80 ns longer
		}
		return true
	})
	attn := func(c *Comparison) int64 {
		for _, op := range c.Ops {
			if op.Op == "attn" {
				return op.DeltaSummedNanos
			}
		}
		t.Fatal("no attn op")
		return 0
	}
	whole, err := compareCaptures(base, target, nil, nil, compareOptions{phase: 0})
	if err != nil {
		t.Fatal(err)
	}
	if got := attn(whole); got != 80 {
		t.Errorf("first profiler range: attn delta = %d, want 80", got)
	}
	for _, spec := range []string{"decode", "phase1"} {
		c, err := compareCaptures(base, target, nil, nil, compareOptions{phase: -1, window: &windowRequest{spec: spec}})
		if err != nil {
			t.Fatal(err)
		}
		if got := attn(c); got != 0 || c.term("window").Delta != 0 {
			t.Errorf("-window %s: attn delta = %d, window delta = %d, want 0 and 0", spec, got, c.term("window").Delta)
		}
		if c.Base.WindowNanos != map[string]int64{"decode": 3600, "phase1": 4200}[spec] {
			t.Errorf("-window %s: window = %d ns", spec, c.Base.WindowNanos)
		}
	}
	c, err := compareCaptures(base, target, nil, nil, compareOptions{phase: -1, window: &windowRequest{spec: "warmup"}})
	if err != nil {
		t.Fatal(err)
	}
	if got := attn(c); got != 80 {
		t.Errorf("-window warmup: attn delta = %d, want 80", got)
	}

	for _, tt := range []struct {
		args []string
		want string
	}{
		{[]string{"-window", "decode", "-window-file", "w.txt", "a.pprof", "b.pprof"}, "-window-file holds one capture's timestamps"},
		{[]string{"-name-windows", "a,b", "a.pprof", "b.pprof"}, "select one with -window"},
	} {
		if _, _, err := parseCompareArgs(tt.args, io.Discard); err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("parseCompareArgs(%v) error = %v, want one containing %q", tt.args, err, tt.want)
		}
	}
	opts, paths, err := parseCompareArgs([]string{"-window", "decode", "-name-windows", "startup,serve", "a.pprof", "b.pprof"}, io.Discard)
	if err != nil || len(paths) != 2 || opts.window == nil || opts.window.spec != "decode" || !reflect.DeepEqual(opts.window.names, []string{"startup", "serve"}) {
		t.Errorf("parseCompareArgs = %+v, %v, %v", opts.window, paths, err)
	}
}

func TestWindowMark(t *testing.T) {
	clock := uint64(1000)
	now := func() (uint64, bool) { clock += 500; return clock, true }
	path := filepath.Join(t.TempDir(), "windows.txt")
	for _, args := range [][]string{
		{"-o", path, "warmup", "start"},
		{"-o", path, "warmup", "stop"},
		{"-o", path, "decode", "start"},
		{"-o", path, "decode", "stop"},
	} {
		if err := runWindowMarkCommand(args, io.Discard, now); err != nil {
			t.Fatal(err)
		}
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if want := "warmup start 1500\nwarmup stop 2000\ndecode start 2500\ndecode stop 3000\n"; string(data) != want {
		t.Errorf("file = %q, want %q", data, want)
	}
	// What window-mark writes, -window-file reads.
	set, err := cudaprof.ParseWindow(bytes.NewReader(data))
	if err != nil {
		t.Fatal(err)
	}
	want := cudaprof.Set{{Name: "warmup", Source: cudaprof.Supplied, Start: 1500, End: 2000}, {Name: "decode", Source: cudaprof.Supplied, Start: 2500, End: 3000}}
	if !reflect.DeepEqual(set, want) {
		t.Errorf("Parse = %+v, want %+v", set, want)
	}
	var out bytes.Buffer
	if err := runWindowMarkCommand([]string{"x", "start"}, &out, now); err != nil || out.String() != "x start 3500\n" {
		t.Errorf("stdout = %q, %v", out.String(), err)
	}
	for _, tt := range []struct {
		args []string
		now  func() (uint64, bool)
		want string
	}{
		{[]string{"decode"}, now, "usage"},
		{[]string{"decode", "begin"}, now, "edge is start or stop"},
		{[]string{"two words", "start"}, now, "must be one word"},
		{[]string{"#x", "start"}, now, "must be one word"},
		{[]string{"x", "start"}, func() (uint64, bool) { return 0, false }, "no monotonic clock"},
		{[]string{"-o", filepath.Join(t.TempDir(), "no", "dir"), "x", "start"}, now, "window-mark:"},
	} {
		if err := runWindowMarkCommand(tt.args, io.Discard, tt.now); err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("window-mark %v: error = %v, want one containing %q", tt.args, err, tt.want)
		}
	}
}
