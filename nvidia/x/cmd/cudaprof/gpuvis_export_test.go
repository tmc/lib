package main

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

func TestParseExportArgsGPUVis(t *testing.T) {
	tests := []struct {
		name        string
		args        []string
		wantFormat  string
		wantOut     string
		wantServing string
		wantErr     string
	}{
		{
			name:       "default perfetto",
			args:       []string{"run.pprof"},
			wantFormat: "perfetto",
			wantOut:    "run.pftrace",
		},
		{
			name:       "gpuvis format default output",
			args:       []string{"-format", "gpuvis", "run.pprof"},
			wantFormat: "gpuvis",
			wantOut:    "run.gpuvis.jsonl",
		},
		{
			name:        "gpuvis format with serving events and explicit out",
			args:        []string{"-format=gpuvis", "-serving-events=obs.jsonl", "-o", "merged.jsonl", "run.pprof"},
			wantFormat:  "gpuvis",
			wantOut:     "merged.jsonl",
			wantServing: "obs.jsonl",
		},
		{
			name:    "invalid format",
			args:    []string{"-format", "chrome", "run.pprof"},
			wantErr: "invalid export format",
		},
		{
			name:    "serving events without gpuvis format",
			args:    []string{"-serving-events", "obs.jsonl", "run.pprof"},
			wantErr: "-serving-events requires -format gpuvis",
		},
		{
			name:    "open with gpuvis format rejected",
			args:    []string{"-format", "gpuvis", "-open", "run.pprof"},
			wantErr: "-open is only supported with -format perfetto",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			opts, err := parseExportArgs(tc.args)
			if tc.wantErr != "" {
				if err == nil {
					t.Fatalf("expected error containing %q, got nil", tc.wantErr)
				}
				if !strings.Contains(err.Error(), tc.wantErr) {
					t.Fatalf("error = %q, want substring %q", err.Error(), tc.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("parseExportArgs(%v): %v", tc.args, err)
			}
			if opts.format != tc.wantFormat {
				t.Errorf("format = %q, want %q", opts.format, tc.wantFormat)
			}
			if opts.outPath != tc.wantOut {
				t.Errorf("outPath = %q, want %q", opts.outPath, tc.wantOut)
			}
			if opts.servingEventsPath != tc.wantServing {
				t.Errorf("servingEventsPath = %q, want %q", opts.servingEventsPath, tc.wantServing)
			}
		})
	}
}

func makeGPUVisTestCapture(t *testing.T, withNVML bool) *cudaprof.Capture {
	t.Helper()
	prov, err := json.Marshal(map[string]any{
		"device":             "NVIDIA GB10",
		"arch":               "sm_121a",
		"compute_capability": "12.1",
	})
	if err != nil {
		t.Fatalf("marshal provenance: %v", err)
	}
	files := map[string][]byte{
		"capture-provenance.json": prov,
	}
	if withNVML {
		sm1, sm2 := uint32(2385), uint32(2415)
		pw1, pw2 := uint32(126000), uint32(134200)
		tp1, tp2 := uint32(68), uint32(71)
		s1 := newGPUEdgeSample(100_000_000, 100_100_000, 100_200_000, 50_000, []gpuReading{{
			Index:           0,
			Name:            "NVIDIA GB10",
			SMClockMHz:      &sm1,
			PowerMilliwatts: &pw1,
			TemperatureC:    &tp1,
		}})
		s2 := newGPUEdgeSample(200_000_000, 200_100_000, 200_200_000, 50_000, []gpuReading{{
			Index:           0,
			Name:            "NVIDIA GB10",
			SMClockMHz:      &sm2,
			PowerMilliwatts: &pw2,
			TemperatureC:    &tp2,
		}})
		receipt := &capturePhaseReceipt{
			Edges: []capturePhaseEdge{
				{Sequence: 1, Timestamp: 100_000_000, Edge: "start", GPU: s1},
				{Sequence: 2, Timestamp: 200_000_000, Edge: "stop", GPU: s2},
			},
		}
		capability, _ := json.Marshal(phaseCapability{ClocksUnified: true})
		statusJSON, err := json.Marshal(struct {
			Status captureStatus `json:"status"`
		}{Status: captureStatus{captureResult: captureResult{Capability: capability, PhaseReceipt: receipt}}})
		if err != nil {
			t.Fatalf("marshal capture-status: %v", err)
		}
		files["capture-status.json"] = statusJSON
	}
	return &cudaprof.Capture{Files: files}
}

func parseNDJSONEvents(t *testing.T, data []byte) []map[string]any {
	t.Helper()
	var events []map[string]any
	sc := bufio.NewScanner(bytes.NewReader(data))
	sc.Buffer(make([]byte, 64*1024), 4<<20)
	for sc.Scan() {
		line := bytes.TrimSpace(sc.Bytes())
		if len(line) == 0 {
			continue
		}
		var obj map[string]any
		if err := json.Unmarshal(line, &obj); err != nil {
			t.Fatalf("invalid NDJSON line %q: %v", string(line), err)
		}
		events = append(events, obj)
	}
	if err := sc.Err(); err != nil {
		t.Fatalf("scan NDJSON: %v", err)
	}
	return events
}

func TestGPUVisExportCudaprofOnly(t *testing.T) {
	tests := []struct {
		name           string
		cap            *cudaprof.Capture
		decoded        timeline.Records
		wantSteps      int
		wantGPUTicks   int
		wantFirstMs    float64
		wantCUDAGraph  bool
		wantHasPowerW  bool
		wantHasPMUtil  bool
		wantCovGPU     bool
		wantEngineName string
	}{
		{
			name: "graph_trace replay envelopes and NVML telemetry",
			cap:  makeGPUVisTestCapture(t, true),
			decoded: timeline.Records{
				Graphs: []timeline.Activity{
					{Device: 0, Start: 100_000_000, End: 124_500_000, Subtype: "graph_trace", GraphID: 7},
					{Device: 0, Start: 150_000_000, End: 176_000_000, Subtype: "graph_trace", GraphID: 7},
				},
			},
			wantSteps:      2,
			wantGPUTicks:   2,
			wantFirstMs:    24.5,
			wantCUDAGraph:  true,
			wantHasPowerW:  true,
			wantCovGPU:     true,
			wantEngineName: "cudaprof",
		},
		{
			name: "kernel bursts and PM sampling without NVML",
			cap:  makeGPUVisTestCapture(t, false),
			decoded: timeline.Records{
				Activities: []timeline.Activity{
					{Device: 0, Start: 10_000_000, End: 12_000_000, Subtype: "kernel", Name: "gemm_a"},
					{Device: 0, Start: 12_200_000, End: 15_000_000, Subtype: "kernel", Name: "gemm_b"}, // coalesced (gap 0.2ms)
					{Device: 0, Start: 30_000_000, End: 35_000_000, Subtype: "kernel", Name: "attn"},   // separate burst
				},
				PMSamples: []timeline.PMSample{
					{
						Device: 0, Start: 11_000_000, End: 12_000_000,
						Metrics: map[string]float64{
							"sm__cycles_active.avg.pct_of_peak_sustained_elapsed": 88.5,
							"dram__throughput.avg.pct_of_peak_sustained_elapsed":  64.2,
						},
					},
				},
			},
			wantSteps:      2,
			wantGPUTicks:   1,
			wantFirstMs:    5.0,
			wantCUDAGraph:  false,
			wantHasPMUtil:  true,
			wantCovGPU:     true,
			wantEngineName: "cudaprof",
		},
		{
			name: "minimal capture without status or telemetry",
			cap:  nil,
			decoded: timeline.Records{
				Graphs: []timeline.Activity{
					{Device: 0, Start: 500_000_000, End: 512_000_000, Subtype: "graph_trace", GraphID: 1},
				},
			},
			wantSteps:      1,
			wantGPUTicks:   0,
			wantFirstMs:    12.0,
			wantCUDAGraph:  true,
			wantCovGPU:     false,
			wantEngineName: "cudaprof",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var buf bytes.Buffer
			stats, err := exportGPUVisNDJSON(&buf, tc.cap, tc.decoded, nil)
			if err != nil {
				t.Fatalf("exportGPUVisNDJSON: %v", err)
			}
			if stats.Steps != tc.wantSteps {
				t.Errorf("stats.Steps = %d, want %d", stats.Steps, tc.wantSteps)
			}
			if stats.GPUTicks != tc.wantGPUTicks {
				t.Errorf("stats.GPUTicks = %d, want %d", stats.GPUTicks, tc.wantGPUTicks)
			}

			events := parseNDJSONEvents(t, buf.Bytes())
			if len(events) < 2 {
				t.Fatalf("expected >= 2 NDJSON lines, got %d", len(events))
			}
			hello := events[0]
			if hello["type"] != "hello" {
				t.Fatalf("first event type = %v, want hello", hello["type"])
			}
			if hello["engine"] != tc.wantEngineName {
				t.Errorf("hello.engine = %v, want %q", hello["engine"], tc.wantEngineName)
			}
			if gpus, ok := hello["gpus"].(float64); !ok || gpus != 1 {
				t.Errorf("hello.gpus = %v, want 1", hello["gpus"])
			}
			cov, ok := hello["coverage"].(map[string]any)
			if !ok {
				t.Fatalf("hello missing nested coverage map: %v", hello)
			}
			if cov["requests"] != false || cov["kv"] != false || cov["spec"] != false || cov["moe"] != false {
				t.Errorf("hello.coverage has unexpected true flags for cudaprof-only: %v", cov)
			}
			if cov["steps"] != true {
				t.Errorf("hello.coverage.steps = %v, want true", cov["steps"])
			}
			if cov["gpu"] != tc.wantCovGPU {
				t.Errorf("hello.coverage.gpu = %v, want %v", cov["gpu"], tc.wantCovGPU)
			}
			if tc.cap != nil {
				cfg, ok := hello["config"].(map[string]any)
				if !ok || cfg["gpu"] != "NVIDIA GB10" || cfg["arch"] != "sm_121a" {
					t.Errorf("hello.config = %v, want gpu=NVIDIA GB10 arch=sm_121a", hello["config"])
				}
			}

			var steps, ticks int
			var firstStepMs float64
			var sawPowerW, sawPMUtil bool
			var prevT int64
			for i, ev := range events {
				if i > 0 {
					tNs := int64(ev["t_ns"].(float64))
					if tNs < prevT {
						t.Errorf("event %d out of chronological order: %d < %d", i, tNs, prevT)
					}
					prevT = tNs
				}
				switch ev["type"] {
				case "engine.step":
					steps++
					if _, flat := ev["elapsed_ms"]; flat {
						t.Errorf("engine.step must not emit flat elapsed_ms: %v", ev)
					}
					iterObj, ok := ev["iter"].(map[string]any)
					if !ok {
						t.Fatalf("engine.step missing nested iter: %v", ev)
					}
					if steps == 1 {
						firstStepMs = iterObj["elapsed_ms"].(float64)
						if cg, ok := iterObj["cuda_graph"].(bool); !ok || cg != tc.wantCUDAGraph {
							t.Errorf("iter.cuda_graph = %v, want %v", iterObj["cuda_graph"], tc.wantCUDAGraph)
						}
					}
					// Uncovered engine fields must be omitted, not 0.
					if _, hasRunning := ev["running"]; hasRunning {
						t.Errorf("cudaprof-only engine.step should omit uncovered running: %v", ev)
					}
				case "gpu.tick":
					ticks++
					if _, flat := ev["gpu_index"]; flat {
						t.Errorf("gpu.tick must not emit flat gpu_index: %v", ev)
					}
					if _, flat := ev["util"]; flat {
						t.Errorf("gpu.tick must not emit flat util: %v", ev)
					}
					gpus, ok := ev["gpus"].([]any)
					if !ok || len(gpus) == 0 {
						t.Fatalf("gpu.tick missing nested gpus[]: %v", ev)
					}
					g0, ok := gpus[0].(map[string]any)
					if !ok {
						t.Fatalf("gpu.tick gpus[0] not object: %v", gpus[0])
					}
					if _, hasI := g0["i"].(float64); !hasI {
						t.Errorf("gpu.tick gpus[0] missing numeric i: %v", g0)
					}
					if _, ok := g0["power_w"]; ok {
						sawPowerW = true
					}
					if _, ok := g0["util"]; ok {
						sawPMUtil = true
					}
				}
			}
			if steps != tc.wantSteps {
				t.Errorf("emitted engine.step = %d, want %d", steps, tc.wantSteps)
			}
			if ticks != tc.wantGPUTicks {
				t.Errorf("emitted gpu.tick = %d, want %d", ticks, tc.wantGPUTicks)
			}
			if math.Abs(firstStepMs-tc.wantFirstMs) > 0.001 {
				t.Errorf("first step iter.elapsed_ms = %.3f, want %.3f", firstStepMs, tc.wantFirstMs)
			}
			if tc.wantHasPowerW && !sawPowerW {
				t.Error("expected gpu.tick gpus[0] with power_w from NVML")
			}
			if tc.wantHasPMUtil && !sawPMUtil {
				t.Error("expected gpu.tick gpus[0] with util from PM sampling")
			}
		})
	}
}

func TestGPUVisExportMergedServingEvents(t *testing.T) {
	servingStream := strings.Join([]string{
		`{"v":0,"type":"hello","src":"collector","t_ns":1764000000000000000,"engine":"sglang","engine_version":"0.5.19","model":"Qwen/Qwen2.5-Coder-3B-Instruct","gpus":1,"gpu_ids":[0],"coverage":{"requests":true,"steps":true,"kv":true,"spec":false,"gpu":false,"moe":false},"config":{"max_total_tokens":32768,"page_size":1}}`,
		`{"v":0,"type":"req.arrive","t_ns":1764000000010000000,"src":"proxy","rid":"req-01","workload":"code-review","prompt_chars":12000}`,
		`{"v":0,"type":"req.admit","t_ns":1764000000015000000,"src":"proxy","rid":"req-01","inflight":1,"waiting":0}`,
		`{"v":0,"type":"engine.step","t_ns":1764000000080000000,"src":"sglang-tap","engine":"sglang","instance":"engine-0","running":1,"waiting":0,"kv_usage":0.125,"iter":{"i":1,"ctx_reqs":1,"ctx_tokens":1024,"gen_reqs":0,"gen_tokens":0,"elapsed_ms":0,"cuda_graph":true},"prefix":{"queries":4096,"hits":3072}}`,
		`{"v":0,"type":"kv.map","t_ns":1764000000095000000,"engine":"sglang","instance":"engine-0","capacity_tokens":32768,"bins":64,"bin_tokens":512,"tokens":{"own":1024,"reused":3072,"shared":0,"cached":0,"free":28672},"used_tokens":4096,"owned_tokens":4096,"tree":{"evictable":0,"protected":4096},"cells":{"own":"//8=","reused":"////"},"owners":[{"rid":"req-01","tokens":4096,"cached_tokens":3072,"shared_tokens":0,"cells":"Aw=="}]}`,
		`{"v":0,"type":"req.first_token","t_ns":1764000000100000000,"src":"proxy","rid":"req-01","ttft_ms":90.0}`,
		`{"v":0,"type":"req.done","t_ns":1764000000200000000,"src":"proxy","rid":"req-01","e2e_ms":190.0,"n_chunks":8,"finish_reason":"stop"}`,
	}, "\n")

	tests := []struct {
		name             string
		graphStart       int64
		graphEnd         int64
		pmStart          int64
		wantClockAligned bool
		wantAlignedSteps int
	}{
		{
			name:             "shared clock domain exact alignment",
			graphStart:       1764000000078000000,
			graphEnd:         1764000000103000000, // 25ms
			pmStart:          1764000000085000000,
			wantClockAligned: false,
			wantAlignedSteps: 1,
		},
		{
			name:             "distinct monotonic clock domain auto-rebased",
			graphStart:       1_000_000_000, // monotonic 1s -> shifted to 1764000000000000000
			graphEnd:         1_025_000_000, // 25ms
			pmStart:          1_010_000_000,
			wantClockAligned: true,
			wantAlignedSteps: 0, // shifted to t=0ms, serving step is at t=80ms (> 5ms tolerance) -> emitted alongside
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			cap := makeGPUVisTestCapture(t, false)
			decoded := timeline.Records{
				Graphs: []timeline.Activity{
					{Device: 0, Start: tc.graphStart, End: tc.graphEnd, Subtype: "graph_trace", GraphID: 3},
				},
				PMSamples: []timeline.PMSample{
					{
						Device: 0, Start: tc.pmStart, End: tc.pmStart + 1_000_000,
						Metrics: map[string]float64{"sm__cycles_active.avg.pct_of_peak_sustained_elapsed": 91.2},
					},
				},
			}

			var buf bytes.Buffer
			stats, err := exportGPUVisNDJSON(&buf, cap, decoded, strings.NewReader(servingStream))
			if err != nil {
				t.Fatalf("exportGPUVisNDJSON: %v", err)
			}
			if stats.ClockAligned != tc.wantClockAligned {
				t.Errorf("ClockAligned = %v, want %v", stats.ClockAligned, tc.wantClockAligned)
			}
			if stats.AlignedSteps != tc.wantAlignedSteps {
				t.Errorf("AlignedSteps = %d, want %d", stats.AlignedSteps, tc.wantAlignedSteps)
			}

			events := parseNDJSONEvents(t, buf.Bytes())
			// Verify hello merged serving metadata/coverage with cudaprof GPU/arch and coverage.gpu=true.
			hello := events[0]
			if hello["engine"] != "sglang" || hello["engine_version"] != "0.5.19" || hello["model"] != "Qwen/Qwen2.5-Coder-3B-Instruct" {
				t.Errorf("hello lost serving metadata: %v", hello)
			}
			cfg, _ := hello["config"].(map[string]any)
			if cfg["gpu"] != "NVIDIA GB10" || cfg["arch"] != "sm_121a" || cfg["max_total_tokens"] != float64(32768) {
				t.Errorf("hello.config merge mismatch: %v", cfg)
			}
			cov, _ := hello["coverage"].(map[string]any)
			if cov["requests"] != true || cov["steps"] != true || cov["kv"] != true || cov["gpu"] != true || cov["spec"] != false || cov["moe"] != false {
				t.Errorf("hello.coverage merge mismatch: %v", cov)
			}

			var sawKVMap, sawPrefixHit, sawGPUTick, sawClockNote bool
			var alignedElapsedMs float64
			for _, ev := range events {
				switch ev["type"] {
				case "kv.map":
					sawKVMap = true
					toks, ok := ev["tokens"].(map[string]any)
					if !ok {
						t.Fatalf("kv.map missing nested tokens: %v", ev)
					}
					sum := int(toks["own"].(float64) + toks["reused"].(float64) + toks["shared"].(float64) + toks["cached"].(float64) + toks["free"].(float64))
					capToks := int(ev["capacity_tokens"].(float64))
					if sum != capToks {
						t.Errorf("kv.map conservation broken: %d != %d", sum, capToks)
					}
					if cells, ok := ev["cells"].(map[string]any); !ok || cells["own"] == "" {
						t.Errorf("kv.map cells lost during merge: %v", ev["cells"])
					}
					if owners, ok := ev["owners"].([]any); !ok || len(owners) != 1 {
						t.Errorf("kv.map owners lost during merge: %v", ev["owners"])
					}
				case "engine.step":
					if pfx, ok := ev["prefix"].(map[string]any); ok && pfx["queries"] == float64(4096) && pfx["hits"] == float64(3072) {
						sawPrefixHit = true
						iterObj := ev["iter"].(map[string]any)
						alignedElapsedMs = iterObj["elapsed_ms"].(float64)
					}
				case "gpu.tick":
					gpus, ok := ev["gpus"].([]any)
					if !ok || len(gpus) == 0 {
						t.Errorf("gpu.tick missing nested gpus[]: %v", ev)
					}
					sawGPUTick = true
				case "advisor.note":
					if ev["id"] == "cudaprof-clock-alignment" {
						sawClockNote = true
					}
				}
			}
			if !sawKVMap {
				t.Error("merged output missing kv.map event")
			}
			if !sawPrefixHit {
				t.Error("merged output missing nested prefix.queries/hits on engine.step")
			}
			if !sawGPUTick {
				t.Error("merged output missing gpu.tick from cudaprof PM sample")
			}
			if tc.wantAlignedSteps == 1 && math.Abs(alignedElapsedMs-25.0) > 0.01 {
				t.Errorf("aligned engine.step iter.elapsed_ms = %.3f, want 25.0 populated from graph_trace", alignedElapsedMs)
			}
			if tc.wantClockAligned != sawClockNote {
				t.Errorf("sawClockNote = %v, want %v", sawClockNote, tc.wantClockAligned)
			}
		})
	}
}

func TestGPUVisExportErrorHandling(t *testing.T) {
	t.Run("malformed serving events returns wrapped error", func(t *testing.T) {
		var buf bytes.Buffer
		decoded := timeline.Records{
			Graphs: []timeline.Activity{{Device: 0, Start: 1000, End: 2000, Subtype: "graph_trace"}},
		}
		_, err := exportGPUVisNDJSON(&buf, nil, decoded, strings.NewReader("{not-valid-json\n"))
		if err == nil || !strings.Contains(err.Error(), "line 1") {
			t.Fatalf("error = %v, want wrapped line 1 parse error", err)
		}
	})

	t.Run("empty capture and no serving events returns error", func(t *testing.T) {
		var buf bytes.Buffer
		if _, err := exportGPUVisNDJSON(&buf, nil, timeline.Records{}, nil); err == nil {
			t.Fatal("expected error for empty capture and no serving events")
		}
	})

	t.Run("missing serving events file returns wrapped error", func(t *testing.T) {
		dir := t.TempDir()
		capPath := writeGPUVisTestCaptureFile(t, dir)
		outPath := filepath.Join(dir, "out.jsonl")
		err := runExportCommand([]string{
			"-format", "gpuvis",
			"-serving-events", filepath.Join(dir, "does-not-exist.jsonl"),
			"-o", outPath,
			capPath,
		})
		if err == nil || !strings.Contains(err.Error(), "read serving events") {
			t.Fatalf("error = %v, want wrapped read serving events error", err)
		}
	})
}

// TestGPUVisExportRoundTripSchemaCompatibility runs the full CLI command
// `cudaprof export -format gpuvis -serving-events ...` on a capture with
// graph_trace replays + PM samples + real-schema inference-observe NDJSON.
func TestGPUVisExportRoundTripSchemaCompatibility(t *testing.T) {
	dir := t.TempDir()
	capPath := writeGPUVisTestCaptureFile(t, dir)
	servingPath := filepath.Join(dir, "collector.jsonl")
	outPath := filepath.Join(dir, "merged.gpuvis.jsonl")

	servingJSONL := strings.Join([]string{
		`{"v":0,"type":"hello","src":"collector","t_ns":1764000000000000000,"engine":"sglang","engine_version":"0.5.19","model":"Qwen/Qwen2.5-32B-Instruct","gpus":1,"gpu_ids":[0],"coverage":{"requests":true,"steps":true,"kv":true,"spec":false,"gpu":false,"moe":false},"config":{"max_total_tokens":16384,"page_size":1}}`,
		`{"v":0,"type":"req.arrive","t_ns":1764000000010000000,"src":"proxy","rid":"r1","workload":"chat","prompt_chars":6000}`,
		`{"v":0,"type":"req.admit","t_ns":1764000000012000000,"src":"proxy","rid":"r1","inflight":1,"waiting":0}`,
		`{"v":0,"type":"engine.step","t_ns":1764000000050000000,"src":"sglang-tap","engine":"sglang","instance":"engine-0","running":1,"waiting":0,"kv_usage":0.125,"iter":{"i":1,"ctx_reqs":1,"ctx_tokens":1024,"gen_reqs":0,"gen_tokens":0,"elapsed_ms":18.5,"cuda_graph":true},"prefix":{"queries":2048,"hits":1024}}`,
		`{"v":0,"type":"kv.map","t_ns":1764000000055000000,"engine":"sglang","instance":"engine-0","capacity_tokens":16384,"bins":64,"bin_tokens":256,"tokens":{"own":1024,"reused":1024,"shared":0,"cached":0,"free":14336},"used_tokens":2048,"owned_tokens":2048,"tree":{"evictable":0,"protected":2048},"cells":{"own":"//8=","reused":"//8="},"owners":[{"rid":"r1","tokens":2048,"cached_tokens":1024,"shared_tokens":0,"cells":"Aw=="}]}`,
		`{"v":0,"type":"req.first_token","t_ns":1764000000058000000,"src":"proxy","rid":"r1","ttft_ms":48.0}`,
		`{"v":0,"type":"req.done","t_ns":1764000000120000000,"src":"proxy","rid":"r1","e2e_ms":110.0,"n_chunks":12,"finish_reason":"stop"}`,
	}, "\n")
	if err := os.WriteFile(servingPath, []byte(servingJSONL), 0600); err != nil {
		t.Fatalf("write serving events: %v", err)
	}

	if err := runExportCommand([]string{
		"-format", "gpuvis",
		"-serving-events", servingPath,
		"-o", outPath,
		capPath,
	}); err != nil {
		t.Fatalf("runExportCommand(-format gpuvis): %v", err)
	}

	raw, err := os.ReadFile(outPath)
	if err != nil {
		t.Fatalf("read exported file: %v", err)
	}
	events := parseNDJSONEvents(t, raw)

	allowedTypes := map[string]bool{
		"hello": true, "req.arrive": true, "req.admit": true,
		"req.route": true, "req.prefill_start": true, "req.prefill_done": true,
		"req.decode_start": true, "req.prefill_stats": true,
		"req.first_token": true, "req.chunk": true, "req.done": true,
		"req.cancel": true, "req.error": true, "engine.step": true,
		"kv.map": true, "moe.tick": true, "engine.tick": true,
		"gpu.tick": true, "advisor.note": true,
	}

	typeCounts := map[string]int{}
	for i, ev := range events {
		typ, _ := ev["type"].(string)
		if !allowedTypes[typ] {
			t.Errorf("line %d has unsupported gpuvis event type %q", i+1, typ)
		}
		if _, ok := ev["t_ns"].(float64); !ok {
			t.Errorf("line %d (%s) missing numeric t_ns", i+1, typ)
		}
		typeCounts[typ]++
	}
	for _, required := range []string{"hello", "req.arrive", "req.done", "engine.step", "kv.map", "gpu.tick", "advisor.note"} {
		if typeCounts[required] == 0 {
			t.Errorf("exported NDJSON missing required event type %q (counts=%v)", required, typeCounts)
		}
	}
}

// TestGPUVisExportRealSGLangCopilotSample merges a cudaprof capture with the
// real inference-observe sglang-copilot-agent.jsonl sample when present and
// verifies that kv.map, gpu.tick, engine.step, and hello.coverage conform to
// the real inference-observe schema without data loss.
func TestGPUVisExportRealSGLangCopilotSample(t *testing.T) {
	home, err := os.UserHomeDir()
	if err != nil {
		t.Skipf("cannot resolve home dir: %v", err)
	}
	samplePath := filepath.Join(home, "tmp", "inference-observe", "clone", "board", "public", "samples", "sglang-copilot-agent.jsonl")
	sampleFile, err := os.Open(samplePath)
	if err != nil {
		t.Skipf("real inference-observe sample not present at %s: %v", samplePath, err)
	}
	defer sampleFile.Close()

	cap := makeGPUVisTestCapture(t, false)
	// Use monotonic cudaprof timestamps so clock-domain alignment is exercised too.
	decoded := timeline.Records{
		Graphs: []timeline.Activity{
			{Device: 0, Start: 1_000_000_000, End: 1_056_000_000, Subtype: "graph_trace", GraphID: 11},
		},
		PMSamples: []timeline.PMSample{
			{
				Device: 0, Start: 1_020_000_000, End: 1_021_000_000,
				Metrics: map[string]float64{
					"sm__cycles_active.avg.pct_of_peak_sustained_elapsed": 94.5,
					"dram__throughput.avg.pct_of_peak_sustained_elapsed":  72.1,
				},
			},
		},
	}

	var buf bytes.Buffer
	stats, err := exportGPUVisNDJSON(&buf, cap, decoded, sampleFile)
	if err != nil {
		t.Fatalf("exportGPUVisNDJSON(real sample): %v", err)
	}
	if !stats.ClockAligned {
		t.Error("expected ClockAligned = true for monotonic cudaprof + Unix sample timestamps")
	}

	events := parseNDJSONEvents(t, buf.Bytes())
	if len(events) < 10000 {
		t.Fatalf("expected > 10000 merged events, got %d", len(events))
	}

	hello := events[0]
	if hello["type"] != "hello" {
		t.Fatalf("first event = %v, want hello", hello["type"])
	}
	if hello["engine"] != "sglang" || hello["engine_version"] != "0.5.19" {
		t.Errorf("hello engine/engine_version = %v/%v, want sglang/0.5.19", hello["engine"], hello["engine_version"])
	}
	cov, ok := hello["coverage"].(map[string]any)
	if !ok {
		t.Fatalf("hello missing coverage: %v", hello)
	}
	if cov["requests"] != true || cov["steps"] != true || cov["kv"] != true || cov["gpu"] != true || cov["spec"] != false || cov["moe"] != false {
		t.Errorf("hello.coverage = %v, want requests/steps/kv/gpu=true spec/moe=false", cov)
	}
	cfg, ok := hello["config"].(map[string]any)
	if !ok || cfg["max_total_tokens"] != float64(165119) || cfg["gpu"] != "NVIDIA GB10" {
		t.Errorf("hello.config = %v, want max_total_tokens=165119 and gpu=NVIDIA GB10", hello["config"])
	}

	var kvMaps, gpuTicks, engineSteps, stepsWithCtxTokens, stepsWithElapsedMs, stepsWithPrefix int
	var prevT int64
	for i, ev := range events {
		if i > 0 {
			tNs := int64(ev["t_ns"].(float64))
			if tNs < prevT {
				t.Fatalf("event %d out of chronological order: %d < %d", i, tNs, prevT)
			}
			prevT = tNs
		}
		switch ev["type"] {
		case "kv.map":
			kvMaps++
			toks, ok := ev["tokens"].(map[string]any)
			if !ok {
				t.Fatalf("kv.map %d missing nested tokens", kvMaps)
			}
			if _, ok := toks["own"].(float64); !ok {
				t.Fatalf("kv.map %d missing tokens.own", kvMaps)
			}
			cells, ok := ev["cells"].(map[string]any)
			if !ok || len(cells) == 0 {
				t.Fatalf("kv.map %d missing nested base64 cells", kvMaps)
			}
			if _, ok := ev["owners"].([]any); !ok {
				t.Fatalf("kv.map %d missing owners array", kvMaps)
			}
		case "gpu.tick":
			gpuTicks++
			if _, flat := ev["gpu_index"]; flat {
				t.Fatalf("gpu.tick %d has flat gpu_index", gpuTicks)
			}
			gpus, ok := ev["gpus"].([]any)
			if !ok || len(gpus) == 0 {
				t.Fatalf("gpu.tick %d missing non-empty gpus[]", gpuTicks)
			}
			g0, ok := gpus[0].(map[string]any)
			if !ok || g0["util"] == nil {
				t.Fatalf("gpu.tick %d gpus[0] missing util: %v", gpuTicks, gpus[0])
			}
		case "engine.step":
			engineSteps++
			iterObj, ok := ev["iter"].(map[string]any)
			if !ok {
				t.Fatalf("engine.step %d missing nested iter", engineSteps)
			}
			if em, ok := iterObj["elapsed_ms"].(float64); ok && em > 0 {
				stepsWithElapsedMs++
			}
			if ct, ok := iterObj["ctx_tokens"].(float64); ok && ct > 0 {
				stepsWithCtxTokens++
			}
			if pfx, ok := ev["prefix"].(map[string]any); ok {
				if q, ok := pfx["queries"].(float64); ok && q > 0 {
					stepsWithPrefix++
				}
			}
		}
	}

	t.Logf("real sample merged counts: total=%d kv.map=%d gpu.tick=%d engine.step=%d steps_with_ctx_tokens=%d steps_with_elapsed_ms=%d steps_with_prefix=%d",
		len(events), kvMaps, gpuTicks, engineSteps, stepsWithCtxTokens, stepsWithElapsedMs, stepsWithPrefix)

	if kvMaps != 59 {
		t.Errorf("kv.map count = %d, want 59", kvMaps)
	}
	if gpuTicks != 1177 { // 1176 from real sample + 1 from cudaprof PM sample
		t.Errorf("gpu.tick count = %d, want 1177", gpuTicks)
	}
	if engineSteps < 4319 {
		t.Errorf("engine.step count = %d, want >= 4319", engineSteps)
	}
	if stepsWithCtxTokens == 0 {
		t.Error("expected nonzero engine.step events with iter.ctx_tokens > 0")
	}
	if stepsWithElapsedMs != engineSteps {
		t.Errorf("stepsWithElapsedMs = %d, want %d (all steps)", stepsWithElapsedMs, engineSteps)
	}
	if stepsWithPrefix == 0 {
		t.Error("expected nonzero engine.step events with prefix.queries > 0")
	}
}

func writeGPUVisTestCaptureFile(t *testing.T, dir string) string {
	t.Helper()
	path := filepath.Join(dir, "capture.pprof")
	writeTestCaptureFile(t, path, gpuvisJournalCapture())
	return path
}

func gpuvisJournalCapture() *cudaprof.Capture {
	b := newJournalBuilder()
	b.traceActivity("kernel", "decode_gemm", 0, 7, 1764000000049000000, 1764000000065000000, 1)
	b.traceActivity("graph_trace", "", 0, 7, 1764000000048000000, 1764000000066500000, 1)
	b.traceActivity("graph_trace", "", 0, 7, 1764000000080000000, 1764000000095000000, 2)
	b.append(wire.KindPMSample, map[string]any{
		"kind":   "pmsample",
		"device": 0,
		"start":  uint64(1764000000060000000),
		"end":    uint64(1764000000061000000),
		"metrics": map[string]float64{
			"sm__cycles_active.avg.pct_of_peak_sustained_elapsed": 87.4,
		},
	})
	journal := b.finalize()

	prov, _ := json.Marshal(map[string]any{"device": "NVIDIA GB10", "arch": "sm_121a"})
	return testCapture(map[string][]byte{
		"capture.journal":         journal,
		"capture-provenance.json": prov,
	}, completeStatus())
}

func TestGPUVisExportDiagnostics(t *testing.T) {
	dir := t.TempDir()
	capturePath := writeGPUVisTestCaptureFile(t, dir)
	captureBytes, err := os.ReadFile(capturePath)
	if err != nil {
		t.Fatal(err)
	}
	digest := sha256.Sum256(captureBytes)
	wantSHA := hex.EncodeToString(digest[:])
	stallPath := filepath.Join(dir, "stallmap.json")
	limiterPath := filepath.Join(dir, "limiter.json")
	mismatchPath := filepath.Join(dir, "mismatch.json")
	servingPath := filepath.Join(dir, "serving.jsonl")
	outPath := filepath.Join(dir, "out.jsonl")
	for path, data := range map[string]string{
		stallPath:    `{"schema":"cudaprof-stallmap/v1","kernel":"fused_decode","total_samples":12,"unlocated_samples":0,"unknown_samples":0,"reasons":[{"reason":"long_scoreboard","samples":12}],"pcs":[{"offset":0,"opcode":"LDG.E","line":2,"file":"decode.py","samples":2,"stalls":{"long_scoreboard":2},"top":"long_scoreboard"},{"offset":16,"opcode":"FFMA","line":2,"file":"decode.py","samples":10,"stalls":{"long_scoreboard":10},"top":"long_scoreboard"}],"lines":[{"file":"decode.py","line":2,"samples":12,"stalls":{"long_scoreboard":12},"top":"long_scoreboard","pcs":[0,16]}]}`,
		limiterPath:  `{"kernel":"fused_decode","limiter":"latency","confidence":0.8,"scores":[],"evidence":[],"actions":[{"id":"hide-latency","text":"Increase eligible warps."}]}`,
		mismatchPath: `{"kernel":"other_decode","limiter":"latency","confidence":0.8}`,
		servingPath:  `{"v":0,"type":"hello","t_ns":1000,"engine":"sglang","coverage":{"requests":true},"config":{"page_size":1,"cudaprof":{"existing":true}}}` + "\n",
	} {
		if err := os.WriteFile(path, []byte(data), 0600); err != nil {
			t.Fatal(err)
		}
	}

	for _, test := range []struct {
		name                                string
		args                                []string
		wantStall, wantLimiter, wantServing bool
	}{
		{"no diagnostics", nil, false, false, false},
		{"stallmap only", []string{"-stallmap", stallPath}, true, false, false},
		{"limiter only", []string{"--limiter=" + limiterPath}, false, true, false},
		{"serving merge", []string{"--stallmap=" + stallPath, "-limiter", limiterPath, "-serving-events", servingPath}, true, true, true},
	} {
		t.Run(test.name, func(t *testing.T) {
			args := append([]string{"-format", "gpuvis", "-o", outPath, capturePath}, test.args...)
			if err := runExportCommand(args); err != nil {
				t.Fatal(err)
			}
			raw, err := os.ReadFile(outPath)
			if err != nil {
				t.Fatal(err)
			}
			line, _, _ := bytes.Cut(raw, []byte("\n"))
			var hello struct {
				Engine string `json:"engine"`
				Config struct {
					PageSize int `json:"page_size"`
					Cudaprof struct {
						gpuvisDiagnostics
						Existing bool `json:"existing"`
					} `json:"cudaprof"`
				} `json:"config"`
			}
			if err := json.Unmarshal(line, &hello); err != nil {
				t.Fatal(err)
			}
			profile := hello.Config.Cudaprof
			var sha string
			if test.wantStall || test.wantLimiter {
				sha = wantSHA
			}
			if profile.CaptureSHA256 != sha {
				t.Fatalf("capture SHA-256 = %q, want %q", profile.CaptureSHA256, sha)
			}
			if (profile.Stallmap != nil) != test.wantStall || (profile.Limiter != nil) != test.wantLimiter {
				t.Fatalf("wrong attachment disposition: %s", line)
			}
			if m := profile.Stallmap; m != nil {
				if m.Schema != "cudaprof-stallmap/v1" || m.Kernel != "fused_decode" || m.TotalSamples != 12 || m.CubinMatch != "unverified" ||
					len(m.Reasons) != 1 || m.Reasons[0].Reason != "long_scoreboard" || len(m.HotPCs) != 2 ||
					m.HotPCs[0].Offset != 16 || m.HotPCs[0].Stalls["long_scoreboard"] != 10 {
					t.Fatalf("wrong stall summary: %+v", m)
				}
			}
			if v := profile.Limiter; v != nil {
				if v.Kernel != "fused_decode" || v.Confidence != 0.8 || len(v.Actions) != 1 || v.Actions[0].ID != "hide-latency" {
					t.Fatalf("wrong verdict: %+v", v)
				}
			}
			if test.wantServing && (hello.Engine != "sglang" || hello.Config.PageSize != 1 || !profile.Existing) {
				t.Fatalf("serving hello config lost: %s", line)
			}
		})
	}

	for _, test := range []struct {
		name string
		args []string
		want string
	}{
		{"wrong format", []string{"-format", "perfetto", "-stallmap", stallPath}, "require -format gpuvis"},
		{"missing path", []string{"-format", "gpuvis", "-limiter="}, "requires a JSON path"},
		{"missing verdict", []string{"-format", "gpuvis", "-limiter", filepath.Join(dir, "missing.json")}, "limiter"},
		{"wrong stall schema", []string{"-format", "gpuvis", "-stallmap", limiterPath}, "stallmap"},
		{"mismatched kernels", []string{"-format", "gpuvis", "-stallmap", stallPath, "-limiter", mismatchPath}, "differs from limiter kernel"},
		{"output aliases input", []string{"-format", "gpuvis", "-stallmap", stallPath, "-o", stallPath}, "input"},
	} {
		t.Run(test.name, func(t *testing.T) {
			err := runExportCommand(append(append([]string{"-o", outPath}, test.args...), capturePath))
			if err == nil || !strings.Contains(err.Error(), test.want) {
				t.Fatalf("error = %v, want substring %q", err, test.want)
			}
		})
	}
}

func TestGPUVisExportStallmapCubinBinding(t *testing.T) {
	dir := t.TempDir()
	cap := gpuvisJournalCapture()
	cap.Code.CUBIN = "retained.cubin"
	cap.Files[cap.Code.CUBIN] = []byte("fixture image bytes")
	input := filepath.Join(dir, "with-cubin.pprof")
	writeTestCaptureFile(t, input, cap)

	digest := sha256.Sum256(cap.Files[cap.Code.CUBIN])
	for _, tt := range []struct {
		name   string
		digest string
		want   string
	}{
		{"matched", hex.EncodeToString(digest[:]), ""},
		{"wrong image", strings.Repeat("f", 64), "CUBIN"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			stallPath := filepath.Join(dir, "stallmap.json")
			data := `{"schema":"cudaprof-stallmap/v1","kernel":"decode_gemm","cubin_sha256":"` + tt.digest +
				`","total_samples":1,"pcs":[{"offset":0,"opcode":"FFMA","samples":1,"stalls":{"selected":1}}]}`
			if err := os.WriteFile(stallPath, []byte(data), 0600); err != nil {
				t.Fatal(err)
			}
			out := filepath.Join(t.TempDir(), "out.jsonl")
			err := runExportCommand([]string{"-format", "gpuvis", "-stallmap", stallPath, "-o", out, input})
			if tt.want != "" {
				if err == nil || !strings.Contains(err.Error(), tt.want) {
					t.Fatalf("error = %v, want %q", err, tt.want)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			raw, err := os.ReadFile(out)
			if err != nil {
				t.Fatal(err)
			}
			hello, _, _ := bytes.Cut(raw, []byte("\n"))
			if !bytes.Contains(hello, []byte(`"cubin_match":"matched_capture"`)) {
				t.Fatalf("hello did not record match: %s", hello)
			}
		})
	}
}
