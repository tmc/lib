package main

import (
	"bytes"
	"compress/gzip"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/cudacapture"
	"github.com/tmc/lib/nvidia/x/cudaprof/advise"
	"github.com/tmc/lib/nvidia/x/cudaprof/timeline"
)

const whySlowerEnvVar = "CUDAPROF_WHYSLOWER_DIR"

type trimmedFixtureBundle struct {
	Strings  []string                     `json:"strings"`
	Captures map[string]trimmedFixtureCap `json:"captures"`
}

type trimmedFixtureCap struct {
	PID       string    `json:"pid"`
	BaseStart int64     `json:"base_start"`
	Records   [][]int64 `json:"records"`
}

func materializeTrimmedFixtures(t *testing.T, dir string) map[string]string {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join("testdata", "whyslower_trimmed_steps.json"))
	if err != nil {
		t.Fatalf("read testdata/whyslower_trimmed_steps.json: %v", err)
	}
	var bundle trimmedFixtureBundle
	if err := json.Unmarshal(raw, &bundle); err != nil {
		t.Fatalf("unmarshal testdata/whyslower_trimmed_steps.json: %v", err)
	}
	paths := make(map[string]string, len(bundle.Captures))
	for tag, capData := range bundle.Captures {
		b := newJournalBuilder()
		curStart := capData.BaseStart
		kDurByName := make(map[string]int64)
		kGridByName := make(map[string][3]uint32)
		kBlockByName := make(map[string][3]uint32)

		for _, row := range capData.Records {
			// row: [subtypeIdx, nameIdx, deltaStartNs, durNs, stream, corrID, gx, gy, gz, bx, by, bz, bytes]
			subtype := bundle.Strings[row[0]]
			name := bundle.Strings[row[1]]
			curStart += row[2]
			dur := row[3]
			end := curStart + dur
			stream := uint32(row[4])
			corrID := uint32(row[5])
			gx, gy, gz := uint32(row[6]), uint32(row[7]), uint32(row[8])
			bx, by, bz := uint32(row[9]), uint32(row[10]), uint32(row[11])
			nbytes := uint64(row[12])

			payload := map[string]any{
				"kind":        "activity",
				"subtype":     subtype,
				"name":        name,
				"valid":       true,
				"start":       uint64(curStart),
				"end":         uint64(end),
				"stream":      stream,
				"bytes":       nbytes,
				"correlation": corrID,
			}
			if subtype == "kernel" {
				payload["grid_x"], payload["grid_y"], payload["grid_z"] = gx, gy, gz
				payload["block_x"], payload["block_y"], payload["block_z"] = bx, by, bz
				kDurByName[name] += dur
				kGridByName[name] = [3]uint32{gx, gy, gz}
				kBlockByName[name] = [3]uint32{bx, by, bz}
			}
			b.append(wire.KindActivity, payload)
		}
		journalBytes := b.finalize()

		statusEnv := map[string]any{
			"status": map[string]any{
				"transport_ready":     true,
				"collector_finalized": true,
				"capture_success":     true,
				"outcome":             captureOutcomeCollected,
				"run_completeness":    runComplete,
				"activity_records":    len(capData.Records),
				"dropped_records":     0,
				"host_node":           "lib-nccl-2xl4-20261106",
				"wall_clock": map[string]any{
					"unix_nanos":      int64(1700000000_000_000_000),
					"monotonic_nanos": uint64(capData.BaseStart),
				},
			},
		}
		statusBytes, err := json.Marshal(statusEnv)
		if err != nil {
			t.Fatalf("marshal status: %v", err)
		}

		prof := &profile.Profile{
			SampleType: []*profile.ValueType{{Type: "kernel_time", Unit: "nanoseconds"}},
		}
		fnID := uint64(1)
		for name, dur := range kDurByName {
			g := kGridByName[name]
			bl := kBlockByName[name]
			fn := &profile.Function{ID: fnID, Name: name}
			loc := &profile.Location{ID: fnID, Line: []profile.Line{{Function: fn}}}
			prof.Function = append(prof.Function, fn)
			prof.Location = append(prof.Location, loc)
			prof.Sample = append(prof.Sample, &profile.Sample{
				Location: []*profile.Location{loc},
				Value:    []int64{dur},
				Label: map[string][]string{
					"name":    {name},
					"kernel":  {name},
					"subtype": {"kernel"},
					"stream":  {"1"},
					"grid":    {fmt.Sprintf("%d,%d,%d", g[0], g[1], g[2])},
					"block":   {fmt.Sprintf("%d,%d,%d", max(1, bl[0]), max(1, bl[1]), max(1, bl[2]))},
				},
			})
			fnID++
		}

		pid := capData.PID
		if pid == "" {
			pid = "1001"
		}
		jName := fmt.Sprintf("process-%s-gen-0-capture.journal", pid)
		cap := &cudacapture.Capture{
			Profile: prof,
			Code: cudacapture.CodeFiles{
				Source: "kernels.cu",
				PTX:    "kernels.ptx",
				CUBIN:  "kernels.cubin",
				SASS:   "kernels.sass",
			},
			SystemInfo: &cudacapture.SystemInfo{
				GPUName: "NVIDIA L4",
				SMArch:  "sm_89",
				SMCount: 58,
			},
			Files: map[string][]byte{
				"kernels.cu":          []byte("void ServeEmbed() {}\n"),
				"kernels.ptx":         []byte(".version 8.0\n.target sm_89\n.address_size 64\n"),
				"kernels.cubin":       []byte("CUBIN_MOCK"),
				"kernels.sass":        []byte(".section .text.ServeEmbed\n/*0000*/ EXIT;\n"),
				"capture-status.json": statusBytes,
				jName:                 journalBytes,
			},
		}
		outPath := filepath.Join(dir, tag+".pprof")
		f, err := os.Create(outPath)
		if err != nil {
			t.Fatalf("create %s: %v", outPath, err)
		}
		if err := cudacapture.Write(f, cap); err != nil {
			f.Close()
			t.Fatalf("write %s: %v", outPath, err)
		}
		if err := f.Close(); err != nil {
			t.Fatalf("close %s: %v", outPath, err)
		}
		paths[tag] = outPath
	}
	return paths
}

// writeSyntheticEngineCapture constructs a valid, complete cudacapture.Capture
// with a binary journal and capture-status.json for one of the three engines
// ("ours", "vllm", "sglang") so that all delta and advise-baseline tests run
// both against the real why-slower captures (when present) and standalone.
func writeSyntheticEngineCapture(t *testing.T, dir, fileBase, engine string, concurrency int, attnDecodeUS, rmsUS, idleUS int64, dropped uint64) string {
	t.Helper()
	return writeMutatedEngineCapture(t, dir, fileBase, engine, concurrency, attnDecodeUS, rmsUS, idleUS, dropped, nil, nil)
}

// writeMutatedEngineCapture is writeSyntheticEngineCapture with hooks that
// rewrite the activity records and the capture status before they are
// written. Either hook may be nil.
func writeMutatedEngineCapture(t *testing.T, dir, fileBase, engine string, concurrency int, attnDecodeUS, rmsUS, idleUS int64, dropped uint64, mutateRecs func([]rec) []rec, mutateStatus func(map[string]any)) string {
	t.Helper()
	return writeSyntheticEngineCaptureSteps(t, dir, fileBase, engine, concurrency, func(int) int64 { return attnDecodeUS }, rmsUS, idleUS, dropped, mutateRecs, mutateStatus)
}

// writeSyntheticEngineCaptureSteps is writeMutatedEngineCapture with the
// decode attention time of each step given by attnDecodeUS(step).
func writeSyntheticEngineCaptureSteps(t *testing.T, dir, fileBase, engine string, concurrency int, attnDecodeUS func(step int) int64, rmsUS, idleUS int64, dropped uint64, mutateRecs func([]rec) []rec, mutateStatus func(map[string]any)) string {
	t.Helper()
	var recs []rec
	curNs := uint64(1_000_000_000)

	addKernel := func(name string, durUS int64, gridX, gridY, gridZ, blockX int) {
		durNs := uint64(durUS * 1000)
		recs = append(recs, rec{
			subtype: "kernel",
			name:    name,
			stream:  1,
			start:   curNs,
			end:     curNs + durNs,
			config: &LaunchConfig{
				Grid:  [3]uint32{uint32(gridX), uint32(gridY), uint32(gridZ)},
				Block: [3]uint32{uint32(max(1, blockX)), 1, 1},
			},
		})
		curNs += durNs + 50
	}
	addMemcpy := func(durUS int64) {
		durNs := uint64(durUS * 1000)
		recs = append(recs, rec{
			subtype: "memcpy",
			name:    "memcpy HtoD",
			stream:  1,
			start:   curNs,
			end:     curNs + durNs,
			bytes:   64,
		})
		curNs += durNs + 50
	}

	var markerName, ropeOrKVName, rmsName, attnDecName, attnPreName, gemmDecName, gemmPreName, swigluName, sampleName string
	tokGrid := concurrency
	switch engine {
	case "ours":
		markerName = "ServeEmbed"
		rmsName = "ServeRMSNorm"
		ropeOrKVName = "ServeRoPEStore"
		attnDecName = "ServeAttention"
		attnPreName = "ServePrefillAttention"
		gemmDecName = "void internal::gemvx::kernel<int, int>(int)"
		gemmPreName = "void cutlass::Kernel2<cutlass_80_wmma>(int)"
		swigluName = "ServeSwiGLU"
		sampleName = "ServeArgmax"
	case "vllm":
		markerName = "triton_red_fused__to_copy_embedding_rms_norm_0"
		rmsName = "void vllm::fused_add_rms_norm_kernel<__nv_bfloat16>(int)"
		ropeOrKVName = "void vllm::reshape_and_cache_flash_kernel<__nv_bfloat16>(int)"
		attnDecName = "void flash::flash_fwd_splitkv_kernel<Flash_fwd_kernel_traits<128>>(int)"
		attnPreName = "void flash::flash_fwd_splitkv_kernel<Flash_fwd_kernel_traits<128>>(int)"
		gemmDecName = "void internal::gemvx::kernel<int, int>(int)"
		gemmPreName = "ampere_bf16_s16816gemm_bf16_128x128_ldg8_f2f_stages_64x3_tn"
		swigluName = "void vllm::silu_and_mul_kernel<__nv_bfloat16>(int)"
		sampleName = "void at::native::reduce_kernel<512, 1>(int)"
	case "sglang":
		tokGrid = concurrency * 2
		markerName = "void at::native::indexSelectSmallIndex<__nv_bfloat16>(int)"
		rmsName = "void flashinfer::norm::RMSNormKernel<4, __nv_bfloat16>(int)"
		ropeOrKVName = "_ZN6sglang19store_kvcache_kernelINS_8bf16_tEEEvPT_"
		attnDecName = "void flashinfer::BatchDecodeWithPagedKVCacheKernel<128>(int)"
		attnPreName = "void flashinfer::BatchPrefillWithPagedKVCacheKernel<128>(int)"
		gemmDecName = "void internal::gemvx::kernel<int, int>(int)"
		gemmPreName = "ampere_bf16_s16816gemm_bf16_128x128_ldg8_f2f_stages_64x3_tn"
		swigluName = "void flashinfer::activation::act_and_mul_kernel<__nv_bfloat16>(int)"
		sampleName = "void at::native::reduce_kernel<512, 1>(int)"
	}

	// Server warm-up gap before first step (2.5 seconds) to verify advise demotes warm-up idle.
	addMemcpy(10)
	curNs += 2_500_000_000

	// Build 25 steps:
	// At c=1 (tokGrid <= 2), include 6 prefill steps at indices 0, 2, 4, 6, 8, 12 so skip=4 starts at step 8.
	// At c=16 (tokGrid > 2), include 2 sub-batch warmup steps (tokens=2) then full-batch decode steps and 2 prefill steps.
	totalSteps := 26
	for step := 0; step < totalSteps; step++ {
		isPrefill := false
		stepTok := tokGrid
		if tokGrid <= 2 {
			if step == 0 || step == 2 || step == 4 || step == 6 || step == 8 || step == 14 {
				isPrefill = true
				stepTok = 256 * tokGrid
			}
		} else {
			if step < 2 {
				stepTok = 2
			} else if step == 6 || step == 14 {
				isPrefill = true
				stepTok = 256
			}
		}

		// Step marker
		addKernel(markerName, 4, 1, 1, 1, 256)
		// Input RMSNorm
		addKernel(rmsName, rmsUS/2, max(1, concurrency), 1, 1, 256)
		// QKV GEMM
		if isPrefill {
			addKernel(gemmPreName, 1750, 112, 1, 1, 128)
		} else {
			addKernel(gemmDecName, 850, 48, 1, 1, 128)
		}
		// RoPE / KV write (carries token grid in Grid[0])
		addKernel(ropeOrKVName, 45, stepTok, 1, 1, 128)
		// Attention
		if isPrefill {
			if engine == "ours" {
				addKernel(attnPreName, 3250, 32, 28, 1, 128)
			} else {
				addKernel(attnPreName, 720, 28, 8, 1, 128)
			}
		} else {
			if engine == "ours" {
				addKernel(attnDecName, attnDecodeUS(step), 8, concurrency, 1, 256)
			} else {
				addKernel(attnDecName, attnDecodeUS(step), 1, 8*concurrency, 8, 128)
			}
		}
		// O GEMM
		if isPrefill {
			addKernel(gemmPreName, 1080, 112, 1, 1, 128)
		} else {
			addKernel(gemmDecName, 590, 32, 1, 1, 128)
		}
		// Post-attn RMSNorm
		addKernel(rmsName, rmsUS-rmsUS/2, max(1, concurrency), 1, 1, 256)
		// Gate+Up GEMM
		if isPrefill {
			if engine == "ours" {
				addKernel(gemmPreName, 4940, 14, 16, 1, 128)
			} else {
				addKernel(gemmPreName, 4290, 112, 1, 1, 128)
			}
		} else {
			addKernel(gemmDecName, 4410, 112, 1, 1, 128)
		}
		// SwiGLU
		addKernel(swigluName, 38, max(1, concurrency)*16, 1, 1, 256)
		// Down GEMM
		if isPrefill {
			addKernel(gemmPreName, 2240, 112, 1, 1, 128)
		} else {
			addKernel(gemmDecName, 2195, 64, 1, 1, 128)
		}
		// Final RMSNorm before LM Head
		addKernel(rmsName, 2, max(1, concurrency), 1, 1, 256)
		// LM Head GEMM
		addKernel(gemmDecName, 2125, 128, 1, 1, 128)
		// Sampling
		addKernel(sampleName, 40, 1, 1, 1, 512)
		// Host turnaround / step idle
		if idleUS > 10 {
			addMemcpy(5)
			curNs += uint64(idleUS-5) * 1000
		} else {
			curNs += uint64(idleUS) * 1000
		}
	}
	// Final marker to close the last step
	addKernel(markerName, 4, 1, 1, 1, 256)
	if mutateRecs != nil {
		recs = mutateRecs(recs)
	}

	journalBytes := compareJournal(recs)

	completeness := runComplete
	outcome := captureOutcomeCollected
	capSuccess := true
	if dropped > 0 {
		completeness = runPartial
		outcome = "partial-record-drops"
		capSuccess = false
	}

	statusEnv := map[string]any{
		"status": map[string]any{
			"transport_ready":     true,
			"collector_finalized": true,
			"capture_success":     capSuccess,
			"outcome":             outcome,
			"run_completeness":    completeness,
			"activity_records":    len(recs),
			"dropped_records":     dropped,
			"host_node":           "tmc-gpu-2xl4-1",
			"wall_clock": map[string]any{
				"unix_nanos":      int64(1700000000_000_000_000),
				"monotonic_nanos": uint64(1_000_000_000),
			},
		},
	}
	if mutateStatus != nil {
		mutateStatus(statusEnv["status"].(map[string]any))
	}
	statusBytes, err := json.Marshal(statusEnv)
	if err != nil {
		t.Fatalf("Marshal status: %v", err)
	}

	// Also build pprof samples so advise.Analyze has profile timing samples.
	kDurByName := make(map[string]int64)
	kGridByName := make(map[string][3]uint32)
	kBlockByName := make(map[string][3]uint32)
	for _, a := range recs {
		if a.subtype != "kernel" {
			continue
		}
		kDurByName[a.name] += int64(a.end - a.start)
		if a.config != nil {
			kGridByName[a.name] = a.config.Grid
			kBlockByName[a.name] = a.config.Block
		}
	}
	prof := &profile.Profile{
		SampleType: []*profile.ValueType{{Type: "kernel_time", Unit: "nanoseconds"}},
	}
	fnID := uint64(1)
	for name, dur := range kDurByName {
		g := kGridByName[name]
		b := kBlockByName[name]
		fn := &profile.Function{ID: fnID, Name: name}
		loc := &profile.Location{ID: fnID, Line: []profile.Line{{Function: fn}}}
		prof.Function = append(prof.Function, fn)
		prof.Location = append(prof.Location, loc)
		prof.Sample = append(prof.Sample, &profile.Sample{
			Location: []*profile.Location{loc},
			Value:    []int64{dur},
			Label: map[string][]string{
				"name":    {name},
				"kernel":  {name},
				"subtype": {"kernel"},
				"stream":  {"1"},
				"grid":    {fmt.Sprintf("%d,%d,%d", g[0], g[1], g[2])},
				"block":   {fmt.Sprintf("%d,%d,%d", max(1, b[0]), max(1, b[1]), max(1, b[2]))},
			},
		})
		fnID++
	}

	cap := &cudacapture.Capture{
		Profile: prof,
		Code: cudacapture.CodeFiles{
			Source: "kernels.cu",
			PTX:    "kernels.ptx",
			CUBIN:  "kernels.cubin",
			SASS:   "kernels.sass",
		},
		SystemInfo: &cudacapture.SystemInfo{
			GPUName: "NVIDIA L4",
			SMArch:  "sm_89",
			SMCount: 58,
		},
		Files: map[string][]byte{
			"kernels.cu":                         []byte("void ServeEmbed() {}\n"),
			"kernels.ptx":                        []byte(".version 8.0\n.target sm_89\n.address_size 64\n"),
			"kernels.cubin":                      []byte("CUBIN_MOCK"),
			"kernels.sass":                       []byte(".section .text.ServeEmbed\n/*0000*/ EXIT;\n"),
			"capture-status.json":                statusBytes,
			"process-1001-gen-0-capture.journal": journalBytes,
		},
	}

	outPath := filepath.Join(dir, fileBase+".pprof")
	f, err := os.Create(outPath)
	if err != nil {
		t.Fatalf("Create %s: %v", outPath, err)
	}
	if err := cudacapture.Write(f, cap); err != nil {
		f.Close()
		t.Fatalf("Write capture: %v", err)
	}
	if err := f.Close(); err != nil {
		t.Fatalf("Close capture: %v", err)
	}
	return outPath
}

func TestDeltaSyntheticThreeEngines(t *testing.T) {
	dir := t.TempDir()
	oursC1 := writeSyntheticEngineCapture(t, dir, "ours-c1", "ours", 1, 594, 172, 287, 0)
	vllmC1 := writeSyntheticEngineCapture(t, dir, "vllm-c1", "vllm", 1, 258, 81, 48, 0)
	sglangC1 := writeSyntheticEngineCapture(t, dir, "sglang-c1", "sglang", 1, 275, 108, 43, 0)

	// 1. Verify concise default text output (< 60 lines) and exit code 0.
	var textOut, textErr bytes.Buffer
	if err := runDeltaCommand([]string{oursC1, vllmC1, sglangC1}, &textOut, &textErr); err != nil {
		t.Fatalf("runDeltaCommand text failed: %v\nstderr: %s", err, textErr.String())
	}
	lines := strings.Split(strings.TrimSpace(textOut.String()), "\n")
	if len(lines) > 60 {
		t.Errorf("default delta text output has %d lines, want <= 60:\n%s", len(lines), textOut.String())
	}
	if !strings.Contains(textOut.String(), "validity: TRUSTED") {
		t.Errorf("expected TRUSTED validity in output:\n%s", textOut.String())
	}

	// 2. Verify JSON report, positional GEMMs, and drill-downs (-kernels, -gaps, -otlp-file).
	otlpPath := filepath.Join(dir, "spans.jsonl")
	var jsonOut, jsonErr bytes.Buffer
	err := runDeltaCommand([]string{
		"-json",
		"-kernels", "ServeAttention|flash_fwd_splitkv",
		"-gaps",
		"-otlp-file", otlpPath,
		oursC1, vllmC1, sglangC1,
	}, &jsonOut, &jsonErr)
	if err != nil {
		t.Fatalf("runDeltaCommand json failed: %v", err)
	}
	var rep DeltaReport
	if err := json.Unmarshal(jsonOut.Bytes(), &rep); err != nil {
		t.Fatalf("unmarshal DeltaReport: %v", err)
	}
	if !rep.Trusted {
		t.Fatalf("expected Trusted=true, got failures: %v", rep.Validity.Failures)
	}
	if len(rep.Arms) != 3 {
		t.Fatalf("len(Arms) = %d, want 3", len(rep.Arms))
	}
	for _, arm := range rep.Arms {
		if arm.DecodeStep.Crosscheck == nil || arm.DecodeStep.Crosscheck.MaxWallDiffNs != 0 || arm.DecodeStep.Crosscheck.MaxBusyDiffNs != 0 {
			t.Errorf("arm %s iterations crosscheck failed: %+v", arm.Name, arm.DecodeStep.Crosscheck)
		}
		for _, gop := range []string{"gemm_qkv", "gemm_o", "gemm_gate_up", "gemm_down", "lm_head"} {
			if arm.DecodeStep.Ops[gop] <= 0 {
				t.Errorf("arm %s missing positional GEMM op %q in steady_decode: %+v", arm.Name, gop, arm.DecodeStep.Ops)
			}
		}
	}
	if rep.ProfilerAsymmetry == nil {
		t.Errorf("expected ProfilerAsymmetry warning when idle delta > 0.05 ms/step")
	}
	if rep.OTLPSpans == 0 {
		t.Errorf("expected OTLPSpans > 0")
	}
	if st, err := os.Stat(otlpPath); err != nil || st.Size() == 0 {
		t.Errorf("expected non-empty OTLP file at %s", otlpPath)
	}
}

func TestDeltaMutants(t *testing.T) {
	dir := t.TempDir()
	oursPath := writeSyntheticEngineCapture(t, dir, "ours-c1", "ours", 1, 594, 172, 287, 0)
	vllmPath := writeSyntheticEngineCapture(t, dir, "vllm-c1", "vllm", 1, 258, 81, 48, 0)

	// Mutant 1: Wrong -marker regex -> 0 steady_decode steps / iterations mismatch -> UNTRUSTED + non-zero exit.
	t.Run("wrong_marker_fails_validity", func(t *testing.T) {
		var out, stderr bytes.Buffer
		err := runDeltaCommand([]string{"-json", "-marker", "ours=^NonExistentMarkerKernel$", oursPath, vllmPath}, &out, &stderr)
		if err == nil {
			t.Fatalf("expected non-zero exit error for wrong -marker, got nil")
		}
		var ec *exitCodeError
		if !errors.As(err, &ec) || ec.Code == 0 {
			t.Errorf("expected non-zero exitCodeError, got %v", err)
		}
		var rep DeltaReport
		if uErr := json.Unmarshal(out.Bytes(), &rep); uErr != nil {
			t.Fatalf("unmarshal output: %v", uErr)
		}
		if rep.Trusted || rep.Validity.Trusted {
			t.Errorf("expected UNTRUSTED report for wrong marker, got Trusted=true")
		}
	})

	// Mutant 2: Dropped op rule leaving > 0.5% of kernel time unmatched -> UNTRUSTED + non-zero exit.
	t.Run("dropped_op_rule_exceeds_unmatched_threshold", func(t *testing.T) {
		// Remove the gemm rules from defaultDeltaOpsText so GEMM kernels (~80% of kernel time) go unmatched.
		var keptLines []string
		for _, line := range strings.Split(defaultDeltaOpsText, "\n") {
			if strings.HasSuffix(strings.TrimSpace(line), " gemm") {
				continue
			}
			keptLines = append(keptLines, line)
		}
		brokenOpsPath := filepath.Join(dir, "broken_ops.txt")
		if err := os.WriteFile(brokenOpsPath, []byte(strings.Join(keptLines, "\n")+"\n"), 0644); err != nil {
			t.Fatal(err)
		}

		var out, stderr bytes.Buffer
		err := runDeltaCommand([]string{"-json", "-ops", brokenOpsPath, oursPath, vllmPath}, &out, &stderr)
		if err == nil {
			t.Fatalf("expected non-zero exit error when unmatched kernel time > 0.5%%, got nil")
		}
		var rep DeltaReport
		if uErr := json.Unmarshal(out.Bytes(), &rep); uErr != nil {
			t.Fatalf("unmarshal output: %v", uErr)
		}
		if rep.Trusted || rep.Validity.Trusted {
			t.Errorf("expected UNTRUSTED report when op rule is dropped, got Trusted=true")
		}
		if rep.Validity.Captures[0].Checks["ops_unmatched"] {
			t.Errorf("expected ops_unmatched check to be false, got true (unmatched=%.2f%%)",
				rep.Validity.Captures[0].UnmatchedPctOfKernelTime)
		}
	})

	// Mutant 3: Injected dropped records / partial capture -> UNTRUSTED + non-zero exit.
	t.Run("injected_drop_marks_untrusted", func(t *testing.T) {
		droppedPath := writeSyntheticEngineCapture(t, dir, "ours-dropped", "ours", 1, 594, 172, 287, 7)
		var out, stderr bytes.Buffer
		err := runDeltaCommand([]string{"-json", droppedPath, vllmPath}, &out, &stderr)
		if err == nil {
			t.Fatalf("expected non-zero exit error for capture with dropped_records=7, got nil")
		}
		var rep DeltaReport
		if uErr := json.Unmarshal(out.Bytes(), &rep); uErr != nil {
			t.Fatalf("unmarshal output: %v", uErr)
		}
		if rep.Trusted || rep.Validity.Trusted {
			t.Errorf("expected UNTRUSTED report for capture with dropped records, got Trusted=true")
		}
		if rep.Validity.Captures[0].Checks["capture_complete"] {
			t.Errorf("expected capture_complete check to be false on dropped capture")
		}
	})
}

func TestDeltaGoldenFixture(t *testing.T) {
	dir := t.TempDir()
	capPaths := materializeTrimmedFixtures(t, dir)

	expectedRaw, err := os.ReadFile(filepath.Join("testdata", "whyslower_trimmed_expected.json"))
	if err != nil {
		t.Fatalf("read testdata/whyslower_trimmed_expected.json: %v", err)
	}
	var expected map[string]DeltaArm
	if err := json.Unmarshal(expectedRaw, &expected); err != nil {
		t.Fatalf("unmarshal testdata/whyslower_trimmed_expected.json: %v", err)
	}

	for _, tc := range []struct {
		name string
		tags []string
	}{
		{name: "c1", tags: []string{"ours-c1", "vllm-c1", "sglang-c1"}},
		{name: "c16", tags: []string{"ours-c16", "vllm-c16", "sglang-c16"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			args := []string{"-json"}
			for _, tag := range tc.tags {
				args = append(args, capPaths[tag])
			}
			var out, stderr bytes.Buffer
			if err := runDeltaCommand(args, &out, &stderr); err != nil {
				t.Fatalf("runDeltaCommand(%s) failed: %v\nstderr: %s", tc.name, err, stderr.String())
			}
			var rep DeltaReport
			if err := json.Unmarshal(out.Bytes(), &rep); err != nil {
				t.Fatalf("unmarshal report: %v", err)
			}
			if !rep.Trusted {
				t.Fatalf("%s fixture report Trusted = false, failures: %v", tc.name, rep.Validity.Failures)
			}
			if tc.name == "c1" && rep.ProfilerAsymmetry == nil {
				t.Errorf("expected ProfilerAsymmetry warning on c1 trimmed fixture")
			}
			for i, tag := range tc.tags {
				gotArm := rep.Arms[i]
				wantArm, ok := expected[tag]
				if !ok {
					t.Fatalf("missing tag %s in whyslower_trimmed_expected.json", tag)
				}
				if gotArm.DecodeStep.Steps != wantArm.DecodeStep.Steps {
					t.Errorf("%s DecodeStep.Steps = %d, want %d", tag, gotArm.DecodeStep.Steps, wantArm.DecodeStep.Steps)
				}
				if gotArm.Window != wantArm.Window {
					t.Errorf("%s Window = %+v, want %+v", tag, gotArm.Window, wantArm.Window)
				}
				if math.Abs(gotArm.DecodeStep.WallMS-wantArm.DecodeStep.WallMS) > 0.001 {
					t.Errorf("%s WallMS = %.4f, want %.4f", tag, gotArm.DecodeStep.WallMS, wantArm.DecodeStep.WallMS)
				}
				if math.Abs(gotArm.DecodeStep.BusyMS-wantArm.DecodeStep.BusyMS) > 0.001 {
					t.Errorf("%s BusyMS = %.4f, want %.4f", tag, gotArm.DecodeStep.BusyMS, wantArm.DecodeStep.BusyMS)
				}
				if math.Abs(gotArm.DecodeStep.IdleMS-wantArm.DecodeStep.IdleMS) > 0.001 {
					t.Errorf("%s IdleMS = %.4f, want %.4f", tag, gotArm.DecodeStep.IdleMS, wantArm.DecodeStep.IdleMS)
				}
				for op, wantVal := range wantArm.DecodeStep.Ops {
					gotVal := gotArm.DecodeStep.Ops[op]
					if math.Abs(gotVal-wantVal) > 0.001 {
						t.Errorf("%s op %s mean = %.4f, want %.4f", tag, op, gotVal, wantVal)
					}
				}
				xc := gotArm.DecodeStep.Crosscheck
				wantXC := wantArm.DecodeStep.Crosscheck
				if xc == nil || wantXC == nil || xc.Matched != wantXC.Matched || xc.MaxWallDiffNs != 0 || xc.MaxBusyDiffNs != 0 {
					t.Errorf("%s crosscheck = %+v, want %+v", tag, xc, wantXC)
				}
				if wantArm.Prefill != nil && gotArm.Prefill != nil {
					if math.Abs(gotArm.Prefill.MS-wantArm.Prefill.MS) > 0.001 {
						t.Errorf("%s prefill MS = %.4f, want %.4f", tag, gotArm.Prefill.MS, wantArm.Prefill.MS)
					}
					for op, wantVal := range wantArm.Prefill.Ops {
						gotVal := gotArm.Prefill.Ops[op]
						if math.Abs(gotVal-wantVal) > 0.001 {
							t.Errorf("%s prefill op %s = %.4f, want %.4f", tag, op, gotVal, wantVal)
						}
					}
				}
			}
		})
	}
}

func TestDeltaHWTraceValidity(t *testing.T) {
	dir := t.TempDir()
	basePath := writeSyntheticEngineCapture(t, dir, "ours-base", "ours", 1, 594, 172, 287, 0)

	rewriteCaptureWithStatusAndRecs := func(t *testing.T, name string, mutateStatus func(map[string]any), mutateJournal func([]byte) []byte) string {
		t.Helper()
		f, err := os.Open(basePath)
		if err != nil {
			t.Fatal(err)
		}
		cap, err := cudacapture.Read(f)
		f.Close()
		if err != nil {
			t.Fatal(err)
		}
		var statusEnv map[string]any
		if err := json.Unmarshal(cap.Files["capture-status.json"], &statusEnv); err != nil {
			t.Fatal(err)
		}
		if mutateStatus != nil {
			mutateStatus(statusEnv["status"].(map[string]any))
		}
		sb, err := json.Marshal(statusEnv)
		if err != nil {
			t.Fatal(err)
		}
		cap.Files["capture-status.json"] = sb
		if mutateJournal != nil {
			cap.Files["process-1001-gen-0-capture.journal"] = mutateJournal(cap.Files["process-1001-gen-0-capture.journal"])
		}
		cap.Profile.Comments = nil
		outPath := filepath.Join(dir, name+".pprof")
		outF, err := os.Create(outPath)
		if err != nil {
			t.Fatal(err)
		}
		if err := cudacapture.Write(outF, cap); err != nil {
			outF.Close()
			t.Fatal(err)
		}
		outF.Close()
		return outPath
	}

	t.Run("active_hw_trace_passes_validity", func(t *testing.T) {
		hesOK := rewriteCaptureWithStatusAndRecs(t, "ours-hes-ok", func(st map[string]any) {
			st["hw_trace"] = map[string]any{
				"requested": true,
				"active":    true,
				"method":    "attr_v2",
			}
		}, nil)
		var out, stderr bytes.Buffer
		if err := runDeltaCommand([]string{"-json", basePath, hesOK}, &out, &stderr); err != nil {
			t.Fatalf("expected active hw_trace capture to pass delta, got %v\nstderr: %s", err, stderr.String())
		}
		var rep DeltaReport
		if err := json.Unmarshal(out.Bytes(), &rep); err != nil {
			t.Fatal(err)
		}
		if !rep.Trusted || !rep.Validity.Trusted {
			t.Fatalf("expected Trusted=true, got failures=%v", rep.Validity.Failures)
		}
		if !rep.Validity.Captures[1].Checks["hw_trace"] {
			t.Errorf("expected Checks[hw_trace]=true")
		}
		if !rep.Validity.Captures[1].Checks["kernel_fields_present"] {
			t.Errorf("expected Checks[kernel_fields_present]=true")
		}
	})

	t.Run("fallback_hw_trace_fails_validity", func(t *testing.T) {
		hesFallback := rewriteCaptureWithStatusAndRecs(t, "ours-hes-fallback", func(st map[string]any) {
			st["hw_trace"] = map[string]any{
				"requested":       true,
				"active":          false,
				"fallback_reason": "CUPTI_ERROR_NOT_SUPPORTED",
			}
		}, nil)
		var out, stderr bytes.Buffer
		err := runDeltaCommand([]string{"-json", basePath, hesFallback}, &out, &stderr)
		if err == nil {
			t.Fatalf("expected fallback hw_trace capture to fail delta validity")
		}
		var rep DeltaReport
		if err := json.Unmarshal(out.Bytes(), &rep); err != nil {
			t.Fatal(err)
		}
		if rep.Trusted || rep.Validity.Captures[1].Checks["hw_trace"] {
			t.Errorf("expected Trusted=false and Checks[hw_trace]=false, got Trusted=%v Checks=%v", rep.Trusted, rep.Validity.Captures[1].Checks)
		}
	})
}

func TestDeltaWhySlowerGolden(t *testing.T) {
	whySlowerDir := os.Getenv(whySlowerEnvVar)
	if whySlowerDir == "" {
		t.Skipf("skipping full-capture golden: %s not set", whySlowerEnvVar)
	}
	dataJSONPath := filepath.Join(whySlowerDir, "data.json")
	raw, err := os.ReadFile(dataJSONPath)
	if err != nil {
		t.Fatalf("read %s: %v", dataJSONPath, err)
	}

	type goldenRun struct {
		Window                   DeltaWindow       `json:"window"`
		DecodeStep               DeltaDecodeStep   `json:"decode_step"`
		Prefill                  *DeltaPrefillStep `json:"prefill"`
		Valid                    bool              `json:"valid"`
		UnmatchedPctOfKernelTime float64           `json:"unmatched_pct_of_kernel_time"`
	}
	var goldenDoc struct {
		Engines map[string]map[string]goldenRun `json:"engines"`
		Runs499 map[string]struct {
			DecodeStep DeltaDecodeStep `json:"decode_step"`
		} `json:"runs_499fda5df"`
	}
	if err := json.Unmarshal(raw, &goldenDoc); err != nil {
		t.Fatalf("unmarshal golden data.json: %v", err)
	}
	goldenRuns := make(map[string]goldenRun)
	for eng, byConc := range goldenDoc.Engines {
		for conc, gr := range byConc {
			goldenRuns[eng+"-"+conc] = gr
		}
	}
	golden499 := goldenDoc.Runs499

	for _, tc := range []struct {
		name string
		arms []string
		tags []string
	}{
		{
			name: "c1",
			arms: []string{
				filepath.Join(whySlowerDir, "ours-c1.pprof"),
				filepath.Join(whySlowerDir, "vllm-c1.pprof"),
				filepath.Join(whySlowerDir, "sglang-c1.pprof"),
			},
			tags: []string{"ours-c1", "vllm-c1", "sglang-c1"},
		},
		{
			name: "c16",
			arms: []string{
				filepath.Join(whySlowerDir, "ours-c16.pprof"),
				filepath.Join(whySlowerDir, "vllm-c16.pprof"),
				filepath.Join(whySlowerDir, "sglang-c16.pprof"),
			},
			tags: []string{"ours-c16", "vllm-c16", "sglang-c16"},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var out, stderr bytes.Buffer
			args := append([]string{
				"-json",
				"-servebench", filepath.Join(whySlowerDir, "results"),
				"-uncaptured", filepath.Join(whySlowerDir, "results"),
				"-ncu", filepath.Join(whySlowerDir, "ncu"),
			}, tc.arms...)
			if err := runDeltaCommand(args, &out, &stderr); err != nil {
				t.Fatalf("runDeltaCommand(%s) failed: %v\nstderr: %s", tc.name, err, stderr.String())
			}
			var rep DeltaReport
			if err := json.Unmarshal(out.Bytes(), &rep); err != nil {
				t.Fatalf("unmarshal report: %v", err)
			}
			if !rep.Trusted {
				t.Fatalf("%s report Trusted = false, failures: %v", tc.name, rep.Validity.Failures)
			}
			if tc.name == "c1" && (rep.Arms[0].Prefill.TokenGrid != 384 || rep.Arms[1].Prefill.TokenGrid != 384) {
				t.Errorf("c1 expected ours and vllm prefill TokenGrid=384, got ours=%d vllm=%d",
					rep.Arms[0].Prefill.TokenGrid, rep.Arms[1].Prefill.TokenGrid)
			}
			if tc.name == "c16" && (rep.PrefillComparable || !strings.Contains(rep.PrefillNote, "not comparable")) {
				t.Errorf("c16 expected PrefillComparable=false with not comparable note, got comparable=%v note=%q", rep.PrefillComparable, rep.PrefillNote)
			}
			for i, tag := range tc.tags {
				gotArm := rep.Arms[i]
				if gotArm.DecodeStep.Servebench == nil {
					t.Errorf("%s missing joined Servebench in 3-arm run", tag)
				}
				if gotArm.Uncaptured == nil {
					t.Errorf("%s missing joined Uncaptured in 3-arm run", tag)
				}
				if gotArm.DecodeStep.GemmAllFiveMS <= 0 {
					t.Errorf("%s GemmAllFiveMS = %.4f, want > 0", tag, gotArm.DecodeStep.GemmAllFiveMS)
				}
				wantRun, ok := goldenRuns[tag]
				if !ok {
					t.Fatalf("missing tag %s in golden data.json", tag)
				}
				if gotArm.DecodeStep.Steps != wantRun.DecodeStep.Steps {
					t.Errorf("%s DecodeStep.Steps = %d, want %d", tag, gotArm.DecodeStep.Steps, wantRun.DecodeStep.Steps)
				}
				if gotArm.Window != wantRun.Window {
					t.Errorf("%s Window = %+v, want %+v", tag, gotArm.Window, wantRun.Window)
				}
				if math.Abs(gotArm.DecodeStep.WallMS-wantRun.DecodeStep.WallMS) > 0.01 {
					t.Errorf("%s WallMS = %.4f, want %.4f", tag, gotArm.DecodeStep.WallMS, wantRun.DecodeStep.WallMS)
				}
				if math.Abs(gotArm.DecodeStep.BusyMS-wantRun.DecodeStep.BusyMS) > 0.01 {
					t.Errorf("%s BusyMS = %.4f, want %.4f", tag, gotArm.DecodeStep.BusyMS, wantRun.DecodeStep.BusyMS)
				}
				if math.Abs(gotArm.DecodeStep.IdleMS-wantRun.DecodeStep.IdleMS) > 0.01 {
					t.Errorf("%s IdleMS = %.4f, want %.4f", tag, gotArm.DecodeStep.IdleMS, wantRun.DecodeStep.IdleMS)
				}
				for op, wantVal := range wantRun.DecodeStep.Ops {
					gotVal := gotArm.DecodeStep.Ops[op]
					if math.Abs(gotVal-wantVal) > 0.01 {
						t.Errorf("%s op %s mean = %.4f, want %.4f", tag, op, gotVal, wantVal)
					}
				}
				for op, wantMed := range wantRun.DecodeStep.Median.Ops {
					gotMed := gotArm.DecodeStep.Median.Ops[op]
					if math.Abs(gotMed-wantMed) > 0.01 {
						t.Errorf("%s op %s median = %.4f, want %.4f", tag, op, gotMed, wantMed)
					}
				}
				xc := gotArm.DecodeStep.Crosscheck
				wantXC := wantRun.DecodeStep.Crosscheck
				if xc == nil || wantXC == nil || xc.Matched != wantXC.Matched || xc.MaxWallDiffNs != 0 || xc.MaxBusyDiffNs != 0 {
					t.Errorf("%s crosscheck = %+v, want %+v", tag, xc, wantXC)
				}
				if wantRun.Prefill != nil && gotArm.Prefill != nil {
					if math.Abs(gotArm.Prefill.MS-wantRun.Prefill.MS) > 0.01 {
						t.Errorf("%s prefill MS = %.4f, want %.4f", tag, gotArm.Prefill.MS, wantRun.Prefill.MS)
					}
					for op, wantVal := range wantRun.Prefill.Ops {
						gotVal := gotArm.Prefill.Ops[op]
						if math.Abs(gotVal-wantVal) > 0.01 {
							t.Errorf("%s prefill op %s = %.4f, want %.4f", tag, op, gotVal, wantVal)
						}
					}
				}
			}
		})
	}

	// Verify 499fda5df captures against data.json.
	t.Run("499fda5df", func(t *testing.T) {
		p1 := filepath.Join(whySlowerDir, "ours-c1-499fda5df.pprof")
		p16 := filepath.Join(whySlowerDir, "ours-c16-499fda5df.pprof")
		if _, err := os.Stat(p1); err != nil {
			t.Skipf("499fda5df captures not present: %v", err)
		}
		var out, stderr bytes.Buffer
		if err := runDeltaCommand([]string{"-json", p1, filepath.Join(whySlowerDir, "ours-c1.pprof")}, &out, &stderr); err != nil {
			t.Fatalf("delta 499fda5df c1 failed: %v", err)
		}
		var rep DeltaReport
		if err := json.Unmarshal(out.Bytes(), &rep); err != nil {
			t.Fatal(err)
		}
		if want, ok := golden499["ours-c1-499fda5df"]; ok {
			got := rep.Arms[0].DecodeStep
			if got.Steps != want.DecodeStep.Steps || math.Abs(got.WallMS-want.DecodeStep.WallMS) > 0.01 {
				t.Errorf("ours-c1-499fda5df DecodeStep = %+v, want %+v", got, want.DecodeStep)
			}
		}
		out.Reset()
		stderr.Reset()
		if err := runDeltaCommand([]string{"-json", p16, filepath.Join(whySlowerDir, "ours-c16.pprof")}, &out, &stderr); err != nil {
			t.Fatalf("delta 499fda5df c16 failed: %v", err)
		}
	})
}

func TestAdviseBaselineWhySlower(t *testing.T) {
	checkAdvisePair := func(t *testing.T, basePath, targetPath string, isC1 bool) {
		t.Helper()
		outJSON := captureStdout(t, func() error {
			return runAdviseCommand([]string{"--format=json", "-baseline", basePath, targetPath})
		})
		var rep struct {
			Items []advise.Item `json:"items"`
		}
		if err := json.Unmarshal([]byte(outJSON), &rep); err != nil {
			t.Fatalf("unmarshal advise JSON: %v", err)
		}
		if len(rep.Items) < 3 {
			t.Fatalf("expected >= 3 findings, got %d: %+v", len(rep.Items), rep.Items)
		}

		if isC1 {
			// At c=1: top 3 findings must be attention_decode, idle (with profiler-asymmetry caveat), and rmsnorm.
			top3 := rep.Items[:3]
			wantOps := []string{"attention_decode", "idle", "rmsnorm"}
			for i, wantOp := range wantOps {
				if !strings.HasPrefix(top3[i].Finding, wantOp+" ") {
					t.Errorf("c=1 finding #%d = %q, want prefix %q", i+1, top3[i].Finding, wantOp+" ")
				}
				if !strings.Contains(top3[i].ActionableRecommendation, "ms/step") {
					t.Errorf("c=1 finding #%d recommendation missing ms/step delta: %q", i+1, top3[i].ActionableRecommendation)
				}
			}
			if !strings.Contains(strings.ToLower(top3[1].Finding), "profiler-asymmetry") &&
				!strings.Contains(strings.ToLower(top3[1].ActionableRecommendation), "profiler asymmetry") {
				t.Errorf("c=1 idle finding #2 missing profiler-asymmetry caveat: %q", top3[1].Finding)
			}
		} else {
			// At c=16: #1 finding must be attention_decode.
			if !strings.HasPrefix(rep.Items[0].Finding, "attention_decode ") {
				t.Errorf("c=16 finding #1 = %q, want attention_decode first", rep.Items[0].Finding)
			}
			if !strings.Contains(rep.Items[0].ActionableRecommendation, "CTAs") {
				t.Errorf("c=16 finding #1 recommendation missing CTA summary: %q", rep.Items[0].ActionableRecommendation)
			}
		}

		// Verify no "SM count / architecture not recorded" or speculative "pointwise fusion" findings appear.
		for _, item := range rep.Items {
			if strings.Contains(item.Finding, "SM count is not recorded") ||
				strings.Contains(item.Finding, "Device architecture is not recorded") {
				t.Errorf("unexpected missing-device finding: %s", item.Finding)
			}
			if strings.Contains(strings.ToLower(item.Finding), "pointwise fusion") ||
				strings.Contains(strings.ToLower(item.Finding), "pointwise kernel fusion") {
				t.Errorf("unexpected speculative pointwise fusion finding: %s", item.Finding)
			}
		}
	}

	// 1. Always run against committed trimmed real-step fixture under testdata/.
	t.Run("fixture", func(t *testing.T) {
		dir := t.TempDir()
		capPaths := materializeTrimmedFixtures(t, dir)
		checkAdvisePair(t, capPaths["vllm-c1"], capPaths["ours-c1"], true)
		checkAdvisePair(t, capPaths["vllm-c16"], capPaths["ours-c16"], false)
	})

	// 2. Always run against embedded synthetic captures.
	t.Run("synthetic", func(t *testing.T) {
		dir := t.TempDir()
		oursC1 := writeSyntheticEngineCapture(t, dir, "ours-c1", "ours", 1, 594, 172, 287, 0)
		vllmC1 := writeSyntheticEngineCapture(t, dir, "vllm-c1", "vllm", 1, 258, 81, 48, 0)
		checkAdvisePair(t, vllmC1, oursC1, true)

		oursC16 := writeSyntheticEngineCapture(t, dir, "ours-c16", "ours", 16, 2013, 192, 416, 0)
		vllmC16 := writeSyntheticEngineCapture(t, dir, "vllm-c16", "vllm", 16, 937, 84, 46, 0)
		checkAdvisePair(t, vllmC16, oursC16, false)
	})

	// 3. Run against full why-slower captures when CUDAPROF_WHYSLOWER_DIR is set.
	t.Run("why_slower_real", func(t *testing.T) {
		whySlowerDir := os.Getenv(whySlowerEnvVar)
		if whySlowerDir == "" {
			t.Skipf("skipping full-capture golden: %s not set", whySlowerEnvVar)
		}
		oursC1 := filepath.Join(whySlowerDir, "ours-c1.pprof")
		vllmC1 := filepath.Join(whySlowerDir, "vllm-c1.pprof")
		oursC16 := filepath.Join(whySlowerDir, "ours-c16.pprof")
		vllmC16 := filepath.Join(whySlowerDir, "vllm-c16.pprof")
		checkAdvisePair(t, vllmC1, oursC1, true)
		checkAdvisePair(t, vllmC16, oursC16, false)
	})
}

func writeServebenchJSON(t *testing.T, path string, tpotP50MS, itlP50MS float64, valid, contended bool, pc map[string]any) {
	t.Helper()
	pt := map[string]any{
		"valid": valid,
		"summary": map[string]any{
			"output_throughput": 90.0,
			"tpot": map[string]any{
				"mean": tpotP50MS / 1e3,
				"p50":  tpotP50MS / 1e3,
			},
			"itl": map[string]any{
				"p50": itlP50MS / 1e3,
				"p99": (itlP50MS + 0.2) / 1e3,
			},
			"ttft": map[string]any{
				"p50": 0.050,
			},
		},
	}
	if pc != nil {
		pt["prefix_cache"] = pc
	}
	doc := map[string]any{
		"schema":    "servebench/v1",
		"contended": contended,
		"points":    []any{pt},
	}
	data, err := json.MarshalIndent(doc, "", "  ")
	if err != nil {
		t.Fatalf("marshal servebench JSON: %v", err)
	}
	if err := os.WriteFile(path, data, 0644); err != nil {
		t.Fatalf("write %s: %v", path, err)
	}
}

func TestDeltaGapsOnFixture(t *testing.T) {
	dir := t.TempDir()
	capPaths := materializeTrimmedFixtures(t, dir)

	expectedRaw, err := os.ReadFile(filepath.Join("testdata", "whyslower_trimmed_expected.json"))
	if err != nil {
		t.Fatalf("read testdata/whyslower_trimmed_expected.json: %v", err)
	}
	var expected map[string]DeltaArm
	if err := json.Unmarshal(expectedRaw, &expected); err != nil {
		t.Fatalf("unmarshal testdata/whyslower_trimmed_expected.json: %v", err)
	}

	// Gap 1 & Gap 2: -uncaptured and 3-arm -servebench matching (by arm=file, positional files, and directory).
	t.Run("uncaptured_and_three_arm_servebench", func(t *testing.T) {
		sbDir := filepath.Join(dir, "results")
		if err := os.MkdirAll(sbDir, 0755); err != nil {
			t.Fatal(err)
		}
		// Use exact why-slower c=1 captured and uncaptured TPOT/ITL p50 values (adapted to trimmed fixture wall where needed).
		oursWall := expected["ours-c1"].DecodeStep.WallMS
		vllmWall := expected["vllm-c1"].DecodeStep.WallMS
		sglangWall := expected["sglang-c1"].DecodeStep.WallMS

		oursTiming := filepath.Join(sbDir, "ours-c1-timing.json")
		vllmTiming := filepath.Join(sbDir, "vllm-c1-timing.json")
		sglangTiming := filepath.Join(sbDir, "sglang-c1-timing.json")
		writeServebenchJSON(t, oursTiming, oursWall+0.007, oursWall, true, false, map[string]any{
			"required": true, "available": true, "metric": "llamaserver:prefix_cache_hits", "hits": 0, "queries": 0, "hit_rate": 0.0,
		})
		writeServebenchJSON(t, vllmTiming, vllmWall-0.002, vllmWall-0.008, true, false, map[string]any{
			"required": true, "available": true, "metric": "vllm:prefix_cache_hits_total", "hits": 0, "queries": 51200, "hit_rate": 0.0,
		})
		writeServebenchJSON(t, sglangTiming, sglangWall+0.001, sglangWall-0.005, true, false, map[string]any{
			"required": true, "available": true, "metric": "sglang:cached_tokens_total", "hits": 250, "queries": 51450, "hit_rate": 0.004859,
		})

		oursNocap := filepath.Join(sbDir, "ours-c1-nocap.json")
		vllmNocap := filepath.Join(sbDir, "vllm-c1-nocap.json")
		sglangNocap := filepath.Join(sbDir, "sglang-c1-nocap.json")
		oursBusy := expected["ours-c1"].DecodeStep.BusyMS
		vllmBusy := expected["vllm-c1"].DecodeStep.BusyMS
		sglangBusy := expected["sglang-c1"].DecodeStep.BusyMS
		writeServebenchJSON(t, oursNocap, oursBusy+0.063, oursBusy+0.058, true, false, nil)
		writeServebenchJSON(t, vllmNocap, vllmBusy+0.234, vllmBusy+0.226, true, false, nil)
		writeServebenchJSON(t, sglangNocap, sglangBusy+0.096, sglangBusy+0.089, true, false, nil)

		// Test with 3 explicit -servebench flags and 3 -uncaptured name=file flags.
		var textOut, textErr bytes.Buffer
		if err := runDeltaCommand([]string{
			"-servebench", oursTiming,
			"-servebench", vllmTiming,
			"-servebench", sglangTiming,
			"-uncaptured", "ours=" + oursNocap,
			"-uncaptured", "vllm=" + vllmNocap,
			"-uncaptured", "sglang=" + sglangNocap,
			capPaths["ours-c1"], capPaths["vllm-c1"], capPaths["sglang-c1"],
		}, &textOut, &textErr); err != nil {
			t.Fatalf("runDeltaCommand text failed: %v\nstderr: %s", err, textErr.String())
		}
		txt := textOut.String()
		// Gap 2 check: all three arms must have itl_p50 cross-check printed in validity block!
		if c := strings.Count(txt, "itl_p50="); c != 3 {
			t.Errorf("expected itl_p50= for all 3 arms in validity block, got %d in:\n%s", c, txt)
		}
		// Gap 1 check: capture cost table printed with uncaptured idle ~0.058 ms/step for ours.
		if !strings.Contains(txt, "capture cost (captured vs uncaptured servebench, ms/step):") {
			t.Errorf("expected capture cost table in text output:\n%s", txt)
		}
		if !strings.Contains(txt, "0.058") {
			t.Errorf("expected measured uncaptured idle ~0.058 ms/step in capture cost table:\n%s", txt)
		}

		// Also verify JSON report with comma-separated positional -servebench and directory -uncaptured.
		var jsonOut, jsonErr bytes.Buffer
		if err := runDeltaCommand([]string{
			"-json",
			"-servebench", strings.Join([]string{oursTiming, vllmTiming, sglangTiming}, ","),
			"-uncaptured", sbDir,
			capPaths["ours-c1"], capPaths["vllm-c1"], capPaths["sglang-c1"],
		}, &jsonOut, &jsonErr); err != nil {
			t.Fatalf("runDeltaCommand json failed: %v", err)
		}
		var rep DeltaReport
		if err := json.Unmarshal(jsonOut.Bytes(), &rep); err != nil {
			t.Fatalf("unmarshal DeltaReport: %v", err)
		}
		for _, arm := range rep.Arms {
			if arm.DecodeStep.Servebench == nil {
				t.Errorf("arm %s missing Servebench in 3-file run", arm.Name)
			}
			if arm.Uncaptured == nil {
				t.Errorf("arm %s missing Uncaptured in run", arm.Name)
			}
		}
		if math.Abs(rep.Arms[0].Uncaptured.UncapturedIdleMS-0.058) > 0.001 {
			t.Errorf("ours UncapturedIdleMS = %.4f, want ~0.058", rep.Arms[0].Uncaptured.UncapturedIdleMS)
		}
		if rep.Arms[0].Uncaptured.CaptureCostWallMS <= 0.15 {
			t.Errorf("ours CaptureCostWallMS = %.4f, want > 0.15 ms/step", rep.Arms[0].Uncaptured.CaptureCostWallMS)
		}
	})

	// Gap 3: Validity block prefix-cache hit check and contention check from servebench JSON and /metrics.
	t.Run("validity_prefix_cache_and_contention", func(t *testing.T) {
		oursWall := expected["ours-c1"].DecodeStep.WallMS
		vllmWall := expected["vllm-c1"].DecodeStep.WallMS

		// 3a. Prefix cache hits > 0 in servebench JSON marks comparison UNTRUSTED.
		badPCFile := filepath.Join(dir, "vllm-bad-pc.json")
		writeServebenchJSON(t, badPCFile, vllmWall, vllmWall, true, false, map[string]any{
			"required": true, "available": true, "metric": "vllm:prefix_cache_hits_total",
			"hits": 12800, "queries": 51200, "hit_rate": 0.25,
		})
		cleanOursFile := filepath.Join(dir, "ours-clean.json")
		writeServebenchJSON(t, cleanOursFile, oursWall, oursWall, true, false, map[string]any{
			"required": true, "available": true, "metric": "llamaserver:prefix_cache_hits",
			"hits": 0, "queries": 0, "hit_rate": 0.0,
		})

		var out, stderr bytes.Buffer
		err := runDeltaCommand([]string{
			"-json",
			"-servebench", "ours=" + cleanOursFile,
			"-servebench", "vllm=" + badPCFile,
			capPaths["ours-c1"], capPaths["vllm-c1"],
		}, &out, &stderr)
		if err == nil {
			t.Fatalf("expected non-zero exit when prefix_cache hits > 0, got nil")
		}
		var rep DeltaReport
		if uErr := json.Unmarshal(out.Bytes(), &rep); uErr != nil {
			t.Fatalf("unmarshal report: %v", uErr)
		}
		if rep.Trusted || rep.Validity.Captures[1].Checks["prefix_cache"] {
			t.Errorf("expected Trusted=false and prefix_cache=false, got Trusted=%v checks=%+v",
				rep.Trusted, rep.Validity.Captures[1].Checks)
		}

		// 3b. Contended flag in servebench JSON marks comparison UNTRUSTED.
		contendedFile := filepath.Join(dir, "ours-contended.json")
		writeServebenchJSON(t, contendedFile, oursWall, oursWall, true, true, nil)
		cleanVllmFile := filepath.Join(dir, "vllm-clean.json")
		writeServebenchJSON(t, cleanVllmFile, vllmWall, vllmWall, true, false, nil)

		out.Reset()
		stderr.Reset()
		err = runDeltaCommand([]string{
			"-json",
			"-servebench", "ours=" + contendedFile,
			"-servebench", "vllm=" + cleanVllmFile,
			capPaths["ours-c1"], capPaths["vllm-c1"],
		}, &out, &stderr)
		if err == nil {
			t.Fatalf("expected non-zero exit when servebench contended=true, got nil")
		}
		if uErr := json.Unmarshal(out.Bytes(), &rep); uErr != nil {
			t.Fatalf("unmarshal report: %v", uErr)
		}
		if rep.Trusted || !rep.Validity.Captures[0].Contended || rep.Validity.Captures[0].Checks["uncontended"] {
			t.Errorf("expected Trusted=false and Contended=true, got Trusted=%v Contended=%v checks=%+v",
				rep.Trusted, rep.Validity.Captures[0].Contended, rep.Validity.Captures[0].Checks)
		}

		// 3c. Prometheus /metrics before/after scrape fallback detects prefix cache hits.
		logsDir := filepath.Join(dir, "logs")
		if err := os.MkdirAll(logsDir, 0755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(logsDir, "vllm-c1.metrics-before.txt"),
			[]byte("vllm:prefix_cache_hits_total 10\nvllm:prefix_cache_queries_total 100\n"), 0644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(logsDir, "vllm-c1.metrics-after.txt"),
			[]byte("vllm:prefix_cache_hits_total 510\nvllm:prefix_cache_queries_total 1100\n"), 0644); err != nil {
			t.Fatal(err)
		}
		out.Reset()
		stderr.Reset()
		err = runDeltaCommand([]string{
			"-json",
			"-servebench", "ours=" + cleanOursFile,
			"-servebench", "vllm=" + cleanVllmFile,
			capPaths["ours-c1"], capPaths["vllm-c1"],
		}, &out, &stderr)
		if err == nil {
			t.Fatalf("expected non-zero exit when /metrics logs show prefix cache hits, got nil")
		}
		_ = os.RemoveAll(logsDir)
	})

	// Gap 4: c=16 prefill table marks token grids as not comparable and reports us/tok alongside ms/step.
	t.Run("c16_prefill_not_comparable_and_us_per_tok", func(t *testing.T) {
		var textOut, textErr bytes.Buffer
		if err := runDeltaCommand([]string{
			capPaths["ours-c16"], capPaths["vllm-c16"], capPaths["sglang-c16"],
		}, &textOut, &textErr); err != nil {
			t.Fatalf("runDeltaCommand c16 text failed: %v", err)
		}
		txt := textOut.String()
		wantBanner := "[not comparable: token grids differ (ours=384, vllm=2048, sglang=456)]"
		if !strings.Contains(txt, wantBanner) {
			t.Errorf("expected c16 prefill table to contain %q, got:\n%s", wantBanner, txt)
		}
		if !strings.Contains(txt, "us/tok)") {
			t.Errorf("expected c16 prefill table to report us/tok alongside ms/step, got:\n%s", txt)
		}

		var jsonOut, jsonErr bytes.Buffer
		if err := runDeltaCommand([]string{
			"-json",
			capPaths["ours-c16"], capPaths["vllm-c16"], capPaths["sglang-c16"],
		}, &jsonOut, &jsonErr); err != nil {
			t.Fatalf("runDeltaCommand c16 json failed: %v", err)
		}
		var rep DeltaReport
		if err := json.Unmarshal(jsonOut.Bytes(), &rep); err != nil {
			t.Fatalf("unmarshal DeltaReport: %v", err)
		}
		if rep.PrefillComparable {
			t.Errorf("expected c16 PrefillComparable=false, got true")
		}
		if len(rep.PrefillWaterfall) == 0 {
			t.Fatalf("expected non-empty PrefillWaterfall on c16")
		}
		for _, arm := range rep.Arms {
			if arm.Prefill == nil {
				t.Fatalf("arm %s missing Prefill", arm.Name)
			}
			if arm.Prefill.Comparable {
				t.Errorf("arm %s Prefill.Comparable = true, want false", arm.Name)
			}
			if arm.Prefill.USToken <= 0 {
				t.Errorf("arm %s Prefill.USToken = %.2f, want > 0", arm.Name, arm.Prefill.USToken)
			}
		}
		// Verify wall row us/tok matches MS * 1000 / TokenGrid on each arm.
		wallRow := rep.PrefillWaterfall[0]
		if math.Abs(wallRow.USTokenByArm["ours"]-73.38) > 0.05 ||
			math.Abs(wallRow.USTokenByArm["vllm"]-47.11) > 0.05 ||
			math.Abs(wallRow.USTokenByArm["sglang"]-175.44) > 0.05 {
			t.Errorf("c16 prefill wall USTokenByArm = %+v, want ours=73.38 vllm=47.11 sglang=175.44", wallRow.USTokenByArm)
		}
	})

	// Gap 5: grouped "gemm (all five)" row in cudaprof delta and cudaprof iterations -ops.
	t.Run("gemm_all_five_grouping", func(t *testing.T) {
		var jsonOut, jsonErr bytes.Buffer
		if err := runDeltaCommand([]string{
			"-json",
			capPaths["ours-c1"], capPaths["vllm-c1"], capPaths["sglang-c1"],
		}, &jsonOut, &jsonErr); err != nil {
			t.Fatalf("runDeltaCommand c1 json failed: %v", err)
		}
		var rep DeltaReport
		if err := json.Unmarshal(jsonOut.Bytes(), &rep); err != nil {
			t.Fatalf("unmarshal DeltaReport: %v", err)
		}
		for _, arm := range rep.Arms {
			ops := arm.DecodeStep.Ops
			wantSum := round4(ops["gemm_qkv"] + ops["gemm_o"] + ops["gemm_gate_up"] + ops["gemm_down"] + ops["lm_head"])
			if math.Abs(arm.DecodeStep.GemmAllFiveMS-wantSum) > 0.0005 {
				t.Errorf("arm %s DecodeStep.GemmAllFiveMS = %.4f, want sum %.4f", arm.Name, arm.DecodeStep.GemmAllFiveMS, wantSum)
			}
			if arm.Prefill != nil {
				pOps := arm.Prefill.Ops
				wantPreSum := round4(pOps["gemm_qkv"] + pOps["gemm_o"] + pOps["gemm_gate_up"] + pOps["gemm_down"] + pOps["lm_head"])
				if math.Abs(arm.Prefill.GemmAllFiveMS-wantPreSum) > 0.0005 {
					t.Errorf("arm %s Prefill.GemmAllFiveMS = %.4f, want sum %.4f", arm.Name, arm.Prefill.GemmAllFiveMS, wantPreSum)
				}
			}
		}
		foundDecGemm5 := false
		for _, row := range rep.DecodeWaterfall {
			if row.Metric == gemmAllFiveMetric {
				foundDecGemm5 = true
				if math.Abs(row.MeanByArm["ours"]-rep.Arms[0].DecodeStep.GemmAllFiveMS) > 0.0001 {
					t.Errorf("DecodeWaterfall gemm (all five) ours = %.4f, want %.4f", row.MeanByArm["ours"], rep.Arms[0].DecodeStep.GemmAllFiveMS)
				}
			}
		}
		if !foundDecGemm5 {
			t.Errorf("DecodeWaterfall missing %q row", gemmAllFiveMetric)
		}

		// Also verify cudaprof iterations -ops prints "gemm (all five)" when positional GEMM ops are present.
		opsFile := filepath.Join(dir, "positional_gemm_ops.txt")
		if err := os.WriteFile(opsFile, []byte("gemvx gemm_gate_up\nServeEmbed embedding\nServeRMSNorm rmsnorm\nServeAttention attention_decode\n"), 0644); err != nil {
			t.Fatal(err)
		}
		var iterOut bytes.Buffer
		if err := runIterationsCommand([]string{"-iteration-marker=ServeEmbed", "-skip-iterations=2", "-ops=" + opsFile, capPaths["ours-c1"]}, &iterOut); err != nil {
			t.Fatalf("runIterationsCommand failed: %v", err)
		}
		if !strings.Contains(iterOut.String(), gemmAllFiveMetric) {
			t.Errorf("expected %q in iterations -ops output:\n%s", gemmAllFiveMetric, iterOut.String())
		}
	})
}

func TestDeltaOTLPIncludesNCUJoinedAttributes(t *testing.T) {
	dir := t.TempDir()
	oursC1 := writeSyntheticEngineCapture(t, dir, "ours-c1", "ours", 1, 594, 172, 287, 0)
	vllmC1 := writeSyntheticEngineCapture(t, dir, "vllm-c1", "vllm", 1, 258, 81, 48, 0)

	ncuDir := filepath.Join(dir, "ncu")
	if err := os.MkdirAll(ncuDir, 0755); err != nil {
		t.Fatal(err)
	}
	countersCSV := strings.Join([]string{
		"ID,Kernel Name,Grid Size,Block Size,gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sector_hit_rate.pct,sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,launch__registers_per_thread",
		",,,,usecond,Mbyte,Mbyte,%,%,%,%,register/thread",
		"0,ServeAttention,\"(8, 1, 1)\",\"(256, 1, 1)\",20.0,1.2,0.2,34.5,18.2,29.8,42.5,56",
	}, "\n") + "\n"
	if err := os.WriteFile(filepath.Join(ncuDir, "ours-c1-counters.csv"), []byte(countersCSV), 0644); err != nil {
		t.Fatal(err)
	}

	var gzBuf bytes.Buffer
	gz := gzip.NewWriter(&gzBuf)
	srcCSV := strings.Join([]string{
		"Kernel Name,ServeAttention",
		"Address,Source,Warp Stall Sampling (All Samples),Instructions Executed,# Samples,stall_long_sb,stall_short_sb",
		"0x0000,MOV R1 c[0x0][0x28],2,100,2,0,0",
		"0x0040,\"LDG.E.128 R8, [R2.64]\",48,100,48,42,6",
	}, "\n") + "\n"
	if _, err := gz.Write([]byte(srcCSV)); err != nil {
		t.Fatal(err)
	}
	if err := gz.Close(); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(ncuDir, "ours-c1-counters.source.csv.gz"), gzBuf.Bytes(), 0644); err != nil {
		t.Fatal(err)
	}

	otlpPath := filepath.Join(dir, "ncu_spans.jsonl")
	var out, stderr bytes.Buffer
	if err := runDeltaCommand([]string{
		"-json",
		"-ncu", ncuDir,
		"-otlp-file", otlpPath,
		oursC1, vllmC1,
	}, &out, &stderr); err != nil {
		t.Fatalf("runDeltaCommand with -ncu -otlp-file failed: %v\nstderr: %s", err, stderr.String())
	}

	rawSpans, err := os.ReadFile(otlpPath)
	if err != nil {
		t.Fatalf("read %s: %v", otlpPath, err)
	}
	var foundAttnSpan bool
	for _, line := range strings.Split(strings.TrimSpace(string(rawSpans)), "\n") {
		if line == "" {
			continue
		}
		var sp deltaOTLPSpan
		if err := json.Unmarshal([]byte(line), &sp); err != nil {
			t.Fatalf("unmarshal span line: %v", err)
		}
		if sp.Name != "ServeAttention" {
			continue
		}
		foundAttnSpan = true
		// 1.2 + 0.2 MB in 20 us is 70 GB/s, 26.76% of the L4's 261.6 GB/s
		// (the synthetic capture's device); the rest are the CSV's values.
		for key, want := range map[string]float64{
			"achieved_gbps":          70,
			"pct_mem_ceiling":        26.76,
			"dram_throughput_pct":    29.8,
			"sm_throughput_pct":      18.2,
			"l2_hit_rate_pct":        34.5,
			"achieved_occupancy_pct": 42.5,
			"registers_per_thread":   56,
		} {
			if got, ok := sp.Attrs[key].(float64); !ok || got != want {
				t.Errorf("ServeAttention %s = %v, want %v", key, sp.Attrs[key], want)
			}
		}
		if got := sp.Attrs["bound"]; got != "memory_bound" {
			t.Errorf("ServeAttention bound = %v, want memory_bound", got)
		}
		// Stall reasons: long_sb 0+42, short_sb 0+6 of 48 stall samples.
		if got, want := fmt.Sprint(sp.Attrs["stall_shares_pct"]), "map[long_scoreboard:87.5 short_scoreboard:12.5]"; got != want {
			t.Errorf("ServeAttention stall_shares_pct = %s, want %s", got, want)
		}
		// sass_hot: the LDG at +0x40 holds 48 of the 50 warp-stall samples,
		// mostly long scoreboard; the MOV at +0x0 holds 2 and no stall
		// reason.
		if got, want := fmt.Sprint(sp.Attrs["sass_hot"]), "[map[pc_offset:0x40 sample_share_pct:96 samples:48 sass:LDG.E.128 R8, [R2.64] stall_reason:long_scoreboard] map[pc_offset:0x0 sample_share_pct:4 samples:2 sass:MOV R1 c[0x0][0x28]]]"; got != want {
			t.Errorf("ServeAttention sass_hot =\n%s\nwant\n%s", got, want)
		}
		for _, reqKey := range []string{"achieved_gbps", "pct_mem_ceiling", "bound", "sass_hot", "dram_throughput_pct", "sm_throughput_pct", "stall_shares_pct"} {
			if _, ok := sp.Attrs[reqKey]; !ok {
				t.Errorf("ServeAttention span missing NCUJoined attribute %q in %+v", reqKey, sp.Attrs)
			}
		}
		break
	}
	if !foundAttnSpan {
		t.Fatal("did not find ServeAttention kernel span in OTLP output")
	}
}

func TestDeltaGateRegressed(t *testing.T) {
	tests := []struct {
		name                       string
		deltaMS, pairedMS, floorMS float64
		p                          float64
		want                       bool
	}{
		{"regression", 0.5, 0.4, 0.1, 0.01, true},
		{"arm delta within floor", 0.1, 0.4, 0.1, 0.01, false},
		{"paired median within floor", 0.5, 0.1, 0.1, 0.01, false},
		{"paired median faster", 0.5, -0.4, 0.1, 0.01, false},
		{"not significant", 0.5, 0.4, 0.1, 0.05, false},
		{"zero floor", 0.01, 0.01, 0, 0.04, true},
	}
	for _, tt := range tests {
		if got := gateRegressed(tt.deltaMS, tt.pairedMS, tt.floorMS, tt.p); got != tt.want {
			t.Errorf("%s: gateRegressed = %v, want %v", tt.name, got, tt.want)
		}
	}
}

func TestDeltaGateABBARegressionAndSpills(t *testing.T) {
	dir := t.TempDir()

	// 1. A/A noise-floor pair: identical / noise-floor captures must exit 0 under -gate.
	t.Run("aa_noise_floor_passes_exit_0", func(t *testing.T) {
		a1 := writeSyntheticEngineCapture(t, dir, "ours-a1", "ours", 1, 260, 80, 48, 0)
		a2 := writeSyntheticEngineCapture(t, dir, "ours-a2", "ours", 1, 260, 80, 48, 0)
		var out, stderr bytes.Buffer
		if err := runDeltaCommand([]string{"-json", "-gate", "base=" + a1, "target=" + a2}, &out, &stderr); err != nil {
			t.Fatalf("expected -gate to pass (exit 0) on A/A noise-floor pair, got: %v", err)
		}
		var rep DeltaReport
		if err := json.Unmarshal(out.Bytes(), &rep); err != nil {
			t.Fatal(err)
		}
		if rep.Gate == nil || !rep.Gate.Passed {
			t.Fatalf("expected Gate.Passed=true on A/A pair, got %+v", rep.Gate)
		}
	})

	// 2. Category with >= 5% step share regressing with ABBA sign-test p < 0.05 beyond A/A noise floor exits 3.
	t.Run("category_ge_5pct_abba_regression_exits_3", func(t *testing.T) {
		baseCap := writeSyntheticEngineCapture(t, dir, "ours-fast", "ours", 1, 258, 81, 48, 0)
		regressedCap := writeSyntheticEngineCapture(t, dir, "ours-slow", "ours", 1, 594, 172, 48, 0)

		var out, stderr bytes.Buffer
		err := runDeltaCommand([]string{"-json", "-gate", "target=" + regressedCap, "base=" + baseCap}, &out, &stderr)
		if err == nil {
			t.Fatal("expected -gate to fail with exit code 3 on >= 5% share ABBA regression, got nil")
		}
		var ec *exitCodeError
		if !errors.As(err, &ec) || ec.Code != 3 {
			t.Fatalf("expected exitCodeError{Code: 3}, got %T: %v", err, err)
		}
		var rep DeltaReport
		if uErr := json.Unmarshal(out.Bytes(), &rep); uErr != nil {
			t.Fatalf("unmarshal report: %v", uErr)
		}
		if rep.Gate == nil || rep.Gate.Passed || len(rep.Gate.Regressions) == 0 {
			t.Fatalf("expected Gate.Passed=false with regressions, got %+v", rep.Gate)
		}
		foundAttn := false
		for _, r := range rep.Gate.Regressions {
			if r.Metric == "attention_decode" {
				foundAttn = true
				if r.StepSharePct < 5.0 || r.ABBASignTestP >= 0.05 {
					t.Errorf("unexpected regression stats for attention_decode: %+v", r)
				}
			}
		}
		if !foundAttn {
			t.Errorf("expected attention_decode in Gate.Regressions, got %+v", rep.Gate.Regressions)
		}
	})

	// 2b. A consistent attention slowdown far inside its step-to-step spread:
	// every ABBA pair is slower, so the sign test alone would call it, but
	// the A/A floor (the arms' IQR) bounds it and -gate must pass.
	t.Run("regression_within_aa_floor_exits_0", func(t *testing.T) {
		alternating := func(lo, hi int64) func(int) int64 {
			return func(step int) int64 {
				if step%2 == 0 {
					return lo
				}
				return hi
			}
		}
		baseCap := writeSyntheticEngineCaptureSteps(t, dir, "ours-noisy-base", "ours", 1, alternating(600, 1000), 80, 48, 0, nil, nil)
		targetCap := writeSyntheticEngineCaptureSteps(t, dir, "ours-noisy-target", "ours", 1, alternating(620, 1020), 80, 48, 0, nil, nil)
		var out, stderr bytes.Buffer
		if err := runDeltaCommand([]string{"-json", "-gate", "target=" + targetCap, "base=" + baseCap}, &out, &stderr); err != nil {
			t.Fatalf("-gate failed on a regression within the A/A floor: %v\n%s", err, out.String())
		}
		var rep DeltaReport
		if err := json.Unmarshal(out.Bytes(), &rep); err != nil {
			t.Fatal(err)
		}
		if rep.Gate == nil || !rep.Gate.Passed || len(rep.Gate.Regressions) != 0 {
			t.Fatalf("Gate = %+v, want passed with no regressions", rep.Gate)
		}
	})

	// 3. Kernel introducing STL / LDL (RoleLocalMem) spills exits 3 under -gate even without timing regression.
	t.Run("stl_ldl_spill_exits_3", func(t *testing.T) {
		cleanCap := writeSyntheticEngineCapture(t, dir, "ours-clean-sass", "ours", 1, 260, 80, 48, 0)
		f, err := os.Open(cleanCap)
		if err != nil {
			t.Fatal(err)
		}
		cap, err := cudacapture.Read(f)
		f.Close()
		if err != nil {
			t.Fatal(err)
		}
		spillSASS := []byte("\t.headerflags\t@\"EF_CUDA_SM90\"\n\t.section\t.text.ServeAttention4,\"ax\",@progbits\n.text.ServeAttention4:\n        /*0000*/                   MOV R1, c[0x0][0x28] ;\n        /*0010*/                   STL [R1+0x10], R2 ;\n        /*0020*/                   LDL R3, [R1+0x10] ;\n        /*0030*/                   EXIT ;\n")
		cap.Files["kernels.sass"] = spillSASS
		cap.Profile.Comments = nil
		spillCap := filepath.Join(dir, "ours-spill-sass.pprof")
		outF, err := os.Create(spillCap)
		if err != nil {
			t.Fatal(err)
		}
		if err := cudacapture.Write(outF, cap); err != nil {
			outF.Close()
			t.Fatal(err)
		}
		outF.Close()

		var out, stderr bytes.Buffer
		err = runDeltaCommand([]string{"-json", "-gate", "target=" + spillCap, "base=" + cleanCap}, &out, &stderr)
		if err == nil {
			t.Fatal("expected -gate to fail with exit code 3 on STL/LDL spill, got nil")
		}
		var ec *exitCodeError
		if !errors.As(err, &ec) || ec.Code != 3 {
			t.Fatalf("expected exitCodeError{Code: 3}, got %T: %v", err, err)
		}
		var rep DeltaReport
		if uErr := json.Unmarshal(out.Bytes(), &rep); uErr != nil {
			t.Fatalf("unmarshal report: %v", uErr)
		}
		if rep.Gate == nil || rep.Gate.Passed || len(rep.Gate.SpillViolations) == 0 {
			t.Fatalf("expected Gate.Passed=false with SpillViolations, got %+v", rep.Gate)
		}
	})
}

// TestDeltaChecksCanFail requires every per-capture validity check of a
// clean report to have a capture that fails it while steps were still
// found. A check no capture can fail guards nothing, and one that fails only
// when no step matched the marker adds nothing to kernels_present.
func TestDeltaChecksCanFail(t *testing.T) {
	dir := t.TempDir()
	vllm := writeSyntheticEngineCapture(t, dir, "vllm-c1", "vllm", 1, 258, 81, 48, 0)
	ours := func(name string, mutateRecs func([]rec) []rec, mutateStatus func(map[string]any)) string {
		return writeMutatedEngineCapture(t, dir, name, "ours", 1, 594, 172, 287, 0, mutateRecs, mutateStatus)
	}
	renameKernel := func(from, to string) func([]rec) []rec {
		return func(rs []rec) []rec {
			for i := range rs {
				if rs[i].name == from {
					rs[i].name = to
				}
			}
			return rs
		}
	}
	var kept []string
	for _, line := range strings.Split(defaultDeltaOpsText, "\n") {
		if !strings.HasSuffix(strings.TrimSpace(line), " gemm") {
			kept = append(kept, line)
		}
	}
	brokenOps := filepath.Join(dir, "broken_ops.txt")
	if err := os.WriteFile(brokenOps, []byte(strings.Join(kept, "\n")+"\n"), 0644); err != nil {
		t.Fatal(err)
	}
	contended := filepath.Join(dir, "contended.json")
	writeServebenchJSON(t, contended, 11.35, 11.35, true, true, nil)

	tests := []struct {
		check string
		args  []string
	}{
		{"capture_complete", []string{writeSyntheticEngineCapture(t, dir, "ours-dropped", "ours", 1, 594, 172, 287, 7)}},
		{"hw_trace", []string{ours("ours-hw", nil, func(st map[string]any) {
			st["hw_trace"] = map[string]any{"requested": true, "active": false}
		})}},
		{"kernels_present", []string{"-marker", "ours=^NoSuchKernel$", ours("ours-marker", nil, nil)}},
		{"kernel_fields_present", []string{ours("ours-noname", renameKernel("ServeSwiGLU", ""), nil)}},
		{"wall_crosscheck", []string{ours("ours-overrun", func(rs []rec) []rec {
			// The sampling kernel runs past the next step's marker.
			for i := range rs {
				if rs[i].name == "ServeArgmax" {
					rs[i].end += 400_000
				}
			}
			return rs
		}, nil)}},
		{"ops_sum", []string{ours("ours-overlap", func(rs []rec) []rec {
			// A second stream runs a copy of each down GEMM under the
			// first, so op time exceeds busy time.
			var out []rec
			for _, r := range rs {
				out = append(out, r)
				if r.name == "void internal::gemvx::kernel<int, int>(int)" && r.end-r.start == 2_195_000 {
					r.stream = 2
					out = append(out, r)
				}
			}
			return out
		}, nil)}},
		{"ops_unmatched", []string{"-ops", brokenOps, ours("ours-ops", nil, nil)}},
		{"uncontended", []string{"-servebench", "ours-sb=" + contended, ours("ours-sb", nil, nil)}},
	}
	covered := make(map[string]bool)
	for _, tt := range tests {
		covered[tt.check] = true
		t.Run(tt.check, func(t *testing.T) {
			rep, _ := runDeltaJSON(t, append(append([]string{"-allow-untrusted"}, tt.args...), vllm)...)
			c := rep.Validity.Captures[0]
			if ok, present := c.Checks[tt.check]; !present || ok {
				t.Fatalf("Checks[%s] = %v (present %v), want false; checks %v", tt.check, ok, present, c.Checks)
			}
			if tt.check != "kernels_present" && !c.Checks["kernels_present"] {
				t.Fatalf("Checks[kernels_present] = false: %s failed only because no step was found", tt.check)
			}
		})
	}

	rep, err := runDeltaJSON(t, ours("ours-clean", nil, nil), vllm)
	if err != nil || !rep.Trusted {
		t.Fatalf("clean report: err %v, failures %v", err, rep.Validity.Failures)
	}
	for check := range rep.Validity.Captures[0].Checks {
		if !covered[check] {
			t.Errorf("no capture fails check %s", check)
		}
	}
}

// TestDeltaServebenchWallMatch checks that the servebench gate compares the
// median step wall with ITL p50, and refuses a point with no ITL p50.
func TestDeltaServebenchWallMatch(t *testing.T) {
	dir := t.TempDir()
	vllm := writeSyntheticEngineCapture(t, dir, "vllm-c1", "vllm", 1, 258, 81, 48, 0)
	// One steady decode step waits 5 ms longer, which moves the mean step
	// wall by several percent and leaves the median where it was.
	ours := writeMutatedEngineCapture(t, dir, "ours-sb", "ours", 1, 594, 172, 287, 0, func(rs []rec) []rec {
		markers := 0
		for i := range rs {
			if rs[i].name == "ServeEmbed" {
				markers++
			}
			if markers > 21 {
				rs[i].start += 5_000_000
				rs[i].end += 5_000_000
			}
		}
		return rs
	}, nil)
	rep, err := runDeltaJSON(t, ours, vllm)
	if err != nil {
		t.Fatalf("delta without servebench: %v", err)
	}
	d := rep.Arms[0].DecodeStep
	if d.WallMS < d.Median.WallMS*1.02 {
		t.Fatalf("mean wall %.4f ms within 2%% of median %.4f ms; the fixture does not separate them", d.WallMS, d.Median.WallMS)
	}

	tests := []struct {
		name      string
		itlP50MS  float64
		wantMatch bool
		wantFail  string
	}{
		{"median", d.Median.WallMS, true, ""},
		{"mean", d.WallMS, false, "servebench ITL p50 mismatch"},
		{"missing", 0, false, "servebench point has no itl p50"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			sb := filepath.Join(dir, tt.name+".json")
			writeServebenchJSON(t, sb, tt.itlP50MS, tt.itlP50MS, true, false, nil)
			rep, _ := runDeltaJSON(t, "-allow-untrusted", "-servebench", "ours-sb="+sb, ours, vllm)
			c := rep.Validity.Captures[0]
			if c.Valid != tt.wantMatch {
				t.Errorf("Valid = %v, want %v; failures %v", c.Valid, tt.wantMatch, c.Failures)
			}
			if tt.wantMatch != c.Checks["servebench_wall_match"] {
				t.Errorf("Checks[servebench_wall_match] = %v, want %v", c.Checks["servebench_wall_match"], tt.wantMatch)
			}
			if tt.wantFail != "" && !strings.Contains(strings.Join(c.Failures, "\n"), tt.wantFail) {
				t.Errorf("failures %q do not contain %q", c.Failures, tt.wantFail)
			}
		})
	}
}

// setPrefillGrids rewrites the token-grid kernel of the steps at the given
// indices: grid 0 makes a prefill step decode at c=1, and a distinct grid
// above 1 makes a decode step a prefill without changing the mode.
func setPrefillGrids(tokenKernel string, grids map[int]uint32) func([]rec) []rec {
	return func(rs []rec) []rec {
		step := -1
		for i := range rs {
			if rs[i].name != tokenKernel || rs[i].config == nil {
				continue
			}
			step++
			if g, ok := grids[step]; ok {
				c := *rs[i].config
				c.Grid[0] = g
				rs[i].config = &c
			}
		}
		return rs
	}
}

// TestDeltaWarmupComparable checks that arms whose warm-up rules differ are
// marked not comparable and held by -gate.
func TestDeltaWarmupComparable(t *testing.T) {
	dir := t.TempDir()
	ours := writeSyntheticEngineCapture(t, dir, "ours-c1", "ours", 1, 594, 172, 287, 0)
	vllm := writeSyntheticEngineCapture(t, dir, "vllm-c1", "vllm", 1, 258, 81, 48, 0)
	// Three of the six prefills become decode steps, too few to skip four.
	vllmFew := writeMutatedEngineCapture(t, dir, "vllm-few", "vllm", 1, 258, 81, 48, 0,
		setPrefillGrids("void vllm::reshape_and_cache_flash_kernel<__nv_bfloat16>(int)", map[int]uint32{0: 1, 2: 1, 4: 1}), nil)

	rep, err := runDeltaJSON(t, ours, vllm)
	if err != nil {
		t.Fatalf("delta: %v", err)
	}
	if !rep.WindowComparable || rep.WindowNote != "" {
		t.Errorf("same rules: WindowComparable = %v, note %q; want true", rep.WindowComparable, rep.WindowNote)
	}
	for _, a := range rep.Arms {
		if a.WarmupRule != warmupSkipPrefills {
			t.Errorf("arm %s WarmupRule = %q, want %q", a.Name, a.WarmupRule, warmupSkipPrefills)
		}
	}

	rep, _ = runDeltaJSON(t, "-gate", ours, vllmFew)
	if got := rep.Arms[1].WarmupRule; got != warmupTooFewPrefills {
		t.Fatalf("vllm-few WarmupRule = %q, want %q", got, warmupTooFewPrefills)
	}
	if rep.WindowComparable || !strings.Contains(rep.WindowNote, "warm-up rules differ") {
		t.Errorf("mixed rules: WindowComparable = %v, note %q; want false", rep.WindowComparable, rep.WindowNote)
	}
	if rep.PrefillComparable {
		t.Errorf("mixed rules: PrefillComparable = true, want false")
	}
	if rep.Gate == nil || rep.Gate.Passed || !strings.HasPrefix(rep.Gate.Summary, "HOLD") {
		t.Errorf("mixed rules: gate %+v, want a HOLD", rep.Gate)
	}
}

// TestDeltaPrefillSelection checks that every arm compares a prefill step
// chosen by the same rule.
func TestDeltaPrefillSelection(t *testing.T) {
	dir := t.TempDir()
	// Ten more decode steps become prefills, each with its own grid so the
	// decode grid stays the mode: 12 prefills remain after warm-up.
	grids := make(map[int]uint32)
	for _, step := range []int{1, 3, 5, 7, 9, 11, 16, 18, 20, 22} {
		grids[step] = uint32(300 + step)
	}
	ours := writeMutatedEngineCapture(t, dir, "ours-many", "ours", 1, 594, 172, 287, 0, setPrefillGrids("ServeRoPEStore", grids), nil)
	vllm := writeSyntheticEngineCapture(t, dir, "vllm-c1", "vllm", 1, 258, 81, 48, 0)

	rep, err := runDeltaJSON(t, ours, vllm)
	if err != nil {
		t.Fatalf("delta: %v", err)
	}
	if n := rep.Arms[0].Prefill.PrefillsInWindow; n <= 10 {
		t.Fatalf("ours has %d prefills in window, want more than 10", n)
	}
	for _, a := range rep.Arms {
		if a.Prefill.Selection != "median token grid" {
			t.Errorf("arm %s prefill selection %q (index %d), want median token grid", a.Name, a.Prefill.Selection, a.Prefill.PrefillIndex)
		}
	}

	// An index only one arm holds selects different rules.
	rep, err = runDeltaJSON(t, "-prefill-index", "5", ours, vllm)
	if err != nil {
		t.Fatalf("delta: %v", err)
	}
	if rep.Arms[0].Prefill.Selection != "index 5" || rep.Arms[1].Prefill.Selection != "median token grid" {
		t.Fatalf("selections %q, %q; want index 5, median token grid", rep.Arms[0].Prefill.Selection, rep.Arms[1].Prefill.Selection)
	}
	if rep.PrefillComparable || !strings.Contains(rep.PrefillNote, "prefill selections differ") {
		t.Errorf("PrefillComparable = %v, note %q; want false", rep.PrefillComparable, rep.PrefillNote)
	}
}

func TestDeltaRepeatsSameSign(t *testing.T) {
	tests := []struct {
		name   string
		a0, ab []float64 // wall ms per repeat
		want   bool
	}{
		{"all positive", []float64{3, 3, 3}, []float64{1, 2, 1}, true},
		{"all negative", []float64{1, 1}, []float64{2, 3}, true},
		{"flip", []float64{3, 1}, []float64{2, 2}, false},
		{"zero then flip", []float64{2, 3, 1}, []float64{2, 2, 2}, false},
		{"zero then one sign", []float64{2, 3}, []float64{2, 2}, true},
		{"all zero", []float64{2, 2}, []float64{2, 2}, true},
	}
	runs := func(walls []float64) []*DeltaCaptureRun {
		var out []*DeltaCaptureRun
		for _, w := range walls {
			out = append(out, &DeltaCaptureRun{DecodeStep: DeltaDecodeStep{WallMS: w}})
		}
		return out
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rep := buildRepeatsSummary([]*DeltaArm{
				{Name: "a", RepeatRuns: runs(tt.a0)},
				{Name: "b", RepeatRuns: runs(tt.ab)},
			})
			if got := rep.SameSign["wall a-b"]; got != tt.want {
				t.Errorf("SameSign = %v, want %v (bands %v)", got, tt.want, rep.DeltaBands["wall a-b"])
			}
		})
	}
}

// TestDeltaKernelPercentiles checks that -kernels reports nearest-rank P10
// and P90: of ten launches, the first and ninth, not the second and tenth.
func TestDeltaKernelPercentiles(t *testing.T) {
	var step deltaStep
	for i := int64(1); i <= 10; i++ {
		start := i * 100_000
		step.WinRecords = append(step.WinRecords, deltaStepRecord{act: deltaActivity{
			Activity: timeline.Activity{Subtype: "kernel", Start: start, End: start + i*1000},
			key:      "K",
		}})
	}
	run := &DeltaCaptureRun{steps: []deltaStep{step}, steadyDecodeIndices: []int{0}}
	got := computeKDur(run, regexp.MustCompile("^K$")).Kernels["K"]
	if got.P10US != 1 || got.MedianUS != 5.5 || got.P90US != 9 {
		t.Errorf("P10, median, P90 = %v, %v, %v us; want 1, 5.5, 9", got.P10US, got.MedianUS, got.P90US)
	}
}

// TestDeltaUntimedKernels checks that a kernel record with no timestamp,
// which the journal decoder leaves out of busy time, fails the capture.
func TestDeltaUntimedKernels(t *testing.T) {
	dir := t.TempDir()
	vllm := writeSyntheticEngineCapture(t, dir, "vllm-c1", "vllm", 1, 258, 81, 48, 0)
	ours := writeMutatedEngineCapture(t, dir, "ours-untimed", "ours", 1, 594, 172, 287, 0, func(rs []rec) []rec {
		n := 0
		for i := range rs {
			if rs[i].name == "ServeSwiGLU" && n < 2 {
				rs[i].start = 0 // CUPTI_TIMESTAMP_UNKNOWN
				n++
			}
		}
		return rs
	}, nil)
	rep, err := runDeltaJSON(t, ours, vllm)
	if err == nil || rep.Trusted {
		t.Fatalf("delta trusted a capture with untimed kernels: err %v", err)
	}
	c := rep.Validity.Captures[0]
	if c.UntimedKernels != 2 || c.Checks["capture_complete"] {
		t.Errorf("UntimedKernels = %d, capture_complete = %v; want 2, false", c.UntimedKernels, c.Checks["capture_complete"])
	}
	if !strings.Contains(strings.Join(c.Failures, "\n"), "2 kernel record(s) have no valid interval") {
		t.Errorf("failures %q do not report the untimed kernels", c.Failures)
	}
}

// TestAdvisePairWindowRule checks that advise -baseline compares its two
// captures under delta's one window rule.
func TestAdvisePairWindowRule(t *testing.T) {
	dir := t.TempDir()
	rules, err := loadDeltaOpRules("")
	if err != nil {
		t.Fatal(err)
	}
	grids := make(map[int]uint32)
	for _, step := range []int{1, 3, 5, 7, 9, 11, 16, 18, 20, 22} {
		grids[step] = uint32(300 + step)
	}
	many := writeMutatedEngineCapture(t, dir, "ours-many", "ours", 1, 594, 172, 287, 0, setPrefillGrids("ServeRoPEStore", grids), nil)
	vllm := writeSyntheticEngineCapture(t, dir, "vllm-c1", "vllm", 1, 258, 81, 48, 0)
	few := writeMutatedEngineCapture(t, dir, "vllm-few", "vllm", 1, 258, 81, 48, 0,
		setPrefillGrids("void vllm::reshape_and_cache_flash_kernel<__nv_bfloat16>(int)", map[int]uint32{0: 1, 2: 1, 4: 1}), nil)

	base, target, err := analyzeAdvisePair(vllm, many, rules, cudacapture.Limits{})
	if err != nil {
		t.Fatalf("analyzeAdvisePair: %v", err)
	}
	if target.Prefill.PrefillsInWindow <= 10 {
		t.Fatalf("target has %d prefills in window, want more than 10", target.Prefill.PrefillsInWindow)
	}
	for _, r := range []*DeltaCaptureRun{base, target} {
		if r.Prefill.Selection != "median token grid" {
			t.Errorf("%s prefill selection %q, want median token grid", r.Tag, r.Prefill.Selection)
		}
	}

	if _, _, err := analyzeAdvisePair(few, many, rules, cudacapture.Limits{}); err == nil || !strings.Contains(err.Error(), "warm-up rules differ") {
		t.Errorf("analyzeAdvisePair with mixed warm-up rules: err = %v, want warm-up rules differ", err)
	}
}
