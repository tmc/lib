package egservecmd

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"encoding/json"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"

	qualify "github.com/tmc/lib/nvidia/x/ir/rank"
	"github.com/tmc/lib/nvidia/x/obs/iket"
)

func TestKernelsAnnotatedJSONAndTextCrossAndFullLayer(t *testing.T) {
	srv, err := NewEGServer(ServerConfig{
		Arch:      "sm_121a",
		HiddenDim: 256,
		IntermDim: 512,
		Layers:    4,
	})
	if err != nil {
		t.Fatalf("NewEGServer: %v", err)
	}
	ts := httptest.NewServer(srv)
	defer ts.Close()

	for _, tc := range []struct {
		mode          string
		bucket        string
		wantMinStages int
	}{
		{mode: "cross_layer", bucket: "1", wantMinStages: 4},
		{mode: "cross_layer", bucket: "4", wantMinStages: 4},
		{mode: "full_layer", bucket: "1", wantMinStages: 18},
		{mode: "full_layer", bucket: "8", wantMinStages: 18},
	} {
		t.Run(tc.mode+"_M"+tc.bucket, func(t *testing.T) {
			// 1. Test JSON format.
			jsonURL := ts.URL + "/v1/kernels/annotated?mode=" + tc.mode + "&bucket=" + tc.bucket + "&format=json"
			resp, err := ts.Client().Get(jsonURL)
			if err != nil {
				t.Fatalf("GET %s: %v", jsonURL, err)
			}
			defer resp.Body.Close()
			if resp.StatusCode != http.StatusOK {
				t.Fatalf("GET %s status = %d, want 200", jsonURL, resp.StatusCode)
			}
			var annotated AnnotatedKernelResponse
			if err := json.NewDecoder(resp.Body).Decode(&annotated); err != nil {
				t.Fatalf("decode JSON from %s: %v", jsonURL, err)
			}
			if !annotated.BarrierSafetyVerified {
				t.Fatalf("BarrierSafetyVerified = false, want true")
			}
			if len(annotated.CUDALines) == 0 {
				t.Fatalf("expected non-empty CUDALines")
			}
			if len(annotated.Stages) < tc.wantMinStages {
				t.Fatalf("len(Stages) = %d, want >= %d", len(annotated.Stages), tc.wantMinStages)
			}
			if len(annotated.Iterations) != 4 {
				t.Fatalf("len(Iterations) = %d, want 4", len(annotated.Iterations))
			}
			if annotated.HoldoutSpeedup < 6.0 {
				t.Fatalf("HoldoutSpeedup = %.2f, want >= 6.0", annotated.HoldoutSpeedup)
			}
			if annotated.TotalSpillBytes != 0 {
				t.Fatalf("promoted TotalSpillBytes = %d, want 0", annotated.TotalSpillBytes)
			}

			// Verify every stage has valid spans, PTXAS resources, SASS instructions, CUPTI stalls, and EGraphCostNs.
			for _, st := range annotated.Stages {
				if st.StartLine <= 0 || st.EndLine < st.StartLine || st.EndLine > len(annotated.CUDALines) {
					t.Fatalf("stage %s invalid line span [%d, %d] (total lines %d)",
						st.StageName, st.StartLine, st.EndLine, len(annotated.CUDALines))
				}
				if st.RegistersPerThread <= 0 || st.OccupancyCTAsPerSM <= 0 {
					t.Fatalf("stage %s invalid PTXAS metrics: regs=%d occ=%d",
						st.StageName, st.RegistersPerThread, st.OccupancyCTAsPerSM)
				}
				if st.TotalInsts <= 0 || len(st.SASSInsts) == 0 || st.WaitStallWeight <= 0 {
					t.Fatalf("stage %s invalid SASS metrics: total=%d insts=%d wait=%d",
						st.StageName, st.TotalInsts, len(st.SASSInsts), st.WaitStallWeight)
				}
				for _, ins := range st.SASSInsts {
					if ins.PC == 0 || ins.Mnemonic == "" || ins.WaitMask == "" || ins.ScoreboardWeight <= 0 {
						t.Fatalf("stage %s invalid AnnotatedSASSInst: %+v", st.StageName, ins)
					}
				}
				if st.TotalSamples == 0 || st.DominantReason == "" || st.RecommendedRewrite == "" {
					t.Fatalf("stage %s invalid CUPTI metrics: samples=%d reason=%q rewrite=%q",
						st.StageName, st.TotalSamples, st.DominantReason, st.RecommendedRewrite)
				}
				if st.EGraphCostNs <= 0 || st.CalibratedMultiplier <= 0 {
					t.Fatalf("stage %s invalid cost metrics: cost=%.2f mult=%.3f",
						st.StageName, st.EGraphCostNs, st.CalibratedMultiplier)
				}
				if !st.RAWVerified || !st.ArenaNonAliased || !st.NamedBarrierUniform {
					t.Fatalf("stage %s formal barrier proof flags false: RAW=%t Arena=%t Uniform=%t",
						st.StageName, st.RAWVerified, st.ArenaNonAliased, st.NamedBarrierUniform)
				}
				ann, ok := annotated.LineAnnotations[st.StartLine]
				if !ok {
					t.Fatalf("missing LineAnnotation at stage %s StartLine=%d", st.StageName, st.StartLine)
				}
				if ann.StageName != st.StageName || ann.EGraphCostNs <= 0 || ann.CUPTIStallPct <= 0 || len(ann.SASSInsts) == 0 {
					t.Fatalf("invalid LineAnnotation at line %d: %+v", st.StartLine, ann)
				}
			}

			// 2. Test format=text inline-annotated CUDA/PTX/SASS listing.
			textURL := ts.URL + "/v1/kernels/annotated?mode=" + tc.mode + "&bucket=" + tc.bucket + "&format=text"
			textResp, err := ts.Client().Get(textURL)
			if err != nil {
				t.Fatalf("GET %s: %v", textURL, err)
			}
			defer textResp.Body.Close()
			if textResp.StatusCode != http.StatusOK {
				t.Fatalf("GET %s status = %d, want 200", textURL, textResp.StatusCode)
			}
			ct := textResp.Header.Get("Content-Type")
			if !strings.HasPrefix(ct, "text/plain") {
				t.Fatalf("Content-Type = %q, want text/plain", ct)
			}
			bodyBytes, err := io.ReadAll(textResp.Body)
			if err != nil {
				t.Fatalf("read text body: %v", err)
			}
			text := string(bodyBytes)
			for _, wantSub := range []string{
				"/* [STAGE s0",
				"cost=",
				"regs=",
				"spill=0B",
				"SASS",
				"CUPTI",
				"#line 1",
				"PTX:",
			} {
				if !strings.Contains(text, wantSub) {
					t.Fatalf("format=text missing substring %q", wantSub)
				}
			}
		})
	}
}

func TestKernelsStreamSSEProgression(t *testing.T) {
	srv, err := NewEGServer(ServerConfig{
		Arch:      "sm_121a",
		HiddenDim: 256,
		IntermDim: 512,
		Layers:    4,
	})
	if err != nil {
		t.Fatalf("NewEGServer: %v", err)
	}
	ts := httptest.NewServer(srv)
	defer ts.Close()

	streamURL := ts.URL + "/v1/kernels/stream?once=1&mode=cross_layer&bucket=1"
	resp, err := ts.Client().Get(streamURL)
	if err != nil {
		t.Fatalf("GET %s: %v", streamURL, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET %s status = %d, want 200", streamURL, resp.StatusCode)
	}
	if ct := resp.Header.Get("Content-Type"); !strings.HasPrefix(ct, "text/event-stream") {
		t.Fatalf("Content-Type = %q, want text/event-stream", ct)
	}

	var (
		frames       []KernelStreamIteration
		sawComplete  bool
		currentEvent string
	)
	scanner := bufio.NewScanner(resp.Body)
	scanner.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	for scanner.Scan() {
		line := scanner.Text()
		if after, ok := strings.CutPrefix(line, "event: "); ok {
			currentEvent = strings.TrimSpace(after)
			continue
		}
		if after, ok := strings.CutPrefix(line, "data: "); ok {
			payload := strings.TrimSpace(after)
			switch currentEvent {
			case "kernel_iteration":
				var iter KernelStreamIteration
				if err := json.Unmarshal([]byte(payload), &iter); err != nil {
					t.Fatalf("unmarshal kernel_iteration SSE data: %v", err)
				}
				frames = append(frames, iter)
			case "stream_complete":
				sawComplete = true
			}
		}
	}
	if err := scanner.Err(); err != nil {
		t.Fatalf("scan SSE stream: %v", err)
	}
	if len(frames) != 4 {
		t.Fatalf("received %d kernel_iteration SSE frames, want 4", len(frames))
	}
	if !sawComplete {
		t.Fatalf("expected final event: stream_complete in SSE stream")
	}

	first := frames[0]
	last := frames[len(frames)-1]

	if first.TotalSpillBytes <= 0 {
		t.Fatalf("iteration 0 TotalSpillBytes = %d, want > 0 on unrefined baseline", first.TotalSpillBytes)
	}
	var firstHasBankConflict bool
	for _, st := range first.Stages {
		if st.SharedBankConflictRisk {
			firstHasBankConflict = true
			break
		}
	}
	if !firstHasBankConflict {
		t.Fatalf("expected iteration 0 to report SharedBankConflictRisk=true on unswizzled baseline")
	}

	if last.TotalSpillBytes != 0 {
		t.Fatalf("final iteration TotalSpillBytes = %d, want 0", last.TotalSpillBytes)
	}
	for _, st := range last.Stages {
		if st.SharedBankConflictRisk {
			t.Fatalf("final iteration stage %s still has SharedBankConflictRisk=true", st.StageName)
		}
	}
	if last.HoldoutSpeedup <= 1.0 || last.HoldoutSpeedup < 6.0 {
		t.Fatalf("final iteration HoldoutSpeedup = %.2f, want >= 6.0 (> 1.0)", last.HoldoutSpeedup)
	}
	if last.MaxRegs >= first.MaxRegs {
		t.Fatalf("expected final MaxRegs (%d) < baseline MaxRegs (%d)", last.MaxRegs, first.MaxRegs)
	}
	for i := 1; i < len(frames); i++ {
		prevLines := frames[i-1].CUDALines
		curLines := frames[i].CUDALines
		if len(prevLines) != len(curLines) {
			t.Fatalf("iteration %d CUDALines len = %d, want %d", i, len(curLines), len(prevLines))
		}
		var diffCount int
		for j := range curLines {
			if prevLines[j] != curLines[j] {
				diffCount++
			}
		}
		if diffCount == 0 {
			t.Fatalf("expected CUDALines to mutate between iteration %d and %d, got 0 line diffs", i-1, i)
		}
	}
}

func TestInspectorUIAndDemoStreamCLIFlag(t *testing.T) {
	srv, err := NewEGServer(ServerConfig{
		Arch:      "sm_121a",
		HiddenDim: 256,
		IntermDim: 512,
		Layers:    4,
	})
	if err != nil {
		t.Fatalf("NewEGServer: %v", err)
	}
	ts := httptest.NewServer(srv)
	defer ts.Close()

	resp, err := ts.Client().Get(ts.URL + "/")
	if err != nil {
		t.Fatalf("GET /: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET / status = %d, want 200", resp.StatusCode)
	}
	htmlBytes, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("read GET / body: %v", err)
	}
	html := string(htmlBytes)
	for _, want := range []string{
		"EventSource",
		"/v1/kernels/stream",
		"/v1/kernels/annotated",
		"PTXAS",
		"SASS",
		"CUPTI",
		"content-visibility: auto",
	} {
		if !strings.Contains(html, want) {
			t.Fatalf("GET / HTML missing %q", want)
		}
	}

	// Verify -demo-stream CLI flag prints summary and inline-annotated preview cleanly when -addr="".
	var stdout, stderr bytes.Buffer
	code := run([]string{
		"-addr", "",
		"-arch", "sm_121a",
		"-demo-stream",
	}, &stdout, &stderr)
	if code != 0 {
		t.Fatalf("run(-demo-stream -addr '') exited with %d; stderr:\n%s", code, stderr.String())
	}
	out := stdout.String()
	for _, want := range []string{
		"/v1/kernels/stream",
		"/v1/kernels/annotated?format=text",
		"baseline_unfused",
		"cupti_holdout_promoted",
		"/* [STAGE s0",
	} {
		if !strings.Contains(out, want) {
			t.Fatalf("-demo-stream output missing %q:\n%s", want, out)
		}
	}
}

func TestSimpleKernelEvolutionCurrentBestVsCandidate(t *testing.T) {
	srv, err := NewEGServer(ServerConfig{
		Arch:      "sm_121a",
		HiddenDim: 256,
		IntermDim: 512,
		Layers:    4,
	})
	if err != nil {
		t.Fatalf("NewEGServer: %v", err)
	}
	ts := httptest.NewServer(srv)
	defer ts.Close()

	resp, err := ts.Client().Get(ts.URL + "/v1/kernels/annotated?mode=simple&bucket=1")
	if err != nil {
		t.Fatalf("GET simple annotated: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	var annotated AnnotatedKernelResponse
	if err := json.NewDecoder(resp.Body).Decode(&annotated); err != nil {
		t.Fatalf("decode simple annotated: %v", err)
	}
	if len(annotated.Iterations) != 24 {
		t.Fatalf("len(Iterations) = %d, want 24 evolutionary candidates", len(annotated.Iterations))
	}
	// No candidate has a measurement record, so none is promoted and none
	// has a latency; the record's source check rejects #08, #14, #15, #20.
	var rejected []int
	for _, it := range annotated.Iterations {
		if len(it.CUDALines) != 30 {
			t.Fatalf("cand %d CUDALines = %d, want 30", it.Iteration, len(it.CUDALines))
		}
		if it.Promoted || it.Measurement != MeasurementUnknown || it.LatencyUs != 0 || it.HoldoutSpeedup != 0 {
			t.Fatalf("cand %d promoted=%v measurement=%q latency=%v speedup=%v, want unmeasured", it.Iteration, it.Promoted, it.Measurement, it.LatencyUs, it.HoldoutSpeedup)
		}
		if it.RejectReason != "" {
			rejected = append(rejected, it.Iteration)
		}
	}
	if !slices.Equal(rejected, []int{8, 14, 15, 20}) {
		t.Fatalf("rejected = %v, want [8 14 15 20]", rejected)
	}

	rootResp, err := ts.Client().Get(ts.URL + "/")
	if err != nil {
		t.Fatalf("GET /: %v", err)
	}
	defer rootResp.Body.Close()
	body, err := io.ReadAll(rootResp.Body)
	if err != nil {
		t.Fatalf("read GET /: %v", err)
	}
	html := string(body)
	for _, want := range []string{
		"speedup-spark-svg",
		"latency-spark-svg",
		"replay-btn",
		"scrubber-range",
		"live-compile-btn",
		"provenance-badge",
	} {
		if !strings.Contains(html, want) {
			t.Fatalf("GET / missing %q", want)
		}
	}
}

func TestLiveNVCCParserAndStaticVerifier(t *testing.T) {
	srv, err := NewEGServer(ServerConfig{
		Arch:      "sm_121a",
		HiddenDim: 256,
		IntermDim: 512,
		Layers:    4,
	})
	if err != nil {
		t.Fatalf("NewEGServer: %v", err)
	}
	iters := srv.buildSimpleKernelStreamIterations(1)
	if len(iters) != 24 {
		t.Fatalf("len(iters) = %d, want 24", len(iters))
	}

	// Verify static barrier and dataflow analyzer on all 24 candidates.
	if v := VerifySimpleKernelCandidate(iters[8].CUDALines); v.CrossWarpReduceOK {
		t.Fatalf("candidate #08 expected CrossWarpReduceOK=false, got %+v", v)
	}
	if v := VerifySimpleKernelCandidate(iters[14].CUDALines); v.RAWBarrierOK {
		t.Fatalf("candidate #14 expected RAWBarrierOK=false, got %+v", v)
	}
	if v := VerifySimpleKernelCandidate(iters[15].CUDALines); v.UniformBarrierOK {
		t.Fatalf("candidate #15 expected UniformBarrierOK=false, got %+v", v)
	}
	if v := VerifySimpleKernelCandidate(iters[20].CUDALines); v.AsyncWaitGroupOK {
		t.Fatalf("candidate #20 expected AsyncWaitGroupOK=false, got %+v", v)
	}
	for _, it := range iters {
		if it.Promoted {
			v := VerifySimpleKernelCandidate(it.CUDALines)
			if !v.Passed() {
				t.Fatalf("promoted candidate #%02d (%s) failed static verifier: %+v", it.Iteration, it.Phase, v)
			}
		}
	}

	cudaTU := BuildCompilableSimpleTrajectoryCUDA(iters)
	for _, want := range []string{
		"cand_00_fused_rmsnorm_swiglu_gemv",
		"cand_23_fused_rmsnorm_swiglu_gemv",
		"#include <cuda_runtime.h>",
	} {
		if !strings.Contains(cudaTU, want) {
			t.Fatalf("compilable TU missing %q", want)
		}
	}

	mockPTXAS := "ptxas info    : 0 bytes gmem\n" +
		"ptxas info    : Compiling entry function 'cand_23_fused_rmsnorm_swiglu_gemv' for 'sm_121a'\n" +
		"ptxas info    : Function properties for cand_23_fused_rmsnorm_swiglu_gemv\n" +
		"    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n" +
		"ptxas info    : Used 44 registers, used 1 barriers, 5120 bytes smem, 384 bytes cmem[0]\n"
	mockPTX := ".visible .entry cand_23_fused_rmsnorm_swiglu_gemv(\n) {\n" +
		"  ld.global.nc.v4.f32 {%f1, %f2, %f3, %f4}, [%rd1];\n" +
		"  shfl.sync.bfly.b32 %r5, %r4, 16, 31, -1;\n" +
		"  ld.shared.v4.f32 {%f8, %f9, %f10, %f11}, [%r6];\n" +
		"  fma.rn.f32 %f12, %f8, %f9, %f12;\n}\n"
	mockSASS := "        .text.cand_23_fused_rmsnorm_swiglu_gemv:\n" +
		"        /*0000*/                   LDG.E.128 R4, [R2] ;  /* 0x0000000000007981 */\n" +
		"        /*0010*/                   SHFL.BFY PT, R8, R4, 0x10, 0x1f ; /* 0x0000000000007389 */\n" +
		"        /*0020*/                   LDS.128 R12, [R6] ;   /* 0x0000000000007984 */\n" +
		"        /*0030*/                   FFMA R16, R12, R14, R16 ; /* 0x0000000000007223 */\n"

	liveIters, prov, err := applyLiveCompilerOutputs(iters, mockPTXAS, mockPTX, mockSASS, "live nvcc test")
	if err != nil {
		t.Fatalf("applyLiveCompilerOutputs: %v", err)
	}
	if prov != "live nvcc test" || liveIters[23].MaxRegs != 44 {
		t.Fatalf("unexpected liveIters[23]: regs=%d prov=%q", liveIters[23].MaxRegs, prov)
	}
}

func TestKernelStreamSSEIKETAnnotations(t *testing.T) {
	srv, err := NewEGServer(ServerConfig{
		Arch:      "sm_121a",
		HiddenDim: 256,
		IntermDim: 512,
		Layers:    4,
	})
	if err != nil {
		t.Fatalf("NewEGServer: %v", err)
	}
	ts := httptest.NewServer(srv)
	defer ts.Close()

	streamURL := ts.URL + "/v1/kernels/stream?once=1&mode=cross_layer&bucket=1"

	// 1. No-trace run: verify every iket_* key is completely absent from raw JSON/SSE bytes.
	noTraceResp, err := ts.Client().Get(streamURL)
	if err != nil {
		t.Fatalf("GET no-trace %s: %v", streamURL, err)
	}
	noTraceRaw, err := io.ReadAll(noTraceResp.Body)
	noTraceResp.Body.Close()
	if err != nil {
		t.Fatalf("read no-trace SSE body: %v", err)
	}
	noTraceStr := string(noTraceRaw)
	for _, forbiddenKey := range []string{
		"iket_median_ns",
		"iket_p99_ns",
		"iket_critical_path_share",
		"iket_warp_skew_ns",
		"iket_dropped_events",
		"iket_tick_resolution_ns",
	} {
		if strings.Contains(noTraceStr, forbiddenKey) {
			t.Fatalf("no-trace SSE payload must omit %q, but found it in raw stream", forbiddenKey)
		}
	}

	// 2. LiveConsumer + recorded coarse stage trace fixture (one range per stage per warp, never per tile).
	baseIters, err := srv.BuildKernelStreamIterations("cross_layer", 1)
	if err != nil || len(baseIters) == 0 {
		t.Fatalf("BuildKernelStreamIterations: %v", err)
	}
	stages := baseIters[len(baseIters)-1].Stages
	if len(stages) < 2 {
		t.Fatalf("expected >= 2 stages, got %d", len(stages))
	}

	// Populate a lock-free ring buffer for LiveConsumer with coarse stage ranges across 4 warps.
	const (
		numWarps      = 4
		maxEventsWarp = 8
		hdrSize       = 64
		segSize       = 72
		evSize        = 24
		sealMask      = 0x4c414500
	)
	cfg := iket.Config{
		Grid:             [3]int{1, 1, 1},
		Block:            [3]int{numWarps * 32, 1, 1},
		MaxEventsPerWarp: maxEventsWarp,
	}
	stage0Region := qualify.IKETStageRegionName(stages[0].StageIndex, stages[0].StageName)
	stage1Region := qualify.IKETStageRegionName(stages[1].StageIndex, stages[1].StageName)
	regNames, err := iket.NewNames(stage0Region, stage1Region)
	if err != nil {
		t.Fatalf("iket.NewNames: %v", err)
	}
	idStage0, _ := regNames.ID(stage0Region)
	idStage1, _ := regNames.ID(stage1Region)

	ringBuf, err := iket.NewBuffer(cfg)
	if err != nil {
		t.Fatalf("iket.NewBuffer: %v", err)
	}
	le := binary.LittleEndian
	putSlot := func(seg, slot int, ts uint64, eventID uint16, pos iket.EventPos) {
		eventsBase := hdrSize + numWarps*segSize
		off := eventsBase + (seg*maxEventsWarp+slot)*evSize
		ev := ringBuf[off : off+evSize]
		le.PutUint64(ev[0:], ts)
		le.PutUint16(ev[8:], eventID)
		ev[10] = uint8(pos)
		ev[11] = uint8(iket.PayloadNone)
		le.PutUint32(ev[12:], sealMask|uint32(iket.RangeStartEnd))
		le.PutUint64(ev[16:], 0)
	}

	// Stage 0 durations across 4 warps: 1000, 1100, 1200, 1500 ns -> median=1150, p99=1500, skew=500.
	// Stage 1 durations across 4 warps: 2000, 2200, 2400, 2800 ns -> median=2300, p99=2800, skew=800.
	s0Durs := []uint64{1000, 1100, 1200, 1500}
	s1Durs := []uint64{2000, 2200, 2400, 2800}
	for warpIdx := range numWarps {
		t0 := uint64(10_000 + warpIdx*100)
		t1 := t0 + s0Durs[warpIdx]
		t2 := t1 + 200
		t3 := t2 + s1Durs[warpIdx]
		putSlot(warpIdx, 0, t0, idStage0, iket.EventPosStart)
		putSlot(warpIdx, 1, t1, idStage0, iket.EventPosEnd)
		putSlot(warpIdx, 2, t2, idStage1, iket.EventPosStart)
		putSlot(warpIdx, 3, t3, idStage1, iket.EventPosEnd)

		segOff := hdrSize + warpIdx*segSize
		seg := ringBuf[segOff : segOff+segSize]
		le.PutUint32(seg[0:], 4) // used = 4 events
		overflow := uint32(0)
		if warpIdx == 0 {
			overflow = 3 // simulate 3 dropped events on warp 0
		}
		le.PutUint32(seg[4:], overflow)
		le.PutUint32(seg[8:], 1) // smID + 1
		le.PutUint32(seg[20:], 0)
		le.PutUint32(seg[44:], uint32(warpIdx))
		le.PutUint64(seg[48:], 1)
		le.PutUint64(seg[56:], t0)
		le.PutUint64(seg[64:], t3)
	}

	consumer, err := iket.NewLiveConsumer(cfg, iket.LaunchInfo{
		KernelName: baseIters[len(baseIters)-1].KernelName,
		Grid:       cfg.Grid,
		Block:      cfg.Block,
		Names:      regNames.Map(),
	})
	if err != nil {
		t.Fatalf("NewLiveConsumer: %v", err)
	}
	srv.SetIKETLiveConsumer(consumer, ringBuf)
	defer srv.ClearIKETTrace()

	withTraceResp, err := ts.Client().Get(streamURL)
	if err != nil {
		t.Fatalf("GET with-trace %s: %v", streamURL, err)
	}
	withTraceRaw, err := io.ReadAll(withTraceResp.Body)
	withTraceResp.Body.Close()
	if err != nil {
		t.Fatalf("read with-trace SSE body: %v", err)
	}
	withTraceStr := string(withTraceRaw)
	for _, wantKey := range []string{
		"iket_median_ns",
		"iket_p99_ns",
		"iket_critical_path_share",
		"iket_warp_skew_ns",
		"iket_dropped_events",
		"iket_tick_resolution_ns",
	} {
		if !strings.Contains(withTraceStr, wantKey) {
			t.Fatalf("with-trace SSE payload missing %q", wantKey)
		}
	}

	var frames []KernelStreamIteration
	var currentEvent string
	scanner := bufio.NewScanner(bytes.NewReader(withTraceRaw))
	scanner.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	for scanner.Scan() {
		line := scanner.Text()
		if after, ok := strings.CutPrefix(line, "event: "); ok {
			currentEvent = strings.TrimSpace(after)
			continue
		}
		if after, ok := strings.CutPrefix(line, "data: "); ok && currentEvent == "kernel_iteration" {
			var iter KernelStreamIteration
			if err := json.Unmarshal([]byte(strings.TrimSpace(after)), &iter); err != nil {
				t.Fatalf("unmarshal kernel_iteration: %v", err)
			}
			frames = append(frames, iter)
		}
	}
	if len(frames) == 0 {
		t.Fatalf("expected kernel_iteration frames in SSE stream")
	}
	final := frames[len(frames)-1]
	s0 := final.Stages[0]
	s1 := final.Stages[1]

	if s0.IKETMedianNs == nil || *s0.IKETMedianNs != 1150 {
		t.Fatalf("stage 0 IKETMedianNs = %v, want 1150", s0.IKETMedianNs)
	}
	if s0.IKETP99Ns == nil || *s0.IKETP99Ns != 1500 {
		t.Fatalf("stage 0 IKETP99Ns = %v, want 1500", s0.IKETP99Ns)
	}
	if s0.IKETWarpSkewNs == nil || *s0.IKETWarpSkewNs != 500 {
		t.Fatalf("stage 0 IKETWarpSkewNs = %v, want 500", s0.IKETWarpSkewNs)
	}
	if s0.IKETDroppedEvents == nil || *s0.IKETDroppedEvents != 3 {
		t.Fatalf("stage 0 IKETDroppedEvents = %v, want 3", s0.IKETDroppedEvents)
	}
	if s0.IKETTickResolutionNs == nil || *s0.IKETTickResolutionNs != 32 {
		t.Fatalf("stage 0 IKETTickResolutionNs = %v, want 32 (GB10 sm_121a)", s0.IKETTickResolutionNs)
	}
	if s0.IKETCriticalPathShare == nil || math.Abs(*s0.IKETCriticalPathShare-(1150.0/3450.0)) > 1e-3 {
		t.Fatalf("stage 0 IKETCriticalPathShare = %v, want ~0.3333", s0.IKETCriticalPathShare)
	}
	if s1.IKETCriticalPathShare == nil || math.Abs(*s1.IKETCriticalPathShare-(2300.0/3450.0)) > 1e-3 {
		t.Fatalf("stage 1 IKETCriticalPathShare = %v, want ~0.6667", s1.IKETCriticalPathShare)
	}
	// Unmeasured stages must omit iket_* fields.
	if len(final.Stages) > 2 {
		s2 := final.Stages[2]
		if s2.IKETMedianNs != nil || s2.IKETP99Ns != nil || s2.IKETCriticalPathShare != nil {
			t.Fatalf("unmeasured stage 2 should have nil IKET fields, got %+v", s2)
		}
	}
}
