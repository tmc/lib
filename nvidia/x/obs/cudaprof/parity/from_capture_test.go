package parity

import (
	"bytes"
	"encoding/json"
	"math"
	"strings"
	"testing"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/diff"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/internal/obsjournaltest"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

func TestSnapshotFromCaptureNilAndEmptyRemainUnmeasured(t *testing.T) {
	for _, tc := range []struct {
		name string
		cap  *cudaprof.Capture
	}{
		{name: "nil", cap: nil},
		{name: "empty", cap: &cudaprof.Capture{}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			snap := SnapshotFromCapture(tc.cap, SnapshotOptions{Label: tc.name})
			if snap.Telemetry.Status != diff.StatusUnmeasured {
				t.Fatalf("Telemetry.Status = %q, want unmeasured", snap.Telemetry.Status)
			}
			if snap.Memory.MinMemAvailStatus != diff.StatusUnmeasured ||
				snap.Memory.RssFileStatus != diff.StatusUnmeasured ||
				snap.Memory.MajFltStatus != diff.StatusUnmeasured ||
				snap.Memory.TopAllocsStatus != diff.StatusUnmeasured {
				t.Fatalf("Memory statuses should all be unmeasured, got %+v", snap.Memory)
			}
			if snap.Parity == nil || snap.Parity.Status != diff.StatusUnmeasured {
				t.Fatalf("Parity = %+v, want unmeasured", snap.Parity)
			}
			if snap.WholeWallMS != nil {
				t.Fatalf("WholeWallMS = %v, want nil (never invent zero)", *snap.WholeWallMS)
			}
			d := diff.Compare(nil, nil, snap)
			if got := ExitCode(d); got != diff.ExitBlocked {
				t.Fatalf("ExitCode = %d, want %d (unmeasured parity fails closed)", got, diff.ExitBlocked)
			}
		})
	}
}

func TestSnapshotFromCaptureFullJournalDisjointPhasesAndOps(t *testing.T) {
	// Build a realistic journal with:
	// - phase=prefill [1_000_000 .. 11_000_000] (10 ms):
	//   - k1 (op=attn_qkv, GEMM): [1_000_000 .. 4_000_000] (3 ms)
	//   - launch API for k2 overlapping gap [4_000_000 .. 5_000_000] (1 ms launch tax)
	//   - k2 (no SASS): [5_000_000 .. 7_000_000] (2 ms)
	//   - sync span covering [7_000_000 .. 9_000_000] (2 ms idle, NOT launch tax)
	//   - memcpy overlapping k2 by 1ms and extending to 11ms: [6_000_000 .. 7_000_000] + [9_000_000 .. 11_000_000]
	//     Wait: use a single memcpy [9_000_000 .. 11_000_000] (2 ms disjoint memcpy) and an overlapping memcpy [3_000_000 .. 4_000_000] (0 ms net memcpy).
	//   Total prefill wall = 10 ms: Busy=5ms, LaunchTax=1ms, Idle=2ms, Memcpy=2ms (sum=10ms exact!).
	// - phase=decode [20_000_000 .. 24_000_000] (4 ms):
	//   - graphed kernel k_decode: [20_000_000 .. 24_000_000] (4 ms), graph_id=7
	b := obsjournaltest.New()
	b.Marker("phase=prefill", 1, timeline.MarkerStart, 900_000)
	b.Marker("op=attn_qkv", 2, timeline.MarkerStart, 950_000)
	b.API(960_000, 990_000, 10)
	b.Append(wire.KindActivity, map[string]any{
		"kind": "activity", "subtype": "kernel", "valid": true,
		"name": "gemm_bf16_tcgen05", "start": 1_000_000, "end": 4_000_000,
		"device": 0, "context": 1, "correlation": 10,
	})
	b.Marker("op=attn_qkv", 2, timeline.MarkerEnd, 1_050_000)
	// Overlapping memcpy completely inside k1 -> contributes 0 disjoint memcpy time.
	b.Activity("memcpy", 0, 3_000_000, 4_000_000, 11)
	// Launch API for k2 spans [4_000_000 .. 5_000_000] -> 1ms launch tax.
	b.API(4_000_000, 5_000_000, 12)
	b.Append(wire.KindActivity, map[string]any{
		"kind": "activity", "subtype": "kernel", "valid": true,
		"name": "rmsnorm_f32", "start": 5_000_000, "end": 7_000_000,
		"device": 0, "context": 1, "correlation": 12,
	})
	// Sync covers [7_000_000 .. 9_000_000] -> 2ms idle.
	b.Sync(1, 7_000_000, 9_000_000, 1, 13)
	// Disjoint memcpy [9_000_000 .. 11_000_000] -> 2ms memcpy.
	b.Activity("memcpy", 0, 9_000_000, 11_000_000, 14)
	b.Marker("phase=prefill", 1, timeline.MarkerEnd, 11_100_000)

	// Decode phase with graphed kernel.
	b.Marker("phase=decode", 3, timeline.MarkerStart, 19_900_000)
	b.API(19_950_000, 19_990_000, 20)
	b.Append(wire.KindActivity, map[string]any{
		"kind": "activity", "subtype": "kernel", "valid": true,
		"name": "mla_decode_kernel", "start": 20_000_000, "end": 24_000_000,
		"device": 0, "context": 1, "correlation": 20, "graph_id": 7,
	})
	b.Marker("phase=decode", 3, timeline.MarkerEnd, 24_100_000)

	// Attach GEMM record for correlation 10.
	gemmLog := "Adesc=[type=R_16BF rows=4096 cols=5120 ld=4096] Bdesc=[type=R_16BF rows=5120 cols=128 ld=5120] Cdesc=[type=R_16BF rows=4096 cols=128 ld=4096] Ddesc=[type=R_16BF rows=4096 cols=128 ld=4096] computeType=COMPUTE_32F"
	b.GEMM(1, "cublasLtMatmul", gemmLog)
	b.GEMMLaunch(1, 10)

	// Attach host samples with MajFlt delta = 7.
	b.Append(wire.KindHost, map[string]any{
		"kind": "host_sample", "sample": 1, "wall": 1_000_000, "last": true,
		"threads": []map[string]any{{"tid": 100, "state": "R", "majflt": 10}},
	})
	b.Append(wire.KindHost, map[string]any{
		"kind": "host_sample", "sample": 2, "wall": 24_000_000, "last": true,
		"threads": []map[string]any{{"tid": 100, "state": "R", "majflt": 17}},
	})

	// Attach memory timeline alloc events.
	b.Append(wire.KindAPI, map[string]any{
		"kind": "memory_timeline", "op": "alloc", "api": "cuMemAlloc", "alloc_kind": "device",
		"bytes": 1 << 30, "nvtx_range": "kv_cache", "start": 500_000,
	})
	b.Append(wire.KindAPI, map[string]any{
		"kind": "memory_timeline", "op": "free", "api": "cuMemFree", "alloc_kind": "device",
		"bytes": 1 << 30, "nvtx_range": "kv_cache", "start": 25_000_000,
	})

	journalBytes := b.Finalize()

	sassText := `	code for sm_121a
		Function : gemm_bf16_tcgen05
	/*0000*/ UTCMMA.16816.BF16 R0, R2, R4 ;
	/*0010*/ UTCMMA.16816.BF16 R0, R2, R4 ;
	/*0020*/ MUFU.EX2 R6, R6 ;
	/*0030*/ EXIT ;
`
	statusJSON, err := json.Marshal(map[string]any{
		"status": map[string]any{
			"collector_finalized": true,
			"run_completeness":    "complete",
			"dropped_records":     0,
			"gpu_telemetry": map[string]any{
				"sample_count": 2,
				"devices": []map[string]any{{
					"start_sm_clock_mhz": 2400,
					"end_sm_clock_mhz":   2420,
				}},
			},
			"gpu_isolation": map[string]any{
				"cotenants": map[string]any{"state": cudaprof.CotenantsNone},
			},
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	cap := &cudaprof.Capture{
		Code: cudaprof.CodeFiles{SASS: "kernels.sass"},
		SystemInfo: &cudaprof.SystemInfo{
			GPUName:   "NVIDIA GB10",
			SMArch:    "sm_121a",
			GitCommit: "abc1234",
		},
		Files: map[string][]byte{
			"capture.journal":     journalBytes,
			"capture-status.json": statusJSON,
			"kernels.sass":        []byte(sassText),
		},
	}

	memFloor := 8.0
	procWall := 25.0
	snap := SnapshotFromCapture(cap, SnapshotOptions{
		Label:         "cand",
		CaptureSHA256: "cap1",
		BinarySHA256:  "bin1",
		PromptSHA256:  "prm1",
		MemFloorGiB:   &memFloor,
		ProcessWallMS: &procWall,
		Memory: &diff.MemoryInput{
			MinMemAvailStatus: diff.StatusMeasured,
			MinMemAvailGiB:    14.5,
			RssFileStatus:     diff.StatusMeasured,
			RssFileDeltaGiB:   0.25,
		},
		ParityReceipt: &Receipt{
			ParityInput: diff.ParityInput{
				CaptureSHA256: "cap1",
				BinarySHA256:  "bin1",
				PromptSHA256:  "prm1",
				Passed:        true,
				TokenAgree:    128,
				TokenTotal:    128,
				FirstDiffPos:  -1,
			},
		},
	})

	if !snap.UnifiedMemory {
		t.Fatal("expected UnifiedMemory=true auto-detected for NVIDIA GB10")
	}
	if snap.GitSHA != "abc1234" {
		t.Fatalf("GitSHA = %q, want abc1234", snap.GitSHA)
	}
	if snap.WholeWallMS == nil || math.Abs(*snap.WholeWallMS-23.0) > 1e-6 {
		t.Fatalf("WholeWallMS = %v, want 23.0", snap.WholeWallMS)
	}
	if snap.Telemetry.Status != diff.StatusMeasured || snap.Telemetry.CollectorFinalized == nil || !*snap.Telemetry.CollectorFinalized {
		t.Fatalf("unexpected telemetry: %+v", snap.Telemetry)
	}
	if snap.Telemetry.SMClockMHz == nil || math.Abs(*snap.Telemetry.SMClockMHz-2410.0) > 1e-6 {
		t.Fatalf("SMClockMHz = %v, want 2410.0", snap.Telemetry.SMClockMHz)
	}
	if snap.Memory.MajFltStatus != diff.StatusMeasured || snap.Memory.MajFlt != 7 {
		t.Fatalf("MajFlt = (%s, %d), want (measured, 7)", snap.Memory.MajFltStatus, snap.Memory.MajFlt)
	}
	if snap.Memory.TopAllocsStatus != diff.StatusMeasured || len(snap.Memory.TopAllocs) != 1 || snap.Memory.TopAllocs[0].Label != "kv_cache" {
		t.Fatalf("TopAllocs = (%s, %+v), want 1 kv_cache alloc", snap.Memory.TopAllocsStatus, snap.Memory.TopAllocs)
	}

	// Verify exact disjoint phase accounting.
	if len(snap.Phases) != 2 {
		t.Fatalf("len(Phases) = %d, want 2: %+v", len(snap.Phases), snap.Phases)
	}
	prefill := snap.Phases[0]
	if prefill.Name != "prefill" {
		t.Fatalf("Phases[0].Name = %q, want prefill", prefill.Name)
	}
	sum := prefill.BusyMS + prefill.IdleMS + prefill.MemcpyMS + prefill.LaunchTaxMS
	if math.Abs(sum-prefill.WallMS) > 1e-6 {
		t.Fatalf("prefill disjoint sum = %.6f != WallMS %.6f (%+v)", sum, prefill.WallMS, prefill)
	}
	if math.Abs(prefill.BusyMS-5.0) > 1e-6 || math.Abs(prefill.LaunchTaxMS-1.0) > 1e-6 ||
		math.Abs(prefill.IdleMS-2.0) > 1e-6 || math.Abs(prefill.MemcpyMS-2.0) > 1e-6 {
		t.Fatalf("prefill breakdown = %+v, want Busy=5 LaunchTax=1 Idle=2 Memcpy=2", prefill)
	}

	decode := snap.Phases[1]
	if decode.Name != "decode" || decode.GraphReplays != 1 || decode.GraphCoverage != 1.0 {
		t.Fatalf("decode phase = %+v, want GraphReplays=1 GraphCoverage=1.0", decode)
	}

	// Verify ops: NVTX op=, GEMM shape, SASS measured vs unmeasured.
	opsByKernel := make(map[string]diff.OpInput)
	for _, op := range snap.Ops {
		opsByKernel[op.Kernel] = op
	}
	gemmOp, ok := opsByKernel["gemm_bf16_tcgen05"]
	if !ok {
		t.Fatalf("missing gemm_bf16_tcgen05 in ops: %+v", snap.Ops)
	}
	if gemmOp.NVTXOp != "attn_qkv" {
		t.Fatalf("gemmOp.NVTXOp = %q, want attn_qkv", gemmOp.NVTXOp)
	}
	if gemmOp.GEMM == nil || gemmOp.GEMM.N != 128 || gemmOp.GEMM.K != 5120 {
		t.Fatalf("gemmOp.GEMM = %+v, want N=128 K=5120", gemmOp.GEMM)
	}
	if gemmOp.SASS.Status != diff.StatusMeasured || gemmOp.SASS.MathPipe != "tcgen05" || gemmOp.SASS.MMA != 2 || gemmOp.SASS.FastMath != 1 {
		t.Fatalf("gemmOp.SASS = %+v, want tcgen05 MMA=2 FastMath=1", gemmOp.SASS)
	}
	normOp := opsByKernel["rmsnorm_f32"]
	if normOp.SASS.Status != diff.StatusUnmeasured {
		t.Fatalf("rmsnorm_f32 SASS.Status = %q, want unmeasured", normOp.SASS.Status)
	}

	// End-to-end diff.Compare + RenderAgent + ExitCode.
	d := diff.Compare(nil, nil, snap)
	if got := ExitCode(d); got != diff.ExitOK {
		t.Fatalf("ExitCode = %d, want %d; gates=%+v", got, diff.ExitOK, d.Gates)
	}
	report := RenderAgent(d, RenderOptions{})
	if !strings.Contains(report, "exit=0 (OK)") {
		t.Fatalf("expected OK report, got:\n%s", report)
	}
}

func TestSnapshotFromCaptureTelemetryBlockers(t *testing.T) {
	statusJSON, _ := json.Marshal(map[string]any{
		"status": map[string]any{
			"collector_finalized": false,
			"run_completeness":    "partial",
			"dropped_records":     4,
			"diagnostic":          true,
			"diagnostic_knobs":    []string{"CUDAPROF_DIAG_TIMING"},
			"gpu_isolation": map[string]any{
				"cotenants": map[string]any{"state": cudaprof.CotenantsPresent},
			},
			"gpu_telemetry": map[string]any{
				"sample_count":          10,
				"sample_interval_nanos": 1_000_000,
				"throttled":             true,
				"throttle_reasons":      []string{"sw_power_cap"},
				"devices": []map[string]any{{
					"throttle_reasons_bitmask": 0x04,
					"throttle_samples":         3,
				}},
			},
		},
	})
	cap := &cudaprof.Capture{
		Files: map[string][]byte{"capture-status.json": statusJSON},
	}
	snap := SnapshotFromCapture(cap, SnapshotOptions{})
	if snap.Telemetry.CollectorFinalized == nil || *snap.Telemetry.CollectorFinalized {
		t.Fatalf("expected CollectorFinalized=false, got %+v", snap.Telemetry)
	}
	if snap.Telemetry.InteriorGaps != 4 {
		t.Fatalf("InteriorGaps = %d, want 4", snap.Telemetry.InteriorGaps)
	}
	if !snap.Telemetry.ObserverDistorted || !snap.Telemetry.CotenantDetected {
		t.Fatalf("expected ObserverDistorted and CotenantDetected, got %+v", snap.Telemetry)
	}
	if snap.Telemetry.SwPowerCapDeltaNS != 3_000_000 {
		t.Fatalf("SwPowerCapDeltaNS = %d, want 3000000", snap.Telemetry.SwPowerCapDeltaNS)
	}
	d := diff.Compare(nil, nil, snap)
	if d.ExitCode != diff.ExitBlocked || d.BlockedBy != "telemetry" {
		t.Fatalf("expected telemetry block, got exit=%d blocked_by=%q", d.ExitCode, d.BlockedBy)
	}
}

func TestSnapshotFromCaptureProfileFallback(t *testing.T) {
	fn := &profile.Function{ID: 1, Name: "flash_attn_fwd", Filename: "kernels/flash_attn.cu"}
	loc := &profile.Location{ID: 1, Line: []profile.Line{{Function: fn, Line: 42}}}
	prof := &profile.Profile{
		SampleType: []*profile.ValueType{
			{Type: "launches", Unit: "count"},
			{Type: "duration", Unit: "nanoseconds"},
		},
		Sample: []*profile.Sample{{
			Location: []*profile.Location{loc},
			Value:    []int64{10, 5_000_000},
		}},
		Location: []*profile.Location{loc},
		Function: []*profile.Function{fn},
	}
	cap := &cudaprof.Capture{
		Profile:  prof,
		Identity: &cudaprof.ComparisonIdentity{Phase: "prefill", WorkloadName: "ds4"},
	}
	snap := SnapshotFromCapture(cap, SnapshotOptions{})
	if snap.Label != "ds4" {
		t.Fatalf("Label = %q, want ds4", snap.Label)
	}
	if len(snap.Ops) != 1 || snap.Ops[0].Kernel != "flash_attn_fwd" || snap.Ops[0].Source != "kernels/flash_attn.cu:42" || snap.Ops[0].Launches != 10 {
		t.Fatalf("unexpected profile fallback ops: %+v", snap.Ops)
	}
	if snap.Telemetry.Status != diff.StatusUnmeasured {
		t.Fatalf("profile-only capture should leave Telemetry unmeasured, got %q", snap.Telemetry.Status)
	}
}

func TestSnapshotFromCaptureCollectedObservationsTriggerMemFloor(t *testing.T) {
	cap := &cudaprof.Capture{
		SystemInfo: &cudaprof.SystemInfo{GPUName: "NVIDIA GB10", SMArch: "sm_121a"},
		Observations: []cudaprof.Observation{
			{DescriptorID: "host.min_mem_avail_gib", Value: json.RawMessage(`7.7058`), Availability: "collected"},
			{DescriptorID: "host.rss_file_delta_gib", Value: json.RawMessage(`1.25`), Availability: "collected"},
			{DescriptorID: "host.maj_flt", Value: json.RawMessage(`12`), Availability: "collected"},
		},
	}
	snap := SnapshotFromCapture(cap, SnapshotOptions{
		CaptureSHA256: "c1", BinarySHA256: "b1", PromptSHA256: "p1",
		ParityReceipt: &Receipt{
			ParityInput: diff.ParityInput{
				CaptureSHA256: "c1", BinarySHA256: "b1", PromptSHA256: "p1",
				Passed: true, TokenAgree: 128, TokenTotal: 128, FirstDiffPos: -1,
			},
		},
	})
	if snap.Memory.MinMemAvailStatus != diff.StatusMeasured || math.Abs(snap.Memory.MinMemAvailGiB-7.7058) > 1e-6 {
		t.Fatalf("MinMemAvail = (%s, %v), want (measured, 7.7058)", snap.Memory.MinMemAvailStatus, snap.Memory.MinMemAvailGiB)
	}
	if snap.Memory.RssFileStatus != diff.StatusMeasured || math.Abs(snap.Memory.RssFileDeltaGiB-1.25) > 1e-6 {
		t.Fatalf("RssFileDelta = (%s, %v), want (measured, 1.25)", snap.Memory.RssFileStatus, snap.Memory.RssFileDeltaGiB)
	}
	if snap.Memory.MajFltStatus != diff.StatusMeasured || snap.Memory.MajFlt != 12 {
		t.Fatalf("MajFlt = (%s, %d), want (measured, 12)", snap.Memory.MajFltStatus, snap.Memory.MajFlt)
	}
	d := diff.Compare(nil, nil, snap)
	if d.ExitCode != diff.ExitBlocked || d.BlockedBy != "mem_floor" {
		t.Fatalf("expected mem_floor breach (7.7058 < 8.0), got exit=%d blocked_by=%q", d.ExitCode, d.BlockedBy)
	}
}

func TestMemoryObservationsRoundTrip(t *testing.T) {
	descs, obs := MemoryObservations(diff.MemoryInput{
		MinMemAvailStatus: diff.StatusMeasured,
		MinMemAvailGiB:    7.25,
		RssFileStatus:     diff.StatusMeasured,
		RssFileDeltaGiB:   0.5,
		MajFltStatus:      diff.StatusMeasured,
		MajFlt:            4,
	})
	unavailable := map[string]string{
		"source": "not captured",
		"ptx":    "not captured",
		"cubin":  "not captured",
		"sass":   "not captured",
	}
	capIn := &cudaprof.Capture{
		Profile:         &profile.Profile{SampleType: []*profile.ValueType{{Type: "samples", Unit: "count"}}},
		SystemInfo:      &cudaprof.SystemInfo{GPUName: "NVIDIA GB10", SMArch: "sm_121a"},
		Files:           map[string][]byte{"capture-status.json": []byte(`{"status":{"collector_finalized":true,"run_completeness":"complete"}}`)},
		CodeUnavailable: unavailable,
		Descriptors:     descs,
		Observations:    obs,
	}
	var buf bytes.Buffer
	if err := cudaprof.Write(&buf, capIn); err != nil {
		t.Fatalf("cudaprof.Write: %v", err)
	}
	capOut, err := cudaprof.Read(bytes.NewReader(buf.Bytes()))
	if err != nil {
		t.Fatalf("cudaprof.Read: %v", err)
	}
	snap := SnapshotFromCapture(capOut, SnapshotOptions{
		CaptureSHA256: "c1", BinarySHA256: "b1", PromptSHA256: "p1",
		ParityReceipt: &Receipt{
			ParityInput: diff.ParityInput{
				CaptureSHA256: "c1", BinarySHA256: "b1", PromptSHA256: "p1",
				Passed: true, TokenAgree: 64, TokenTotal: 64, FirstDiffPos: -1,
			},
		},
	})
	if snap.Memory.MinMemAvailStatus != diff.StatusMeasured || math.Abs(snap.Memory.MinMemAvailGiB-7.25) > 1e-6 {
		t.Fatalf("MinMemAvail = (%s, %v), want (measured, 7.25)", snap.Memory.MinMemAvailStatus, snap.Memory.MinMemAvailGiB)
	}
	if snap.Memory.RssFileStatus != diff.StatusMeasured || math.Abs(snap.Memory.RssFileDeltaGiB-0.5) > 1e-6 {
		t.Fatalf("RssFileDelta = (%s, %v), want (measured, 0.5)", snap.Memory.RssFileStatus, snap.Memory.RssFileDeltaGiB)
	}
	if snap.Memory.MajFltStatus != diff.StatusMeasured || snap.Memory.MajFlt != 4 {
		t.Fatalf("MajFlt = (%s, %d), want (measured, 4)", snap.Memory.MajFltStatus, snap.Memory.MajFlt)
	}
	d := diff.Compare(nil, nil, snap)
	if d.ExitCode != diff.ExitBlocked || d.BlockedBy != "mem_floor" {
		t.Fatalf("expected mem_floor breach, got exit=%d blocked_by=%q", d.ExitCode, d.BlockedBy)
	}
	agent := RenderAgent(d, RenderOptions{})
	if !strings.Contains(agent, "7.25GiB") || strings.Contains(agent, "UNMEASURED (BLIND_SPOT): memory.") {
		t.Fatalf("unexpected RenderAgent output:\n%s", agent)
	}

	// Unsupported observations must also pass cudaprof.Write validation and stay non-pass.
	uDescs, uObs := MemoryObservations(diff.MemoryInput{
		MinMemAvailStatus: diff.StatusUnsupported,
		RssFileStatus:     diff.StatusUnsupported,
		MajFltStatus:      diff.StatusUnsupported,
	})
	uCap := &cudaprof.Capture{
		Profile:         &profile.Profile{SampleType: []*profile.ValueType{{Type: "samples", Unit: "count"}}},
		Files:           map[string][]byte{"capture-status.json": []byte(`{"status":{"collector_finalized":true,"run_completeness":"complete"}}`)},
		CodeUnavailable: unavailable,
		Descriptors:     uDescs,
		Observations:    uObs,
	}
	var uBuf bytes.Buffer
	if err := cudaprof.Write(&uBuf, uCap); err != nil {
		t.Fatalf("cudaprof.Write unsupported: %v", err)
	}
	uRead, err := cudaprof.Read(bytes.NewReader(uBuf.Bytes()))
	if err != nil {
		t.Fatalf("cudaprof.Read unsupported: %v", err)
	}
	uSnap := SnapshotFromCapture(uRead, SnapshotOptions{})
	if uSnap.Memory.MinMemAvailStatus == diff.StatusMeasured || uSnap.Memory.RssFileStatus == diff.StatusMeasured || uSnap.Memory.MajFltStatus == diff.StatusMeasured {
		t.Fatalf("unsupported observations should not become measured: %+v", uSnap.Memory)
	}
}
