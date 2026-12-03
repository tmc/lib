package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/host/perfetto"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

type parsedSimplifiedTrace struct {
	trackOrder      []string
	trackByUUID     map[uint64]string
	uuidByTrack     map[string]uint64
	eventsByTrack   map[string][]parsedTraceEvent
	sha256Count     int
	outFlows        map[uint64]bool
	inFlows         map[uint64]bool
	totalPacketSize int
}

type parsedTraceEvent struct {
	name        string
	eventType   uint64
	ts          uint64
	annotations map[string]string
}

func parseSimplifiedTrace(t *testing.T, data []byte) parsedSimplifiedTrace {
	t.Helper()
	root := comparisonProtoFields(t, data)
	packets := root[perfetto.FieldTracePacket].bytes
	if len(packets) == 0 {
		t.Fatal("no TracePacket messages decoded from .pftrace")
	}
	out := parsedSimplifiedTrace{
		trackByUUID:     make(map[uint64]string),
		uuidByTrack:     make(map[string]uint64),
		eventsByTrack:   make(map[string][]parsedTraceEvent),
		outFlows:        make(map[uint64]bool),
		inFlows:         make(map[uint64]bool),
		totalPacketSize: len(data),
	}
	for _, pkt := range packets {
		pf := comparisonProtoFields(t, pkt)
		if tdBytes := pf[perfetto.FieldPacketTrackDesc].bytes; len(tdBytes) > 0 {
			td := comparisonProtoFields(t, tdBytes[0])
			uuid := td[perfetto.FieldTrackDescUUID].value
			var name string
			if n := td[perfetto.FieldTrackDescName].bytes; len(n) > 0 {
				name = string(n[0])
			}
			if name != "" {
				out.trackOrder = append(out.trackOrder, name)
				out.trackByUUID[uuid] = name
				out.uuidByTrack[name] = uuid
			}
		}
		if teBytes := pf[perfetto.FieldPacketTrackEvent].bytes; len(teBytes) > 0 {
			te := comparisonProtoFields(t, teBytes[0])
			trackUUID := te[perfetto.FieldTrackEventTrackUUID].value
			evType := te[perfetto.FieldTrackEventType].value
			ts := pf[perfetto.FieldPacketTimestamp].value
			var name string
			if n := te[perfetto.FieldTrackEventName].bytes; len(n) > 0 {
				name = string(n[0])
			}
			ann := make(map[string]string)
			for _, daBytes := range te[perfetto.FieldTrackEventDebugAnnotations].bytes {
				da := comparisonProtoFields(t, daBytes)
				var k, v string
				if kb := da[perfetto.FieldDebugAnnotationName].bytes; len(kb) > 0 {
					k = string(kb[0])
				}
				if vb := da[perfetto.FieldDebugAnnotationStringValue].bytes; len(vb) > 0 {
					v = string(vb[0])
				}
				if k == "cudaprof_capture_sha256" {
					out.sha256Count++
				}
				if k != "" {
					ann[k] = v
				}
			}
			for _, f := range parseFixed64Field(t, teBytes[0], 47) {
				out.outFlows[f] = true
			}
			for _, f := range parseFixed64Field(t, teBytes[0], 48) {
				out.inFlows[f] = true
			}
			tname := out.trackByUUID[trackUUID]
			out.eventsByTrack[tname] = append(out.eventsByTrack[tname], parsedTraceEvent{
				name:        name,
				eventType:   evType,
				ts:          ts,
				annotations: ann,
			})
		}
	}
	return out
}

func parseFixed64Field(t *testing.T, data []byte, wantField int) []uint64 {
	t.Helper()
	var out []uint64
	for len(data) > 0 {
		tag, n := binary.Uvarint(data)
		if n <= 0 {
			t.Fatal("invalid protobuf tag")
		}
		data = data[n:]
		number := int(tag >> 3)
		switch tag & 7 {
		case 0:
			_, n := binary.Uvarint(data)
			if n <= 0 {
				t.Fatal("invalid varint")
			}
			data = data[n:]
		case 1:
			if len(data) < 8 {
				t.Fatal("short fixed64")
			}
			if number == wantField {
				out = append(out, binary.LittleEndian.Uint64(data[:8]))
			}
			data = data[8:]
		case 2:
			size, n := binary.Uvarint(data)
			if n <= 0 || size > uint64(len(data)-n) {
				t.Fatal("invalid length")
			}
			data = data[n+int(size):]
		case 5:
			if len(data) < 4 {
				t.Fatal("short fixed32")
			}
			data = data[4:]
		default:
			t.Fatal("invalid protobuf wire type")
		}
	}
	return out
}

func TestExportSimplifiedTrackOrderAndFeatures(t *testing.T) {
	b := newJournalBuilder()
	// NVTX ranges across two different OS threads (tid 100 and tid 200) -> must consolidate onto one track.
	b.traceMarker("batch", "dspark", 1, markerFlagStart, 4242, 100, 1_000_000)
	b.traceMarker("token", "dspark", 2, markerFlagStart, 4242, 200, 1_100_000)
	b.traceMarker("token", "dspark", 2, markerFlagEnd, 4242, 200, 3_000_000)
	b.traceMarker("batch", "dspark", 1, markerFlagEnd, 4242, 100, 20_000_000)

	// Burst 1: 3 contiguous unaligned ds4_q8_0_matvec kernels (1.1 ms .. 1.6 ms) with external correlation 77.
	b.traceActivity("kernel", "ds4_q8_0_matvec", 0, 14, 1_100_000, 1_250_000, 10)
	b.traceActivity("kernel", "ds4_q8_0_matvec", 0, 14, 1_300_000, 1_450_000, 11)
	b.traceActivity("kernel", "ds4_q8_0_matvec", 0, 14, 1_500_000, 1_650_000, 12)
	b.append(wire.KindExternal, map[string]any{
		"kind": "external", "correlation": uint32(10),
		"external_kind": uint32(cupti.ExternalCorrelationKindCustom0), "external_id": uint64(77),
	})

	// 5 ms GPU idle canyon (1.65 ms .. 6.65 ms) with overlapping StreamSynchronize on device + blocking host cuStreamSynchronize.
	b.traceActivity("sync", "ActivitySynchronizationTypeStreamSynchronize", 0, 0xffffffff, 1_700_000, 6_500_000, 20)
	b.append(wire.KindAPI, map[string]any{
		"kind": "api", "domain": "driver",
		"start": uint64(1_660_000), "end": uint64(6_600_000),
		"process_id": uint32(4242), "thread_id": uint32(100),
		"correlation": uint32(20), "callback_id": uint32(cupti.DriverCBIDCuStreamSynchronize),
	})
	// Sub-1ms host launch API that must be dropped from Blocking Host APIs.
	b.append(wire.KindAPI, map[string]any{
		"kind": "api", "domain": "driver",
		"start": uint64(1_050_000), "end": uint64(1_090_000),
		"process_id": uint32(4242), "thread_id": uint32(100),
		"correlation": uint32(10), "callback_id": uint32(cupti.DriverCBIDCuLaunchKernel),
	})

	// Burst 2: aligned Q8_1 matvec kernels (6.65 ms .. 7.20 ms).
	b.traceActivity("kernel", "ds4_q8_0_matvec_q8_1_aligned", 0, 14, 6_650_000, 6_900_000, 30)
	b.traceActivity("kernel", "ds4_q8_0_matvec_q8_1_aligned", 0, 14, 6_950_000, 7_200_000, 31)
	// Memcpy burst (7.30 ms .. 7.60 ms) separated onto Track 6.
	b.append(wire.KindActivity, map[string]any{
		"kind": "activity", "subtype": "memcpy", "valid": true, "name": "DtoD",
		"start": uint64(7_300_000), "end": uint64(7_400_000),
		"device": uint32(0), "stream": uint32(14), "correlation": uint32(40), "bytes": uint64(4096),
	})
	b.append(wire.KindActivity, map[string]any{
		"kind": "activity", "subtype": "memcpy", "valid": true, "name": "DtoD",
		"start": uint64(7_450_000), "end": uint64(7_600_000),
		"device": uint32(0), "stream": uint32(14), "correlation": uint32(41), "bytes": uint64(8192),
	})

	// external-stacks-v1.json mapping ExternalID 77 -> Go caller.
	extTable := cudaprof.ExternalStackTable{
		Version: 1,
		Stacks: []cudaprof.ExternalStackRecord{
			{
				ExternalKind: uint32(cupti.ExternalCorrelationKindCustom0),
				ExternalID:   77,
				Frames: []string{
					"runtime.goexit (asm_arm64.s:1223)",
					"github.com/tmc/lib/examples/ds4-min.(*cudaSession).launchMatvec (cuda_session_linux.go:1182)",
				},
			},
		},
	}
	extBytes, err := json.Marshal(extTable)
	if err != nil {
		t.Fatal(err)
	}

	// stacks-go-4242.pprof with a Go CPU hotspot.
	cpuProf := &profile.Profile{
		SampleType: []*profile.ValueType{{Type: "cpu", Unit: "nanoseconds"}},
	}
	fn := &profile.Function{ID: 1, Name: "github.com/tmc/lib/examples/ds4-min.compileKernel", Filename: "jit.go"}
	loc := &profile.Location{ID: 1, Line: []profile.Line{{Function: fn, Line: 88}}}
	cpuProf.Function = []*profile.Function{fn}
	cpuProf.Location = []*profile.Location{loc}
	cpuProf.Sample = []*profile.Sample{{Location: []*profile.Location{loc}, Value: []int64{50_000_000}}}
	var cpuBuf bytes.Buffer
	if err := cpuProf.Write(&cpuBuf); err != nil {
		t.Fatal(err)
	}

	// Status with target_environment.executable.go identity.
	status := completeStatus()
	status["target_environment"] = map[string]any{
		"executable": map[string]any{
			"path": "/usr/local/bin/ds4-min",
			"go": map[string]any{
				"go_version":   "go1.27.4",
				"main_module":  "github.com/tmc/lib/examples",
				"vcs_revision": "0dc50c19e1deadbeef",
			},
		},
	}

	files := map[string][]byte{
		"capture.journal":         b.finalize(),
		"external-stacks-v1.json": extBytes,
		"stacks-go-4242.pprof":    cpuBuf.Bytes(),
	}
	cap := testCapture(files, status)
	dir := t.TempDir()
	capPath := filepath.Join(dir, "sample.pprof")
	outPath := filepath.Join(dir, "sample-simplified.pftrace")
	writeCaptureToFile(t, capPath, cap)

	if err := runExport(context.Background(), []string{"-simplified", "-o", outPath, capPath}); err != nil {
		t.Fatalf("runExport -simplified: %v", err)
	}
	data, err := os.ReadFile(outPath)
	if err != nil {
		t.Fatal(err)
	}
	parsed := parseSimplifiedTrace(t, data)

	// 1. Verify exact pinned top-level track order.
	wantOrder := []string{
		simplifiedTrackFindings,
		simplifiedTrackNVTX,
		simplifiedTrackGoHost,
		simplifiedTrackIdleCanyons,
		simplifiedTrackOpRollup,
		simplifiedTrackBlockingAPI,
		simplifiedTrackSyncMemcpy,
	}
	if len(parsed.trackOrder) < len(wantOrder) {
		t.Fatalf("tracks = %v, want prefix %v", parsed.trackOrder, wantOrder)
	}
	for i, want := range wantOrder {
		if parsed.trackOrder[i] != want {
			t.Errorf("track[%d] = %q, want %q (all=%v)", i, parsed.trackOrder[i], want, parsed.trackOrder)
		}
	}

	// 2. Verify Diagnostic Findings contains Go binary identity, top idle canyon, and unaligned hot family.
	var sawGoIdentity, sawIdleFinding, sawUnalignedFinding bool
	for _, ev := range parsed.eventsByTrack[simplifiedTrackFindings] {
		if strings.Contains(ev.name, "Go binary: github.com/tmc/lib/examples (go1.27.4") {
			sawGoIdentity = true
		}
		if strings.Contains(ev.name, "Top idle canyon:") && strings.Contains(ev.name, "host-behind") {
			sawIdleFinding = true
		}
		if strings.Contains(ev.name, "Unaligned Q8_0 Matvec (ds4_q8_0_matvec)") {
			sawUnalignedFinding = true
		}
	}
	if !sawGoIdentity {
		t.Errorf("missing Go binary identity in %s", simplifiedTrackFindings)
	}
	if !sawIdleFinding {
		t.Errorf("missing top idle canyon finding in %s", simplifiedTrackFindings)
	}
	if !sawUnalignedFinding {
		t.Errorf("missing unaligned ds4_q8_0_matvec finding in %s", simplifiedTrackFindings)
	}

	// 3. Verify Consolidated NVTX merged both threads onto one track without spawning per-thread NVTX tracks.
	var nvtxNames []string
	for _, ev := range parsed.eventsByTrack[simplifiedTrackNVTX] {
		if ev.eventType == perfetto.TrackEventTypeSliceBegin {
			nvtxNames = append(nvtxNames, ev.name)
		}
	}
	if !slices.Contains(nvtxNames, "dspark/batch") || !slices.Contains(nvtxNames, "dspark/token") {
		t.Errorf("NVTX slices = %v, want dspark/batch and dspark/token consolidated on %s", nvtxNames, simplifiedTrackNVTX)
	}

	// 4. Verify Go Host / Stacks carries external-stacks-v1.json and stacks-go-*.pprof attribution.
	var sawExtStack, sawCPUHotspot bool
	for _, ev := range parsed.eventsByTrack[simplifiedTrackGoHost] {
		if ev.annotations["go.provenance"] == "dynamic_external_stack" && strings.Contains(ev.annotations["go.func"], "launchMatvec") && ev.annotations["go.file_line"] == "cuda_session_linux.go:1182" {
			sawExtStack = true
		}
		if ev.annotations["go.provenance"] == "go_cpu_pprof" && strings.Contains(ev.annotations["go.func"], "compileKernel") {
			sawCPUHotspot = true
		}
	}
	if !sawExtStack {
		t.Errorf("missing dynamic_external_stack event on %s", simplifiedTrackGoHost)
	}
	if !sawCPUHotspot {
		t.Errorf("missing go_cpu_pprof event on %s", simplifiedTrackGoHost)
	}

	// 5. Verify >= 1 ms GPU Idle Canyon exists despite overlapping StreamSynchronize.
	var idleBegins []string
	for _, ev := range parsed.eventsByTrack[simplifiedTrackIdleCanyons] {
		if ev.eventType == perfetto.TrackEventTypeSliceBegin {
			idleBegins = append(idleBegins, ev.name)
		}
	}
	if len(idleBegins) != 1 || !strings.Contains(idleBegins[0], "IDLE 5.0 ms [host-behind]") {
		t.Errorf("idle canyons = %v, want single ~5.0 ms [host-behind] canyon", idleBegins)
	}

	// 6. Verify Coalesced Op/Family Rollup distinguishes unaligned Q8_0 from aligned Q8_1 and coalesces bursts.
	var opNames []string
	for _, ev := range parsed.eventsByTrack[simplifiedTrackOpRollup] {
		if ev.eventType == perfetto.TrackEventTypeSliceBegin {
			opNames = append(opNames, ev.name)
		}
	}
	if len(opNames) != 2 {
		t.Fatalf("coalesced op bursts = %v, want 2 (unaligned Q8_0 + aligned Q8_1)", opNames)
	}
	if !strings.Contains(opNames[0], "Unaligned Q8_0 Matvec (ds4_q8_0_matvec)") || !strings.Contains(opNames[0], "3x") {
		t.Errorf("burst[0] = %q, want Unaligned Q8_0 Matvec (3x)", opNames[0])
	}
	if !strings.Contains(opNames[1], "Q8_1 Aligned Matvec") || !strings.Contains(opNames[1], "2x") {
		t.Errorf("burst[1] = %q, want Q8_1 Aligned Matvec (2x)", opNames[1])
	}

	// 7. Verify Blocking Host APIs decodes cuStreamSynchronize (not "driver"), drops sub-1ms cuLaunchKernel, and links via flow arrows.
	var apiNames []string
	for _, ev := range parsed.eventsByTrack[simplifiedTrackBlockingAPI] {
		if ev.eventType == perfetto.TrackEventTypeSliceBegin {
			apiNames = append(apiNames, ev.name)
		}
	}
	if len(apiNames) != 1 || apiNames[0] != "cuStreamSynchronize" {
		t.Errorf("blocking host APIs = %v, want [cuStreamSynchronize]", apiNames)
	}
	if len(parsed.outFlows) == 0 || len(parsed.inFlows) == 0 {
		t.Errorf("expected CorrelationID flow arrows between blocking API and GPU, got out=%v in=%v", parsed.outFlows, parsed.inFlows)
	}

	// 8. Verify Sync & Memcpy separated off compute track and stream 0xffffffff renamed.
	var sawSync, sawMemcpy bool
	for _, ev := range parsed.eventsByTrack[simplifiedTrackSyncMemcpy] {
		if ev.eventType != perfetto.TrackEventTypeSliceBegin {
			continue
		}
		if ev.annotations["kind"] == "sync" && ev.annotations["stream"] == "default/null stream" {
			sawSync = true
		}
		if ev.annotations["kind"] == "memcpy" && strings.Contains(ev.name, "2x") {
			sawMemcpy = true
		}
	}
	if !sawSync || !sawMemcpy {
		t.Errorf("sync & memcpy track missing expected entries: sawSync=%v sawMemcpy=%v", sawSync, sawMemcpy)
	}

	// 9. Verify cudaprof_capture_sha256 is NOT repeated on every slice (emitted only on summary track + qualification receipt).
	if parsed.sha256Count > 2 {
		t.Errorf("cudaprof_capture_sha256 repeated %d times on TrackEvents, want <= 2", parsed.sha256Count)
	}
}

func TestExportSimplifiedStaticSrcFallback(t *testing.T) {
	dir := t.TempDir()
	srcFile := filepath.Join(dir, "launch.go")
	srcCode := `package demo
func launchMatvec() {
	_ = "ds4_q8_0_matvec"
}
`
	if err := os.WriteFile(srcFile, []byte(srcCode), 0o600); err != nil {
		t.Fatal(err)
	}

	b := newJournalBuilder()
	b.traceActivity("kernel", "ds4_q8_0_matvec", 0, 14, 1_000_000, 2_000_000, 1)
	cap := testCapture(map[string][]byte{"capture.journal": b.finalize()}, completeStatus())
	capPath := filepath.Join(dir, "static.pprof")
	outPath := filepath.Join(dir, "static-simplified.pftrace")
	writeCaptureToFile(t, capPath, cap)

	if err := runExport(context.Background(), []string{"-simplified", "-src", dir, "-o", outPath, capPath}); err != nil {
		t.Fatalf("runExport -simplified -src: %v", err)
	}
	data, err := os.ReadFile(outPath)
	if err != nil {
		t.Fatal(err)
	}
	parsed := parseSimplifiedTrace(t, data)

	var sawStaticOnRollup bool
	for _, ev := range parsed.eventsByTrack[simplifiedTrackOpRollup] {
		if ev.eventType == perfetto.TrackEventTypeSliceBegin &&
			ev.annotations["go.provenance"] == "static_callgraph" &&
			ev.annotations["go.func"] == "demo.launchMatvec" &&
			strings.HasSuffix(ev.annotations["go.file_line"], "launch.go:3") {
			sawStaticOnRollup = true
		}
	}
	if !sawStaticOnRollup {
		t.Errorf("expected static_callgraph go.func/go.file_line on %s", simplifiedTrackOpRollup)
	}
}

func TestExportSimplifiedSizeReductionVsRaw(t *testing.T) {
	b := newJournalBuilder()
	// Emit 2,000 micro-kernels + 2,000 sub-1ms host launch APIs.
	ts := uint64(10_000_000)
	for i := uint32(1); i <= 2000; i++ {
		b.append(wire.KindAPI, map[string]any{
			"kind": "api", "domain": "driver",
			"start": ts, "end": ts + 20_000,
			"process_id": uint32(100), "thread_id": uint32(100 + (i % 4)),
			"correlation": i, "callback_id": uint32(cupti.DriverCBIDCuLaunchKernel),
		})
		b.traceActivity("kernel", "ds4_q8_0_matvec_q8_1_aligned", 0, 14, ts+30_000, ts+50_000, i)
		ts += 60_000
	}
	cap := testCapture(map[string][]byte{"capture.journal": b.finalize()}, completeStatus())
	dir := t.TempDir()
	capPath := filepath.Join(dir, "large.pprof")
	rawOut := filepath.Join(dir, "raw.pftrace")
	simpOut := filepath.Join(dir, "simp.pftrace")
	writeCaptureToFile(t, capPath, cap)

	if err := runExport(context.Background(), []string{"-o", rawOut, capPath}); err != nil {
		t.Fatalf("raw export: %v", err)
	}
	if err := runExport(context.Background(), []string{"-simplified", "-o", simpOut, capPath}); err != nil {
		t.Fatalf("simplified export: %v", err)
	}
	rawInfo, err := os.Stat(rawOut)
	if err != nil {
		t.Fatal(err)
	}
	simpInfo, err := os.Stat(simpOut)
	if err != nil {
		t.Fatal(err)
	}
	if simpInfo.Size()*10 >= rawInfo.Size() {
		t.Errorf("expected >=90%% size reduction: raw=%d bytes, simplified=%d bytes", rawInfo.Size(), simpInfo.Size())
	}
}

func TestExportSimplifiedSGLangPythonAndMultiProcess(t *testing.T) {
	b := newJournalBuilder()
	const ms = uint64(1_000_000)

	// NVTX batch scope on GPU Worker PID 1003.
	b.traceMarker("decode_batch", "sglang", 1, markerFlagStart, 1003, 1003, 1*ms)
	b.traceMarker("decode_batch", "sglang", 1, markerFlagEnd, 1003, 1003, 25*ms)

	// Burst 1: SGLang kernels before 10 ms idle canyon.
	b.traceActivity("kernel", "sgl_kernel::fused_add_rms_norm_kernel", 0, 7, 1*ms, 2*ms, 10)
	b.traceActivity("kernel", "flashinfer::BatchDecodeWithPagedKVCacheKernel", 0, 7, 2*ms, 3*ms, 11)
	b.append(wire.KindAPI, map[string]any{
		"kind": "api", "domain": "driver",
		"start": uint64(1 * ms), "end": uint64(1_500_000),
		"process_id": uint32(1003), "thread_id": uint32(1003),
		"correlation": uint32(11), "callback_id": uint32(cupti.DriverCBIDCuLaunchKernel),
	})

	// 10 ms GPU idle canyon (3 ms .. 13 ms) while Tokenizer PID 1001 & Scheduler PID 1002 run.
	// Burst 2: CUTLASS GEMM, Triton, NCCL, Sampling/Top-K.
	b.traceActivity("kernel", "cutlass_80_tensorop_bf16_gemm", 0, 7, 13*ms, 15*ms, 20)
	b.traceActivity("kernel", "triton_poi_fused_silu_mul_0", 0, 7, 15*ms, 17*ms, 21)
	b.traceActivity("kernel", "ncclDevKernel_AllReduce_SUM_f16", 0, 7, 17*ms, 19*ms, 22)
	b.traceActivity("kernel", "top_k_top_p_sampling_from_probs_kernel", 0, 7, 19*ms, 21*ms, 23)

	// Python wall samples for Tokenizer (PID 1001), Scheduler (PID 1002), GPU Worker (PID 1003).
	tokWall := mustMarshalJSONL(t,
		cudaprof.StackSample{
			Version: 1, Type: "sample", Process: "sglang::tokenizer", PID: 1001, Session: "s1", Generation: 1,
			Language: "python", TID: 1001, Time: 4 * ms, Clock: "monotonic", Status: "clock_unavailable",
			Provenance: "wall_stack_snapshot",
			Frames: []cudaprof.StackFrame{
				{Function: "TokenizerManager.tokenize_request", File: "/opt/sglang/srt/managers/tokenizer_manager.py", Line: 42},
			},
		},
		cudaprof.StackSample{
			Version: 1, Type: "sample", Process: "sglang::tokenizer", PID: 1001, Session: "s1", Generation: 1,
			Language: "python", TID: 1001, Time: 6 * ms, Clock: "monotonic", Status: "clock_unavailable",
			Provenance: "wall_stack_snapshot",
			Frames: []cudaprof.StackFrame{
				{Function: "Socket.send_pyobj", File: "/usr/lib/python3/zmq/sugar/socket.py", Line: 740},
			},
		},
	)
	schedWall := mustMarshalJSONL(t,
		cudaprof.StackSample{
			Version: 1, Type: "sample", Process: "sglang::scheduler", PID: 1002, Session: "s1", Generation: 1,
			Language: "python", TID: 1002, Time: 5 * ms, Clock: "monotonic", Status: "clock_unavailable",
			Provenance: "wall_stack_snapshot",
			Frames: []cudaprof.StackFrame{
				{Function: "Scheduler.get_next_batch_to_run", File: "/opt/sglang/srt/managers/scheduler.py", Line: 188},
			},
		},
		cudaprof.StackSample{
			Version: 1, Type: "sample", Process: "sglang::scheduler", PID: 1002, Session: "s1", Generation: 1,
			Language: "python", TID: 1002, Time: 9 * ms, Clock: "monotonic", Status: "clock_unavailable",
			Provenance: "wall_stack_snapshot",
			Frames: []cudaprof.StackFrame{
				{Function: "Scheduler.get_next_batch_to_run", File: "/opt/sglang/srt/managers/scheduler.py", Line: 188},
			},
		},
	)
	workerWall := mustMarshalJSONL(t,
		cudaprof.StackSample{
			Version: 1, Type: "sample", Process: "sglang::tp_worker", PID: 1003, Session: "s1", Generation: 1,
			Language: "python", TID: 1003, Time: 2 * ms, Clock: "monotonic", Status: "clock_unavailable",
			Provenance: "wall_stack_snapshot",
			Frames: []cudaprof.StackFrame{
				{Function: "ModelRunner.forward_decode", File: "/opt/sglang/srt/model_executor/model_runner.py", Line: 310},
			},
		},
	)

	files := map[string][]byte{
		"capture.journal":               b.finalize(),
		"stacks-python-wall-1001.jsonl": tokWall,
		"stacks-python-wall-1002.jsonl": schedWall,
		"stacks-python-wall-1003.jsonl": workerWall,
	}
	cap := testCapture(files, completeStatus())
	dir := t.TempDir()
	capPath := filepath.Join(dir, "sglang.pprof")
	outPath := filepath.Join(dir, "sglang-simplified.pftrace")
	writeCaptureToFile(t, capPath, cap)

	if err := runExport(context.Background(), []string{"-simplified", "-o", outPath, capPath}); err != nil {
		t.Fatalf("runExport -simplified: %v", err)
	}
	data, err := os.ReadFile(outPath)
	if err != nil {
		t.Fatal(err)
	}
	parsed := parseSimplifiedTrace(t, data)

	// 1. Verify multi-process Host · Python tracks appear directly above GPU Idle Canyons.
	wantTracks := []string{
		simplifiedTrackFindings,
		simplifiedTrackNVTX,
		"2. Host · Python [Tokenizer · PID 1001]",
		"2. Host · Python [Scheduler · PID 1002]",
		"2. Host · Python [GPU Worker · PID 1003]",
		simplifiedTrackIdleCanyons,
		simplifiedTrackOpRollup,
	}
	for i, want := range wantTracks {
		if i >= len(parsed.trackOrder) || parsed.trackOrder[i] != want {
			t.Fatalf("track[%d] = %q, want %q (all=%v)", i, func() string {
				if i < len(parsed.trackOrder) {
					return parsed.trackOrder[i]
				}
				return "<missing>"
			}(), want, parsed.trackOrder)
		}
	}

	// 2. Verify Diagnostic Findings reports multi-process topology.
	var sawTopo bool
	for _, ev := range parsed.eventsByTrack[simplifiedTrackFindings] {
		if strings.Contains(ev.name, "Multi-process:") &&
			strings.Contains(ev.name, "Tokenizer (PID 1001)") &&
			strings.Contains(ev.name, "Scheduler (PID 1002)") &&
			strings.Contains(ev.name, "GPU Worker (PID 1003)") {
			sawTopo = true
		}
	}
	if !sawTopo {
		t.Errorf("missing multi-process topology finding in %s", simplifiedTrackFindings)
	}

	// 3. Verify idle canyon carries overlapping Python attribution.
	var sawPyIdle bool
	for _, ev := range parsed.eventsByTrack[simplifiedTrackIdleCanyons] {
		if ev.eventType == perfetto.TrackEventTypeSliceBegin && ev.annotations["python.func"] != "" {
			sawPyIdle = true
		}
	}
	if !sawPyIdle {
		t.Errorf("expected overlapping python.func annotation on %s", simplifiedTrackIdleCanyons)
	}

	// 4. Verify all 6 SGLang / PyTorch op families classified cleanly on Track 4.
	seenFamilies := make(map[string]bool)
	for _, ev := range parsed.eventsByTrack[simplifiedTrackOpRollup] {
		if ev.eventType == perfetto.TrackEventTypeSliceBegin {
			seenFamilies[ev.annotations["family"]] = true
		}
	}
	for _, wantFam := range []string{
		"RoPE / RMSNorm",
		"FlashInfer / Attention",
		"cuBLAS / CUTLASS GEMM",
		"Triton",
		"Collective / NVLink",
		"Sampling / Top-K",
	} {
		if !seenFamilies[wantFam] {
			t.Errorf("missing op family %q in %s (got %v)", wantFam, simplifiedTrackOpRollup, seenFamilies)
		}
	}
}
