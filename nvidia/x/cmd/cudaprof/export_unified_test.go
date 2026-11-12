package main

import (
	"archive/tar"
	"bytes"
	"context"
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/cudacapture"
	"github.com/tmc/lib/nvidia/x/cudaprof/tracecontract"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
	"github.com/tmc/lib/nvidia/x/ncclinspector"
	"github.com/tmc/lib/nvidia/x/perfetto"
)

func writeCaptureToFile(t *testing.T, path string, cap *cudacapture.Capture) {
	t.Helper()
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := cudacapture.Write(f, cap); err != nil {
		_ = f.Close()
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
}

func TestUnifiedPerfettoExport(t *testing.T) {
	b := newJournalBuilder()
	// 1. Host CPU API span (1000..1800)
	b.append(wire.KindAPI, map[string]any{
		"kind": "api", "domain": "driver",
		"start": uint64(1_000), "end": uint64(1_800),
		"process_id": uint32(4242), "thread_id": uint32(100),
		"correlation": uint32(1), "callback_id": uint32(307),
	})
	// 2. NVTX range (1200..9000)
	b.traceMarker("decode_step_0", "llm", 1, markerFlagStart, 4242, 100, 1_200)
	b.traceMarker("decode_step_0", "llm", 1, markerFlagEnd, 4242, 100, 9_000)
	// 3. CUPTI kernel (2000..5000), memcpy (5200..6000), and CUDA Graph nodes (6200..8500)
	b.append(wire.KindActivity, map[string]any{
		"kind": "activity", "subtype": "kernel", "valid": true,
		"name": "megakernel_decode", "start": uint64(2_000), "end": uint64(5_000),
		"device": uint32(0), "stream": uint32(7), "correlation": uint32(1),
		"grid_x": uint32(128), "grid_y": uint32(1), "grid_z": uint32(1),
		"block_x": uint32(256), "block_y": uint32(1), "block_z": uint32(1),
	})
	b.traceActivity("memcpy", "DtoD", 0, 7, 5_200, 6_000, 2)
	b.append(wire.KindActivity, map[string]any{
		"kind": "activity", "subtype": "graph_trace", "valid": true,
		"name": "cudaGraphLaunch", "start": uint64(6_200), "end": uint64(8_500),
		"device": uint32(0), "stream": uint32(7), "correlation": uint32(3),
		"graph_id": uint32(7),
	})
	b.append(wire.KindActivity, map[string]any{
		"kind": "activity", "subtype": "kernel", "valid": true,
		"name": "graph_rms_norm", "start": uint64(6_300), "end": uint64(7_200),
		"device": uint32(0), "stream": uint32(7), "correlation": uint32(3),
		"graph_id": uint32(7), "graph_node_id": uint64(1),
	})
	b.append(wire.KindActivity, map[string]any{
		"kind": "activity", "subtype": "kernel", "valid": true,
		"name": "graph_qkv_proj", "start": uint64(7_300), "end": uint64(8_400),
		"device": uint32(0), "stream": uint32(7), "correlation": uint32(3),
		"graph_id": uint32(7), "graph_node_id": uint64(2),
	})

	// 4. In-kernel IKET trace (aligned to megakernel_decode)
	iketTrace := iket.Trace{
		StringTable: []string{"dma_load", "mma_compute", "tma_arrive"},
		LocationTable: []iket.Location{
			{SMID: 0, CTAID: [3]int{0, 0, 0}, WarpID: 0},
		},
		Launches: []iket.Launch{
			{
				KernelName: "megakernel_decode",
				GridID:     101,
				GridDimX:   128, GridDimY: 1, GridDimZ: 1,
				BlockDimX: 256, BlockDimY: 1, BlockDimZ: 1,
				WarpLifetimes: []iket.WarpLifetime{
					{LocIdx: 0, StartTs: 0, EndTs: 2800},
				},
				Ranges: []iket.Range{
					{RangeID: 0, RangeNameIdx: 0, RangeType: iket.RangePushPop, StartTs: 100, EndTs: 900, WarpLocIdxs: []int{0}},
					{RangeID: 1, RangeNameIdx: 1, RangeType: iket.RangeStartEnd, StartTs: 950, EndTs: 2500, WarpLocIdxs: []int{0}},
				},
				Markers: []iket.Marker{
					{MarkerNameIdx: 2, Timestamp: 900, LocIdx: 0},
				},
			},
		},
	}
	iketBytes, err := json.Marshal(iketTrace)
	if err != nil {
		t.Fatal(err)
	}

	// 5. NCCL Inspector v4.1 JSONL trace (collective + channel events + p2p)
	ncclJSONL := strings.Join([]string{
		`{"header":{"id":"comm-0xabc","comm_name":"tp_group","rank":0,"n_ranks":8,"nnodes":1},"metadata":{"inspector_output_format_version":"v4.1","git_rev":"deadbeef","rec_mechanism":"plugin","dump_timestamp_us":8,"hostname":"gpu-host","pid":4242},"coll_perf":{"coll":"AllReduce","coll_sn":1,"coll_msg_size_bytes":1048576,"coll_exec_time_us":2,"coll_timing_source":"gpu","coll_algobw_gbs":120.5,"coll_busbw_gbs":210.8,"event_trace_ts":{"coll_start_ts":6,"coll_stop_ts":8,"kernel_events":[{"channel_id":0,"kernel_start_ts":6,"kernel_stop_ts":8,"kernel_record_ts":8}]}}}`,
		`{"header":{"id":"comm-0xabc","comm_name":"tp_group","rank":0,"n_ranks":8,"nnodes":1},"metadata":{"inspector_output_format_version":"v4.1","git_rev":"deadbeef","rec_mechanism":"plugin","dump_timestamp_us":9,"hostname":"gpu-host","pid":4242},"p2p_perf":{"p2p":"Send","p2p_sn":1,"p2p_peer":1,"p2p_msg_size_bytes":65536,"p2p_exec_time_us":1,"p2p_timing_source":"gpu","p2p_algobw_gbs":65.0,"p2p_busbw_gbs":65.0}}`,
	}, "\n") + "\n"

	files := map[string][]byte{
		"capture.journal":      b.finalize(),
		"iket.trace.json":      iketBytes,
		"nccl_inspector.jsonl": []byte(ncclJSONL),
	}
	cap := testCapture(files, completeStatus())

	dir := t.TempDir()
	capPath := filepath.Join(dir, "unified.pprof")
	outPath := filepath.Join(dir, "unified.pftrace")
	writeCaptureToFile(t, capPath, cap)

	if err := runExport(context.Background(), []string{"-o", outPath, capPath}); err != nil {
		t.Fatalf("runExport: %v", err)
	}

	data, err := os.ReadFile(outPath)
	if err != nil {
		t.Fatalf("ReadFile(%s): %v", outPath, err)
	}
	if len(data) == 0 {
		t.Fatal("exported empty .pftrace")
	}

	// Parse every protobuf packet in the .pftrace stream and verify track descriptors and events.
	root := comparisonProtoFields(t, data)
	packets := root[perfetto.FieldTracePacket].bytes
	if len(packets) == 0 {
		t.Fatal("no TracePacket messages decoded from .pftrace")
	}

	trackNames := make(map[string]uint64)
	trackParents := make(map[uint64]uint64)
	sliceNamesByTrack := make(map[uint64][]string)
	sliceBeginsByTrack := make(map[uint64][]uint64)

	for _, pkt := range packets {
		pf := comparisonProtoFields(t, pkt)
		for _, tdBytes := range pf[perfetto.FieldPacketTrackDesc].bytes {
			td := comparisonProtoFields(t, tdBytes)
			uuid := td[perfetto.FieldTrackDescUUID].value
			parent := td[perfetto.FieldTrackDescParentUUID].value
			var name string
			if nb := td[perfetto.FieldTrackDescName].bytes; len(nb) > 0 {
				name = string(nb[0])
			}
			if uuid != 0 {
				trackParents[uuid] = parent
				if name != "" {
					trackNames[name] = uuid
				}
			}
		}
		for _, evBytes := range pf[perfetto.FieldPacketTrackEvent].bytes {
			ev := comparisonProtoFields(t, evBytes)
			uuid := ev[perfetto.FieldTrackEventTrackUUID].value
			evType := ev[perfetto.FieldTrackEventType].value
			ts := pf[perfetto.FieldPacketTimestamp].value
			if nb := ev[perfetto.FieldTrackEventName].bytes; len(nb) > 0 {
				sliceNamesByTrack[uuid] = append(sliceNamesByTrack[uuid], string(nb[0]))
			}
			if evType == perfetto.TrackEventTypeSliceBegin {
				sliceBeginsByTrack[uuid] = append(sliceBeginsByTrack[uuid], ts)
			}
		}
	}

	wantTracks := []string{
		"pid 4242 thread 100",
		"nvtx pid 4242 thread 100",
		"device 0 stream 7",
		"cuda graph 7 envelope",
		"cuda graph 7 node 1",
		"cuda graph 7 node 2",
		"iket launch 0: megakernel_decode (gridId=101)",
		"sm0",
		"CTA (0,0,0)",
		"warp 0",
		"WarpLifeTime",
		"StackedRanges",
		"mma_compute",
		"Marker",
		"nccl comm comm-0xabc rank 0/8",
		"nccl comm comm-0xabc rank 0/8 channel 0",
	}
	for _, want := range wantTracks {
		if trackNames[want] == 0 {
			t.Errorf("missing expected track descriptor %q in unified .pftrace (have: %v)", want, trackNames)
		}
	}

	// Verify IKET parent hierarchy: launch -> sm0 -> CTA (0,0,0) -> warp 0 -> mma_compute.
	launchUUID := trackNames["iket launch 0: megakernel_decode (gridId=101)"]
	smUUID := trackNames["sm0"]
	ctaUUID := trackNames["CTA (0,0,0)"]
	warpUUID := trackNames["warp 0"]
	mmaUUID := trackNames["mma_compute"]
	if trackParents[smUUID] != launchUUID || trackParents[ctaUUID] != smUUID || trackParents[warpUUID] != ctaUUID || trackParents[mmaUUID] != warpUUID {
		t.Errorf("broken IKET track parent chain: launch=%d sm=%d(p=%d) cta=%d(p=%d) warp=%d(p=%d) mma=%d(p=%d)",
			launchUUID, smUUID, trackParents[smUUID], ctaUUID, trackParents[ctaUUID], warpUUID, trackParents[warpUUID], mmaUUID, trackParents[mmaUUID])
	}

	// Verify IKET timestamps are time-aligned to megakernel_decode's start relative to origin (2000 - 1000 = 1000 ns):
	// StackedRanges ("dma_load") starts at offset 100 -> 1000 + 100 = 1100 ns.
	stackedUUID := trackNames["StackedRanges"]
	if starts := sliceBeginsByTrack[stackedUUID]; len(starts) != 1 || starts[0] != 1_100 {
		t.Errorf("IKET StackedRanges start timestamps = %v, want [1100]", starts)
	}
	// mma_compute starts at offset 950 -> 1000 + 950 = 1950 ns.
	if starts := sliceBeginsByTrack[mmaUUID]; len(starts) != 1 || starts[0] != 1_950 {
		t.Errorf("IKET mma_compute start timestamps = %v, want [1950]", starts)
	}

	// Verify NCCL collective track slices ("AllReduce" and "Send").
	ncclUUID := trackNames["nccl comm comm-0xabc rank 0/8"]
	ncclSlices := strings.Join(sliceNamesByTrack[ncclUUID], ",")
	if !strings.Contains(ncclSlices, "AllReduce") || !strings.Contains(ncclSlices, "Send") {
		t.Errorf("NCCL track slices = %q, want AllReduce and Send", ncclSlices)
	}
}

func TestExportCompareLargeCaptureAndStepWindow(t *testing.T) {
	// Build a multi-iteration capture with 12 iterations, each containing a marker
	// kernel ("Embed") plus 8 follower kernels so we can test both byte limits and
	// -steps N window filtering.
	buildMultiStepRecs := func(iterations, followersPerIter int, dur uint64) []rec {
		var recs []rec
		ts := uint64(1_000)
		for it := 0; it < iterations; it++ {
			recs = append(recs, rec{
				subtype: "kernel",
				name:    "Embed",
				start:   ts,
				end:     ts + dur,
				stream:  1,
			})
			ts += dur + 100
			for f := 0; f < followersPerIter; f++ {
				recs = append(recs, rec{
					subtype: "kernel",
					name:    "DecodeLayerKernel",
					start:   ts,
					end:     ts + dur,
					stream:  1,
				})
				ts += dur + 100
			}
		}
		return recs
	}

	dir := t.TempDir()
	basePath := filepath.Join(dir, "base.pprof")
	targetPath := filepath.Join(dir, "target.pprof")

	baseRecs := buildMultiStepRecs(12, 8, 500)
	targetRecs := buildMultiStepRecs(12, 8, 550)
	writeCaptureToFile(t, basePath, compareCapture(baseRecs, completeStatus()))
	writeCaptureToFile(t, targetPath, compareCapture(targetRecs, completeStatus()))

	t.Run("honors_output_bytes_and_streams_to_temp_file", func(t *testing.T) {
		smallOut := filepath.Join(dir, "small.tar")
		err := runExportCompare(context.Background(), []string{
			"-iteration-marker", "Embed",
			"-output-bytes", "512",
			"-o", smallOut,
			basePath, targetPath,
		})
		if err == nil || !strings.Contains(err.Error(), "trace output byte limit exceeded") {
			t.Fatalf("runExportCompare with -output-bytes 512 error = %v, want trace output byte limit exceeded", err)
		}

		largeOut := filepath.Join(dir, "large.tar")
		if err := runExportCompare(context.Background(), []string{
			"-iteration-marker", "Embed",
			"-output-bytes", "2000000000",
			"-o", largeOut,
			basePath, targetPath,
		}); err != nil {
			t.Fatalf("runExportCompare with -output-bytes 2000000000 failed: %v", err)
		}

		rawTar, err := os.ReadFile(largeOut)
		if err != nil {
			t.Fatal(err)
		}
		tr := tar.NewReader(bytes.NewReader(rawTar))
		members := make(map[string][]byte)
		for {
			h, err := tr.Next()
			if err == io.EOF {
				break
			}
			if err != nil {
				t.Fatal(err)
			}
			b, err := io.ReadAll(tr)
			if err != nil {
				t.Fatal(err)
			}
			members[h.Name] = b
		}
		var bindings tracecontract.Bindings
		if err := json.Unmarshal(members[".cudaprof-bindings.json"], &bindings); err != nil {
			t.Fatal(err)
		}
		if err := bindings.Verify(members); err != nil {
			t.Fatalf("bindings.Verify on streamed comparison bundle failed: %v", err)
		}
		var fullReceipt alignmentReceipt
		if err := json.Unmarshal(members[".alignment.json"], &fullReceipt); err != nil {
			t.Fatal(err)
		}
		if fullReceipt.Arms[0].Records != len(baseRecs) {
			t.Errorf("unfiltered base retained records = %d, want %d", fullReceipt.Arms[0].Records, len(baseRecs))
		}
	})

	t.Run("steps_flag_filters_retained_records_to_selected_window", func(t *testing.T) {
		stepsOut := filepath.Join(dir, "steps.tar")
		if err := runExportCompare(context.Background(), []string{
			"-iteration-marker", "Embed",
			"-skip-iterations", "2",
			"-steps", "3",
			"-output-bytes", "2000000000",
			"-o", stepsOut,
			basePath, targetPath,
		}); err != nil {
			t.Fatalf("runExportCompare with -steps 3 failed: %v", err)
		}

		rawTar, err := os.ReadFile(stepsOut)
		if err != nil {
			t.Fatal(err)
		}
		tr := tar.NewReader(bytes.NewReader(rawTar))
		members := make(map[string][]byte)
		for {
			h, err := tr.Next()
			if err == io.EOF {
				break
			}
			if err != nil {
				t.Fatal(err)
			}
			b, err := io.ReadAll(tr)
			if err != nil {
				t.Fatal(err)
			}
			members[h.Name] = b
		}
		var bindings tracecontract.Bindings
		if err := json.Unmarshal(members[".cudaprof-bindings.json"], &bindings); err != nil {
			t.Fatal(err)
		}
		if err := bindings.Verify(members); err != nil {
			t.Fatalf("bindings.Verify on -steps bundle failed: %v", err)
		}
		var stepReceipt alignmentReceipt
		if err := json.Unmarshal(members[".alignment.json"], &stepReceipt); err != nil {
			t.Fatal(err)
		}
		for i, arm := range stepReceipt.Arms {
			if arm.Iterations != 3 {
				t.Errorf("arm %d selected_iterations = %d, want 3", i, arm.Iterations)
			}
			// 3 iterations * (1 Embed + 8 followers) + 1 boundary Embed at end = 28 records,
			// strictly smaller than the full 12 * 9 = 108 records.
			if arm.Records >= len(baseRecs) || arm.Records != 28 {
				t.Errorf("arm %d retained_trace_records = %d, want 28 (filtered from %d)", i, arm.Records, len(baseRecs))
			}
		}
	})
}

func TestUnifiedTrackCountIsExact(t *testing.T) {
	// One warp with a lifetime, a push/pop range, three named ranges and a
	// marker: launch, sm, CTA, warp, WarpLifeTime, StackedRanges, a, b, c,
	// Marker = 10 tracks.
	it := &iket.Trace{
		StringTable:   []string{"a", "b", "c", "m"},
		LocationTable: []iket.Location{{SMID: 0, CTAID: [3]int{0, 0, 0}, WarpID: 0}},
		Launches: []iket.Launch{{
			KernelName: "k", GridID: 1,
			GridDimX: 1, GridDimY: 1, GridDimZ: 1, BlockDimX: 32, BlockDimY: 1, BlockDimZ: 1,
			WarpLifetimes: []iket.WarpLifetime{{LocIdx: 0, StartTs: 0, EndTs: 100}},
			Ranges: []iket.Range{
				{RangeID: 0, RangeNameIdx: 0, RangeType: iket.RangePushPop, StartTs: 0, EndTs: 10, WarpLocIdxs: []int{0}},
				{RangeID: 1, RangeNameIdx: 0, RangeType: iket.RangeStartEnd, StartTs: 10, EndTs: 20, WarpLocIdxs: []int{0}},
				{RangeID: 2, RangeNameIdx: 1, RangeType: iket.RangeStartEnd, StartTs: 20, EndTs: 30, WarpLocIdxs: []int{0}},
				{RangeID: 3, RangeNameIdx: 2, RangeType: iket.RangeStartEnd, StartTs: 30, EndTs: 40, WarpLocIdxs: []int{0}},
			},
			Markers: []iket.Marker{{MarkerNameIdx: 3, Timestamp: 50, LocIdx: 0}},
		}},
	}
	// One collective on four channels: the comm track and one per
	// channel = 5 tracks.
	nccl, err := ncclinspector.Read(strings.NewReader(`{"header":{"id":"c","comm_name":"tp","rank":0,"n_ranks":2,"nnodes":1},"metadata":{"inspector_output_format_version":"v4.1","git_rev":"x","rec_mechanism":"plugin","dump_timestamp_us":8,"hostname":"h","pid":1},"coll_perf":{"coll":"AllReduce","coll_sn":1,"coll_msg_size_bytes":1024,"coll_exec_time_us":2,"coll_timing_source":"gpu","coll_algobw_gbs":1,"coll_busbw_gbs":1,"event_trace_ts":{"coll_start_ts":6,"coll_stop_ts":8,"kernel_events":[`+
		`{"channel_id":0,"kernel_start_ts":6,"kernel_stop_ts":8,"kernel_record_ts":8},`+
		`{"channel_id":1,"kernel_start_ts":6,"kernel_stop_ts":8,"kernel_record_ts":8},`+
		`{"channel_id":2,"kernel_start_ts":6,"kernel_stop_ts":8,"kernel_record_ts":8},`+
		`{"channel_id":3,"kernel_start_ts":6,"kernel_stop_ts":8,"kernel_record_ts":8}]}}}`+"\n"), ncclinspector.Limits{})
	if err != nil {
		t.Fatal(err)
	}
	const want = 10 + 5

	var buf bytes.Buffer
	if _, err := writeUnifiedAuxTracks(&buf, nil, it, nccl, 0, 0, 0, "", traceExportIdentity{}); err != nil {
		t.Fatal(err)
	}
	var descriptors int
	root := comparisonProtoFields(t, buf.Bytes())
	for _, pkt := range root[perfetto.FieldTracePacket].bytes {
		descriptors += len(comparisonProtoFields(t, pkt)[perfetto.FieldPacketTrackDesc].bytes)
	}
	if descriptors != want {
		t.Fatalf("writeUnifiedAuxTracks wrote %d track descriptors, want %d", descriptors, want)
	}
	got, err := unifiedTrackCount(nil, it, nccl)
	if err != nil {
		t.Fatal(err)
	}
	if got != want {
		t.Errorf("unifiedTrackCount = %d, want the %d tracks written", got, want)
	}
}
