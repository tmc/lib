//go:build !tpu

package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/fabric/ncclx"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/limiter"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
	"github.com/tmc/lib/nvidia/x/obs/iket"
)

func TestPairTPGPUVis(t *testing.T) {
	const device = "cuda:0102030405060708090a0b0c0d0e0f00"
	cubin := []byte("host fixture bytes")
	pc := writePairTPGPUVisFixture(t, false, "pc-run", device, 1, cubin)
	counters := writePairTPGPUVisFixture(t, true, "counter-run", device, 2, cubin)
	run := func(pc, counters pairTPGPUVisFixture) (pairedTPGPUVisReport, error) {
		var out bytes.Buffer
		err := pairTPGPUVis([]string{
			"-pc-timeline", pc.timeline, "-pc-timeline-sha256", pc.sha256, "-pc-journal-dir", pc.dir,
			"-counter-timeline", counters.timeline, "-counter-timeline-sha256", counters.sha256,
			"-counter-journal-dir", counters.dir, "-counter-metrics-dir", counters.dir,
		}, &out, pairTestCubinIdentity, pairTestCounterEvaluator)
		var report pairedTPGPUVisReport
		if err == nil {
			err = json.Unmarshal(out.Bytes(), &report)
		}
		return report, err
	}
	got, err := run(pc, counters)
	if err != nil {
		t.Fatal(err)
	}
	if got.PC.Launch.CaptureID != "pc-run" || got.Counters.Launch.CaptureID != "counter-run" ||
		got.PC.Launch.Session == got.Counters.Launch.Session || got.PC.Launch.Process != got.Counters.Launch.Process ||
		got.PC.Launch.Correlation != got.Counters.Launch.Correlation || got.CubinSHA256 != fmt.Sprintf("%x", sha256.Sum256(cubin)) ||
		got.PC.Launch.LaunchStartNS == got.Counters.Launch.LaunchStartNS || got.Device != device || got.Entry != tpPublisherEntry ||
		got.PC.TimelineSHA256 != pc.sha256 || got.Counters.TimelineSHA256 != counters.sha256 {
		t.Fatalf("paired run or artifact identities changed: %+v", got)
	}
	t.Run("reports producer coverage separately", func(t *testing.T) {
		pc := writePairTPGPUVisFixture(t, false, "pc-peer", device, 3, cubin)
		counters := writePairTPGPUVisFixture(t, true, "counter-nccl", device, 4, cubin)
		pc = addPairProducerTimeline(t, pc, "pc-peer", device, ncclx.TransportCUDAPeer)
		counters = addPairProducerTimeline(t, counters, "counter-nccl", device, ncclx.TransportLibNCCL)
		report, err := run(pc, counters)
		if err != nil {
			t.Fatal(err)
		}
		for _, arm := range []pairedTPGPUVisRun{report.PC, report.Counters} {
			if got := arm.Coverage.IKETTPstep; got.Status != "measured" || got.Measured != 1 || got.Lost == nil || *got.Lost != 0 {
				t.Fatalf("%s IKET coverage = %+v", arm.Launch.CaptureID, got)
			}
		}
		if got := report.PC.Coverage.LibNCCLHostSubmission; got.Status != "missing" || got.Measured != 0 {
			t.Fatalf("peer-only capture borrowed counter-run NCCL coverage: %+v", got)
		}
		if got := report.Counters.Coverage.LibNCCLHostSubmission; got.Status != "measured" || got.Measured != 1 {
			t.Fatalf("counter-run NCCL coverage = %+v", got)
		}
	})

	unpinned := pc
	unpinned.sha256 = ""
	if _, err := run(unpinned, counters); err == nil || !strings.Contains(err.Error(), "independent SHA-256 pins") {
		t.Fatalf("missing timeline pin error = %v", err)
	}
	for _, retained := range []pairedTPGPUVisRun{got.PC, got.Counters} {
		if retained.Coverage.IKETTPstep.Status != "missing" || retained.Coverage.LibNCCLHostSubmission.Status != "missing" {
			t.Fatalf("legacy timeline gained unsupported producer coverage: %+v", retained.Coverage)
		}
		if fmt.Sprintf("%x", sha256.Sum256(retained.Timeline)) == retained.TimelineSHA256 {
			t.Fatal("embedded compact JSON mistaken for the exact retained bytes")
		}
		var timeline struct {
			TraceEvents []json.RawMessage `json:"traceEvents"`
		}
		if err := json.Unmarshal(retained.Timeline, &timeline); err != nil || len(timeline.TraceEvents) != 3 ||
			!bytes.Contains(timeline.TraceEvents[0], []byte(`"cat":"host,nccl"`)) ||
			!bytes.Contains(timeline.TraceEvents[1], []byte(`"name":"TP step"`)) {
			t.Fatalf("timeline observations changed: %+v, %v", timeline, err)
		}
	}
	for _, tt := range []struct {
		name  string
		right pairTPGPUVisFixture
		want  string
	}{
		{"same session", writePairTPGPUVisFixture(t, true, "counter-same-session", device, 1, cubin), "distinct"},
		{"same capture", writePairTPGPUVisFixture(t, true, "pc-run", device, 2, cubin), "distinct"},
		{"foreign UUID", writePairTPGPUVisFixture(t, true, "counter-device", "cuda:0202030405060708090a0b0c0d0e0f00", 3, cubin), "different device"},
		{"foreign CUBIN", writePairTPGPUVisFixture(t, true, "counter-other-cubin", device, 3, []byte("foreign CUBIN")), "different device UUID"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if _, err := run(pc, tt.right); err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("pair error = %v, want %q", err, tt.want)
			}
		})
	}
	saved, err := os.ReadFile(counters.timeline)
	if err != nil {
		t.Fatal(err)
	}
	for _, mutation := range []struct {
		name, old, replacement, want string
	}{
		{"category", `"limiter":"issue"`, `"limiter":"l2"`, "limiter verdict differs"},
		{"action", `"id":"fewer-instructions"`, `"id":"forged-action"`, "limiter verdict differs"},
		{"case alias", `"limiter":"issue"`, `"limiter":"l2","Limiter":"issue"`, "limiter verdict differs"},
		{"event case alias", `"limiter":{"kernel"`, `"limiter":{"kernel":"forged"},"Limiter":{"kernel"`, "uses a noncanonical name"},
	} {
		t.Run("rejects repinned limiter "+mutation.name, func(t *testing.T) {
			edited := bytes.Replace(saved, []byte(mutation.old), []byte(mutation.replacement), 1)
			if bytes.Equal(saved, edited) {
				t.Fatal("limiter edit did not affect the fixture")
			}
			replacePairTPGPUVisFile(t, counters.timeline, edited)
			if _, err := run(pc, counters); err == nil || !strings.Contains(err.Error(), "differs from its SHA-256 pin") {
				t.Fatalf("edited limiter error = %v", err)
			}
			repinned := counters
			repinned.sha256 = fmt.Sprintf("%x", sha256.Sum256(edited))
			if _, err := run(pc, repinned); err == nil || !strings.Contains(err.Error(), mutation.want) {
				t.Fatalf("repinned limiter error = %v", err)
			}
		})
	}
	replacePairTPGPUVisFile(t, counters.timeline, saved)
	if _, err := readPairedTPGPUVisRun(counters.timeline, counters.sha256, counters.dir, counters.dir, pairTestCubinIdentity, nil); err == nil || !strings.Contains(err.Error(), "requires a counter evaluator") {
		t.Fatalf("missing evaluator error = %v", err)
	}
	failedEvaluation := errors.New("fixture evaluator unavailable")
	if _, err := readPairedTPGPUVisRun(counters.timeline, counters.sha256, counters.dir, counters.dir, pairTestCubinIdentity,
		func(string, cudaprof.NativeCounterReport, []byte, *serveTPGPUVisRangePlan) (map[string]float64, error) {
			return nil, failedEvaluation
		}); !errors.Is(err, failedEvaluation) {
		t.Fatalf("unavailable evaluator error = %v", err)
	}
	t.Run("rejects repinned shadow timeline", func(t *testing.T) {
		var original struct {
			TraceEvents json.RawMessage `json:"traceEvents"`
		}
		if err := json.Unmarshal(saved, &original); err != nil {
			t.Fatal(err)
		}
		edited := bytes.Replace(saved, []byte(`"limiter":"issue"`), []byte(`"limiter":"l2"`), 1)
		edited = append(bytes.TrimSuffix(bytes.TrimSpace(edited), []byte("}")), []byte(`,"TraceEvents":`)...)
		edited = append(append(edited, original.TraceEvents...), '}')
		replacePairTPGPUVisFile(t, counters.timeline, edited)
		repinned := counters
		repinned.sha256 = fmt.Sprintf("%x", sha256.Sum256(edited))
		if _, err := run(pc, repinned); err == nil || !strings.Contains(err.Error(), "limiter verdict differs") {
			t.Fatalf("shadow timeline error = %v", err)
		}
	})
	t.Run("rejects unprepared counter archive", func(t *testing.T) {
		legacy := writePairTPGPUVisFixture(t, true, "counter-no-plan", device, 5, cubin)
		timeline, err := os.ReadFile(legacy.timeline)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.Remove(filepath.Join(legacy.dir, "plan.json")); err != nil {
			t.Fatal(err)
		}
		timeline = bytes.Replace(timeline, []byte(`"range_plan_sha256":`), []byte(`"omitted_plan_sha256":`), 1)
		replacePairTPGPUVisFile(t, legacy.timeline, timeline)
		legacy.sha256 = fmt.Sprintf("%x", sha256.Sum256(timeline))
		if _, err := run(pc, legacy); err == nil || !strings.Contains(err.Error(), "requires the prepared counter plan") {
			t.Fatalf("unprepared archive error = %v", err)
		}
	})
	missing := bytes.Replace(saved, []byte(`"launch_evidence":{`), []byte(`"stripped":{`), 1)
	replacePairTPGPUVisFile(t, counters.timeline, missing)
	stripped := counters
	stripped.sha256 = fmt.Sprintf("%x", sha256.Sum256(missing))
	if _, err := run(pc, stripped); err == nil || !strings.Contains(err.Error(), "lacks producer") {
		t.Fatalf("missing provenance error = %v", err)
	}
	replacePairTPGPUVisFile(t, counters.timeline, saved)
	planPath := filepath.Join(counters.dir, "plan.json")
	plan, err := os.ReadFile(planPath)
	if err != nil {
		t.Fatal(err)
	}
	replacePairTPGPUVisFile(t, planPath, append(bytes.Clone(plan), '\n'))
	if _, err := run(pc, counters); err == nil || !strings.Contains(err.Error(), "startup plan digest") {
		t.Fatalf("substituted prepared plan error = %v", err)
	}
	replacePairTPGPUVisFile(t, planPath, plan)
	imagePath := filepath.Join(counters.dir, "metrics-7-2-2.cdi")
	image, err := os.ReadFile(imagePath)
	if err != nil {
		t.Fatal(err)
	}
	image[len(image)-1] ^= 1
	replacePairTPGPUVisFile(t, imagePath, image)
	if _, err := run(pc, counters); err == nil || !strings.Contains(err.Error(), "counter image bytes differ") {
		t.Fatalf("substituted retained counter image error = %v", err)
	}
	image[len(image)-1] ^= 1
	replacePairTPGPUVisFile(t, imagePath, image)
	replacePairTPGPUVisFile(t, filepath.Join(counters.dir, "modules", "serve.cubin"), []byte("changed bytes"))
	if _, err := run(pc, counters); err == nil || !strings.Contains(err.Error(), "module image mismatch") {
		t.Fatalf("substituted retained CUBIN error = %v", err)
	}
	pcSaved, err := os.ReadFile(pc.timeline)
	if err != nil {
		t.Fatal(err)
	}
	badPC := bytes.Replace(pcSaved, []byte(`"samples":3`), []byte(`"samples":4`), 1)
	if bytes.Equal(pcSaved, badPC) {
		t.Fatal("PC edit did not affect the fixture")
	}
	replacePairTPGPUVisFile(t, pc.timeline, badPC)
	if _, err := readPairedTPGPUVisRun(pc.timeline, pc.sha256, pc.dir, "", pairTestCubinIdentity, nil); err == nil || !strings.Contains(err.Error(), "differs from its SHA-256 pin") {
		t.Fatalf("edited PC timeline error = %v", err)
	}
	if _, err := readPairedTPGPUVisRun(pc.timeline, fmt.Sprintf("%x", sha256.Sum256(badPC)), pc.dir, "", pairTestCubinIdentity, nil); err == nil || !strings.Contains(err.Error(), "stall map differs") {
		t.Fatalf("re-pinned edited PC weights error = %v", err)
	}
	replacePairTPGPUVisFile(t, pc.timeline, pcSaved)
	wrongCRC := func(data []byte, limit int) (cuptix.CubinIdentity, error) {
		id, err := pairTestCubinIdentity(data, limit)
		id.CRC++
		return id, err
	}
	if _, err := readPairedTPGPUVisRun(pc.timeline, pc.sha256, pc.dir, "", wrongCRC, nil); err == nil || !strings.Contains(err.Error(), "PC row belongs to another launch or CUBIN") {
		t.Fatalf("reopened CUDA ELF CRC mismatch error = %v", err)
	}
}

func pairTestCounterEvaluator(_ string, report cudaprof.NativeCounterReport, image []byte, plan *serveTPGPUVisRangePlan) (map[string]float64, error) {
	if report.Chip != "STUB" || !bytes.Equal(image, []byte{0}) || plan == nil || plan.Chip != report.Chip || plan.CUPTIVersion != report.CUPTI {
		return nil, errors.New("unexpected replay counter evidence")
	}
	return map[string]float64{
		"smsp__issue_active.avg.pct_of_peak_sustained_active": 92,
	}, nil
}

type pairTPGPUVisFixture struct{ timeline, dir, sha256 string }

func pairTestCubinIdentity(data []byte, _ int) (cuptix.CubinIdentity, error) {
	if len(data) == 0 {
		return cuptix.CubinIdentity{}, errors.New("missing fixture CUBIN")
	}
	return cuptix.CubinIdentity{CRC: 321, CUPTIVersion: 130202, SHA256: sha256.Sum256(data)}, nil
}

func writePairTPGPUVisFixture(t *testing.T, counters bool, capture, device string, session byte, cubin []byte) pairTPGPUVisFixture {
	t.Helper()
	dir := t.TempDir()
	sid := [16]byte{session}
	id := cudaprof.InjectIdentity{Session: sid, Process: 7, Generation: uint64(session)}
	launchStart := uint64(110 + session)
	moduleSHA := fmt.Sprintf("%x", sha256.Sum256(cubin))
	rank := serveTPGPUVisRank{CaptureID: capture, Device: device, Ordinal: 4, StartNS: 100, EndNS: 200}
	key := sha256.Sum256([]byte(capture))
	marker := binary.BigEndian.Uint64(key[:8])
	source, err := newServeTPGPUVisSource(dir, hex.EncodeToString(sid[:]), id.Process, marker, rank)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(filepath.Join(dir, "modules"), 0700); err != nil {
		t.Fatal(err)
	}
	replacePairTPGPUVisFile(t, filepath.Join(dir, "modules", "serve.cubin"), cubin)
	activity := cudaprof.ActivityRecord{
		Subtype: "kernel", Name: tpPublisherEntry, Valid: true, Device: 4, Context: 2, Stream: 3,
		Correlation: 10, ModuleID: 5, Start: launchStart, End: launchStart + 2,
	}
	records := []cudaprof.InjectRecord{
		{Kind: cudaprof.KindCapability, Timestamp: 10, Payload: []byte(`{"clocks_unified":true,"cupti_clock":"monotonic"}`)},
		{Kind: cudaprof.KindModule, Timestamp: 90, Payload: tpProfileJSON(t,
			serveTPGPUVisJournalModule{ID: 5, File: "serve.cubin", Size: len(cubin), SHA256: moduleSHA, Stored: true})},
		{Kind: cudaprof.KindExternal, Payload: tpProfileJSON(t, map[string]any{
			"external_kind": tpProfileExternalKind, "external_id": marker, "correlation": 10,
		})},
		{Kind: cudaprof.KindActivity, Timestamp: launchStart, Payload: tpProfileJSON(t, activity)},
		{Kind: cudaprof.KindFinalized, Timestamp: 130, Payload: []byte(`{"state":"collected","activity":1,"dropped":0,"native_dropped":0,"queue_dropped":0,"queue_oversize_dropped":0,"queue_contention_dropped":0,"queue_capacity_dropped":0}`)},
	}
	var rawJournal bytes.Buffer
	for i := range records {
		records[i].Identity, records[i].Sequence = id, uint64(i+1)
		if err := cudaprof.WriteRecord(&rawJournal, records[i], cudaprof.InjectLimits{}); err != nil {
			t.Fatal(err)
		}
	}
	replacePairTPGPUVisFile(t, filepath.Join(dir, "capture.journal"), rawJournal.Bytes())
	in := serveTPGPUVisAcquisition{
		Identity: id, CaptureID: capture, Device: device, Ordinal: rank.Ordinal, StartNS: 100, EndNS: 200, Correlation: 10, ModuleSequence: 2,
	}
	launch, _, err := source.launchInJournal(records, in)
	if err != nil {
		t.Fatal(err)
	}
	proof := serveTPGPUVisLaunchReceipt{Schema: tpGPUVisLaunchReceiptSchema, Launch: launch.Identity}
	args := map[string]any{"kernel": tpPublisherEntry, "cubin_sha256": moduleSHA}
	if counters {
		const version = 130202
		var inputs cudaprof.NativeCounterInputs
		proof.RangePlanSHA256, inputs = writeTPGPUVisTestRangePlan(t, dir, hex.EncodeToString(sid[:]), "STUB", version)
		native := tpProfileJSON(t, map[string]any{
			"version": 1, "passes": 1, "pid": id.Process, "generation": id.Generation, "chip": "STUB", "cupti_version": version,
			"reason": "", "profiler_poisoned": "", "starts": 1, "sampled_ids_truncated": false, "sampled_correlation_ids": []uint32{10},
			"inputs_sha256": inputs,
			"kernels":       []any{map[string]any{"index": 0, "name": tpPublisherEntry}},
			"sets": []any{map[string]any{"image": 2, "kernel": 0, "passes": 1, "ranges": 1,
				"launch": map[string]uint32{"context_id": 2, "correlation_id": 10}}},
		})
		base := filepath.Join(dir, fmt.Sprintf("metrics-7-%d", id.Generation))
		replacePairTPGPUVisFile(t, base+".json", native)
		image := make([]byte, 57)
		copy(image, "CUDAPCDI")
		binary.LittleEndian.PutUint32(image[8:], 1)
		binary.LittleEndian.PutUint32(image[12:], version)
		copy(image[16:], "STUB")
		binary.LittleEndian.PutUint64(image[48:], 1)
		replacePairTPGPUVisFile(t, base+"-2.cdi", image)
		idx := uint32(2)
		proof.CounterImage = &idx
		proof.CounterImageSHA256 = fmt.Sprintf("%x", sha256.Sum256(image))
		proof.ReceiptSHA256 = fmt.Sprintf("%x", sha256.Sum256(native))
		metrics, err := pairTestCounterEvaluator(dir, cudaprof.NativeCounterReport{Chip: "STUB", CUPTI: version}, []byte{0}, &serveTPGPUVisRangePlan{Chip: "STUB", CUPTIVersion: version})
		if err != nil {
			t.Fatal(err)
		}
		verdict, err := limiter.Diagnose(limiter.Input{Kernel: tpPublisherEntry, Metrics: metrics})
		if err != nil {
			t.Fatal(err)
		}
		args["limiter"] = verdict
	} else {
		_, fixture := serveTPGPUVisProfileFixture(t, rank)
		in.SASS = bytes.ReplaceAll(fixture.Code.Files[fixture.Code.Modules[0].Code.SASS], []byte("fill"), []byte(tpPublisherEntry))
		in.Inventory = cuptix.ReasonInventory{CUPTIVersion: 130202, Reasons: []cuptix.StallReason{{Index: 1, Name: "selected"}}}
		in.Batch = cuptix.Batch{
			Valid: true, CUPTIVersion: 130202, CollectionMode: cupti.PcSamplingCollectionModeKernelSerialized, RangeID: 1, TotalSamples: 3,
			PCs: []cuptix.PC{{CRC: 321, Offset: fixture.StallMap.PCs[0].Offset, FunctionIndex: 5, CorrelationID: 10, Name: tpPublisherEntry,
				Reasons: []cuptix.StallSamples{{Index: 1, Samples: 3}}}},
		}
		raw, err := in.Batch.AppendBinary(nil)
		if err != nil {
			t.Fatal(err)
		}
		in.Phase = cuptix.PhaseManifest{Complete: true, FinalDrain: true, PeriodVerified: true, Batches: 1,
			Cleanup: cuptix.CleanupReleased, Coverage: cuptix.CoverageMeasured,
			TotalSamples: 3, EligibleSamples: 3, Named: 3, RawSHA256: sha256.Sum256(raw)}
		proof.ReceiptSHA256, err = tpGPUVisPCReceiptDigest(in)
		if err != nil {
			t.Fatal(err)
		}
		replacePairTPGPUVisFile(t, filepath.Join(dir, "acquisition.json"), tpProfileJSON(t, in))
		source.identify = pairTestCubinIdentity
		profile, err := source.buildProfile(in, launch.Identity, cubin)
		if err != nil {
			t.Fatal(err)
		}
		args["stallmap"] = profile.StallMap
	}
	args["launch_evidence"] = proof
	timeline := filepath.Join(dir, "timeline.json")
	rawTimeline := tpProfileJSON(t, iket.GPUVisTimeline{
		Format:    iket.GPUVisTimelineFormat,
		OtherData: map[string]string{"capture_id": capture, "device": device, "capture_start_ns": "100", "capture_end_ns": "200"},
		TraceEvents: []iket.GPUVisEvent{
			{Name: "NCCL submission", Cat: "host,nccl", Ph: "X", Ts: float64(launchStart + 5)},
			{Name: "TP step", Cat: "gpu", Ph: "X", Ts: float64(launchStart - 5)},
			{Name: "kernel_profile", Cat: "profiler,capture_evidence", Ph: "M", Args: args},
		},
	})
	rawTimeline = append(rawTimeline, '\n')
	replacePairTPGPUVisFile(t, timeline, rawTimeline)
	return pairTPGPUVisFixture{timeline: timeline, dir: dir, sha256: fmt.Sprintf("%x", sha256.Sum256(rawTimeline))}
}

func replacePairTPGPUVisFile(t *testing.T, path string, data []byte) {
	t.Helper()
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
}
