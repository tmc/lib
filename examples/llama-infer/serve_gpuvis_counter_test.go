//go:build !tpu

package main

import (
	"bytes"
	"crypto/sha256"
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func TestTPGPUVisCounterRequestJoin(t *testing.T) {
	for _, test := range []struct {
		name   string
		change func(*serveTPGPUVisCounterRequest, *cudaprof.NativeCounterReport, []cudaprof.InjectRecord)
	}{
		{name: "same serving launch"},
		{name: "wrong generation", change: func(_ *serveTPGPUVisCounterRequest, r *cudaprof.NativeCounterReport, _ []cudaprof.InjectRecord) {
			r.Generation++
		}},
		{name: "wrong callback context", change: func(_ *serveTPGPUVisCounterRequest, r *cudaprof.NativeCounterReport, _ []cudaprof.InjectRecord) {
			r.Sets[0].ContextID++
		}},
		{name: "wrong callback correlation", change: func(_ *serveTPGPUVisCounterRequest, r *cudaprof.NativeCounterReport, _ []cudaprof.InjectRecord) {
			r.Sets[0].CorrelationID++
		}},
		{name: "wrong stream", change: func(r *serveTPGPUVisCounterRequest, _ *cudaprof.NativeCounterReport, _ []cudaprof.InjectRecord) {
			r.streamID++
		}},
		{name: "other request interval", change: func(r *serveTPGPUVisCounterRequest, _ *cudaprof.NativeCounterReport, _ []cudaprof.InjectRecord) {
			r.start += 20
			r.end += 20
		}},
		{name: "different loaded CUBIN", change: func(r *serveTPGPUVisCounterRequest, _ *cudaprof.NativeCounterReport, _ []cudaprof.InjectRecord) {
			r.config.CubinSHA256 = "other"
		}},
		{name: "foreign request marker", change: func(_ *serveTPGPUVisCounterRequest, _ *cudaprof.NativeCounterReport, r []cudaprof.InjectRecord) {
			r[2].Payload = []byte(`{"external_kind":5,"external_id":2,"correlation":10}`)
		}},
		{name: "device launch with no graph identity", change: func(_ *serveTPGPUVisCounterRequest, _ *cudaprof.NativeCounterReport, r []cudaprof.InjectRecord) {
			r[3].Payload = append(bytes.TrimSuffix(r[3].Payload, []byte("}")), []byte(`,"device_launched":true}`)...)
		}},
		{name: "unexpected correlated kernel", change: func(_ *serveTPGPUVisCounterRequest, _ *cudaprof.NativeCounterReport, r []cudaprof.InjectRecord) {
			r[4].Payload = r[3].Payload
			r[4].Timestamp = r[3].Timestamp
		}},
	} {
		t.Run(test.name, func(t *testing.T) {
			rank := serveTPGPUVisRank{Rank: 0, Ordinal: 4, CaptureID: "live", Device: "cuda:device", StartNS: 100, EndNS: 200}
			o, p := serveTPGPUVisProfileFixture(t, rank)
			o.Activity.Start, o.Activity.End = 110, 120
			internal := o.Activity
			internal.Name, internal.ModuleID = "WaitNs", 0
			id := cudaprof.InjectIdentity{Session: [16]byte{1}, Process: 7, Generation: 7}
			s := &serveTPGPUVisSource{rank: rank, session: id.Session, pid: id.Process, external: 1}
			f := p.Code.Modules[0].Code
			cubin := p.Code.Files[f.CUBIN]
			module := serveTPGPUVisJournalModule{ID: o.Activity.ModuleID, SHA256: p.Launch.CubinSHA256, Stored: true,
				File: "module.cubin", Size: len(cubin)}
			records := []cudaprof.InjectRecord{
				{Kind: cudaprof.KindCapability, Timestamp: 10, Payload: []byte(`{"clocks_unified":true,"cupti_clock":"monotonic"}`)},
				{Kind: cudaprof.KindModule, Timestamp: 90, Payload: tpProfileJSON(t, module)},
				{Kind: cudaprof.KindExternal, Payload: []byte(`{"external_kind":5,"external_id":1,"correlation":10}`)},
				{Kind: cudaprof.KindActivity, Timestamp: 110, Payload: tpProfileJSON(t, o.Activity)},
				{Kind: cudaprof.KindActivity, Timestamp: 110, Payload: tpProfileJSON(t, internal)},
			}
			for i := range records {
				records[i].Identity, records[i].Sequence = id, uint64(i+1)
			}
			req := serveTPGPUVisCounterRequest{
				chip: "STUB", contextID: o.Activity.Context, streamID: o.Activity.Stream, start: 105, end: 125,
				config: serveTPGPUVisPublisherConfig{Entry: o.Activity.Name, CubinSHA256: module.SHA256, CounterOnly: true,
					Source: p.Code.Files[f.Source], PTX: p.Code.Files[f.PTX], SASS: p.Code.Files[f.SASS]},
			}
			report := cudaprof.NativeCounterReport{PID: id.Process, Generation: id.Generation, Chip: req.chip,
				Sets: []cudaprof.NativeCounterSet{
					{Image: 2, Symbol: o.Activity.Name, ContextID: o.Activity.Context, CorrelationID: o.Activity.Correlation},
					{Image: 3, Symbol: o.Activity.Name, ContextID: o.Activity.Context, CorrelationID: o.Activity.Correlation + 1},
				}}
			if test.change != nil {
				test.change(&req, &report, records)
			}
			_, set, launch, gotModule, err := s.joinCounterReport(records, report, req)
			if test.change != nil {
				if err == nil {
					t.Fatal("accepted mismatched counter provenance")
				}
				return
			}
			if err != nil || set.Image != 2 || launch.Identity.Correlation != o.Activity.Correlation || gotModule.Sequence != 2 {
				t.Fatalf("join = %+v, %+v, %+v, %v", set, launch, gotModule, err)
			}
			// Exercise the real receipt parser and finalized publisher with a
			// stub evaluator. A pending journal must never call the evaluator.
			s.dir = t.TempDir()
			req.dir = s.dir
			if err := os.Mkdir(filepath.Join(s.dir, "modules"), 0700); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(s.dir, "modules", module.File), cubin, 0600); err != nil {
				t.Fatal(err)
			}
			raw := map[string]any{
				"version": 1, "passes": 1, "pid": id.Process, "generation": id.Generation,
				"chip": req.chip, "cupti_version": 130202, "reason": "", "profiler_poisoned": "",
				"starts": 1, "sampled_ids_truncated": false, "sampled_correlation_ids": []uint32{o.Activity.Correlation},
				"kernels": []any{map[string]any{"index": 0, "name": o.Activity.Name}},
				"sets": []any{map[string]any{"image": 2, "kernel": 0, "passes": 1, "ranges": 1,
					"launch": map[string]uint32{"context_id": o.Activity.Context, "correlation_id": o.Activity.Correlation}}},
			}
			if err := os.WriteFile(filepath.Join(s.dir, "metrics-7-7.json"), tpProfileJSON(t, raw), 0600); err != nil {
				t.Fatal(err)
			}
			var evaluated int
			s.evaluateCounters = func(_, _ string, _ cudaprof.NativeCounterReport, got cudaprof.NativeCounterSet, _ *serveTPGPUVisRangePlan) (map[string]float64, string, error) {
				evaluated++
				if got.Image != set.Image || got.ContextID != set.ContextID || got.CorrelationID != set.CorrelationID {
					t.Fatalf("unexpected set evaluated %+v", got)
				}
				return map[string]float64{"smsp__issue_active.avg.pct_of_peak_sustained_active": 82}, fmt.Sprintf("%064x", 1), nil
			}
			var journal bytes.Buffer
			write := func(record cudaprof.InjectRecord) {
				t.Helper()
				if err := cudaprof.WriteRecord(&journal, record, cudaprof.InjectLimits{}); err != nil {
					t.Fatal(err)
				}
			}
			for _, record := range records {
				write(record)
			}
			journalPath := filepath.Join(s.dir, "capture.journal")
			if err := os.WriteFile(journalPath, journal.Bytes(), 0600); err != nil {
				t.Fatal(err)
			}
			if err := s.publishCounter(req); err != nil || s.profile != nil || evaluated != 0 {
				t.Fatalf("premature counter publication: %v, calls %d, profile %+v", err, evaluated, s.profile)
			}
			write(cudaprof.InjectRecord{Identity: id, Sequence: uint64(len(records) + 1), Kind: cudaprof.KindFinalized,
				Timestamp: 130, Payload: []byte(`{"state":"collected","activity":2,"dropped":0,"native_dropped":0,"queue_dropped":0,"queue_oversize_dropped":0,"queue_contention_dropped":0,"queue_capacity_dropped":0}`)})
			if err := os.WriteFile(journalPath, journal.Bytes(), 0600); err != nil {
				t.Fatal(err)
			}
			if err := s.publishCounter(req); err != nil || s.profile == nil || evaluated != 1 ||
				s.profile.Limiter == nil || s.profile.StallMap != nil {
				t.Fatalf("counter publication: %v, calls %d, profile %+v", err, evaluated, s.profile)
			}

		})
	}
}

func TestReadTPGPUVisRangePlan(t *testing.T) {
	dir := t.TempDir()
	const session = "1234567890abcdef1234567890abcdef"
	if plan, err := readTPGPUVisRangePlan(dir, session); err != nil || plan != nil {
		t.Fatalf("legacy request = %+v, %v", plan, err)
	}
	want, inputs := writeTPGPUVisTestRangePlan(t, dir, session, "GB203", 130202)
	report := cudaprof.NativeCounterReport{Chip: "GB203", CUPTI: 130202}
	if _, err := verifyTPGPUVisRangePlan(dir, session, want, report); err == nil {
		t.Fatal("accepted prepared plan with unknown consumed inputs")
	}
	bad := inputs
	bad.Config = bad.Names
	report.InputsSHA256 = &bad
	if _, err := verifyTPGPUVisRangePlan(dir, session, want, report); err == nil {
		t.Fatal("accepted different consumed config")
	}
	report.InputsSHA256 = &inputs
	got, err := verifyTPGPUVisRangePlan(dir, session, want, report)
	if err != nil || got == nil || got.sha256() != want {
		t.Fatalf("prepared request = %+v, %v", got, err)
	}
	if _, err := readTPGPUVisRangePlan(dir, "abcdef1234567890abcdef1234567890"); err == nil {
		t.Fatal("accepted wrong session")
	}
	path := filepath.Join(dir, "plan.json")
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, append(bytes.Clone(data), '\n'), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := verifyTPGPUVisRangePlan(dir, session, want, report); err == nil {
		t.Fatal("accepted a substituted but valid plan")
	}
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "GB203", "config.bin"), []byte("different config"), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := verifyTPGPUVisRangePlan(dir, session, want, report); err == nil {
		t.Fatal("accepted changed config")
	}
}

func writeTPGPUVisTestRangePlan(t *testing.T, dir, session, chip string, version uint32) (string, cudaprof.NativeCounterInputs) {
	t.Helper()
	if err := os.Mkdir(filepath.Join(dir, chip), 0700); err != nil {
		t.Fatal(err)
	}
	plan := serveTPGPUVisRangePlan{
		Schema: "cudaprof-serve-range-plan/v1", Session: session, Entry: tpPublisherEntry, Chip: chip,
		CUPTIVersion: version, Passes: 1, Files: make(map[string]string),
	}
	for _, path := range []string{"request.txt", filepath.Join(chip, "request.txt"),
		filepath.Join(chip, "names.txt"), filepath.Join(chip, "config.bin")} {
		raw := []byte(path)
		if err := os.WriteFile(filepath.Join(dir, path), raw, 0600); err != nil {
			t.Fatal(err)
		}
		plan.Files[path] = fmt.Sprintf("%x", sha256.Sum256(raw))
	}
	data := tpProfileJSON(t, plan)
	if err := os.WriteFile(filepath.Join(dir, "plan.json"), data, 0600); err != nil {
		t.Fatal(err)
	}
	return fmt.Sprintf("%x", sha256.Sum256(data)), cudaprof.NativeCounterInputs{
		Request: plan.Files["request.txt"], ChipRequest: plan.Files[filepath.Join(chip, "request.txt")],
		Names: plan.Files[filepath.Join(chip, "names.txt")], Config: plan.Files[filepath.Join(chip, "config.bin")],
	}
}
