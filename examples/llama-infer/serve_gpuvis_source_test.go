//go:build !tpu

package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
	"github.com/tmc/lib/nvidia/x/obs/iket"
	"github.com/tmc/lib/nvidia/x/obs/iket/ikettrace"
)

func TestServeTPGPUVisSource(t *testing.T) {
	for _, test := range []struct {
		name    string
		alter   func(*serveTPGPUVisAcquisition, []cudaprof.InjectRecord)
		fail    bool
		publish bool
	}{
		{name: "exact"},
		{name: "owner publishes sealed phase", publish: true},
		{name: "aligned EOF without terminal", fail: true, alter: func(_ *serveTPGPUVisAcquisition, r []cudaprof.InjectRecord) {
			r[4].Kind = cudaprof.KindActivity
		}},
		{name: "terminal producer failure", fail: true, alter: func(_ *serveTPGPUVisAcquisition, r []cudaprof.InjectRecord) {
			r[4].Payload = bytes.Replace(r[4].Payload, []byte("collected"), []byte("producer_failure"), 1)
		}},
		{name: "terminal missing native loss", fail: true, alter: func(_ *serveTPGPUVisAcquisition, r []cudaprof.InjectRecord) {
			r[4].Payload = bytes.Replace(r[4].Payload, []byte(`"native_dropped":0,`), nil, 1)
		}},
		{name: "terminal native loss", fail: true, alter: func(_ *serveTPGPUVisAcquisition, r []cudaprof.InjectRecord) {
			r[4].Payload = bytes.Replace(r[4].Payload, []byte(`"native_dropped":0`), []byte(`"native_dropped":1`), 1)
		}},
		{name: "terminal malformed", fail: true, alter: func(_ *serveTPGPUVisAcquisition, r []cudaprof.InjectRecord) {
			r[4].Payload = []byte(`{"state":"collected","dropped":"0"}`)
		}},
		{name: "stock PC aggregate", fail: true, alter: func(in *serveTPGPUVisAcquisition, _ []cudaprof.InjectRecord) {
			in.Batch.CollectionMode = cupti.PcSamplingCollectionModeContinuous
		}},
		{name: "wrong journal clock", fail: true, alter: func(_ *serveTPGPUVisAcquisition, r []cudaprof.InjectRecord) {
			r[0].Payload = []byte(`{"clocks_unified":false,"cupti_clock":"platform_default"}`)
		}},
		{name: "unsealed phase", fail: true, alter: func(in *serveTPGPUVisAcquisition, _ []cudaprof.InjectRecord) {
			in.Phase.FinalDrain = false
		}},
		{name: "foreign marker", fail: true, alter: func(_ *serveTPGPUVisAcquisition, r []cudaprof.InjectRecord) {
			r[2].Payload = []byte(`{"external_kind":5,"external_id":2,"correlation":10}`)
		}},
		{name: "new process generation", fail: true, alter: func(_ *serveTPGPUVisAcquisition, r []cudaprof.InjectRecord) {
			r[3].Generation++
		}},
		{name: "same name different sampled launch", fail: true, alter: func(in *serveTPGPUVisAcquisition, _ []cudaprof.InjectRecord) {
			in.Batch.PCs[0].CorrelationID++
			raw, _ := in.Batch.AppendBinary(nil)
			in.Phase.RawSHA256 = sha256.Sum256(raw)
		}},
	} {
		t.Run(test.name, func(t *testing.T) {
			rank := serveTPGPUVisRank{Rank: 0, Ordinal: 4, CaptureID: "live", Device: "cuda:device", StartNS: 100, EndNS: 200}
			o, p := serveTPGPUVisProfileFixture(t, rank)
			f := p.Code.Modules[0].Code
			cubin := p.Code.Files[f.CUBIN]
			id := cudaprof.InjectIdentity{Session: [16]byte{1}, Process: 7, Generation: 1}
			owner := t.TempDir()
			s, err := newServeTPGPUVisSource(owner, hex.EncodeToString(id.Session[:]), id.Process, 1, rank)
			if err != nil {
				t.Fatal(err)
			}
			s.identify = func(b []byte, _ int) (cuptix.CubinIdentity, error) {
				return cuptix.CubinIdentity{CUPTIVersion: 130001, CRC: 321, SHA256: sha256.Sum256(b)}, nil
			}
			read := func(context.Context) (serveTPGPUVisEvidence, error) { return serveTPGPUVisEvidence{}, nil }
			if e, err := s.observe(t.Context(), read); err != nil || len(e.Launches) != 0 {
				t.Fatalf("pending lookup = %+v, %v", e, err)
			}

			o.Activity.Start, o.Activity.End = 110, 120
			o.Activity.ModuleSHA256 = "" // Stock agent links the module ID separately.
			m := serveTPGPUVisJournalModule{ID: o.Activity.ModuleID, File: "module.cubin", Size: len(cubin), SHA256: p.Launch.CubinSHA256, Stored: true}
			records := []cudaprof.InjectRecord{
				{Kind: cudaprof.KindCapability, Timestamp: 10, Payload: []byte(`{"clocks_unified":true,"cupti_clock":"monotonic"}`)},
				{Kind: cudaprof.KindModule, Timestamp: 90, Payload: tpProfileJSON(t, m)},
				{Kind: cudaprof.KindExternal, Payload: []byte(`{"external_kind":5,"external_id":1,"correlation":10}`)},
				{Kind: cudaprof.KindActivity, Timestamp: 110, Payload: tpProfileJSON(t, o.Activity)},
				{Kind: cudaprof.KindFinalized, Timestamp: 121, Payload: []byte(`{"state":"collected","activity":1,"dropped":0,"native_dropped":0,"queue_dropped":0,"queue_oversize_dropped":0,"queue_contention_dropped":0,"queue_capacity_dropped":0}`)},
			}
			in := serveTPGPUVisAcquisition{
				Identity: id, CaptureID: rank.CaptureID, Device: rank.Device, Rank: rank.Rank, Ordinal: rank.Ordinal,
				StartNS: rank.StartNS, EndNS: rank.EndNS, Correlation: o.Activity.Correlation, ModuleSequence: 2,
				Source: p.Code.Files[f.Source], PTX: p.Code.Files[f.PTX], SASS: p.Code.Files[f.SASS],
				Inventory: cuptix.ReasonInventory{CUPTIVersion: 130001, Reasons: []cuptix.StallReason{{Index: 1, Name: "selected"}}},
				Batch: cuptix.Batch{
					Valid: true, CUPTIVersion: 130001, CollectionMode: cupti.PcSamplingCollectionModeKernelSerialized,
					RangeID: 1, TotalSamples: 3, PCs: []cuptix.PC{{CRC: 321, Offset: p.StallMap.PCs[0].Offset,
						FunctionIndex: 5, CorrelationID: o.Activity.Correlation, Name: o.Activity.Name,
						Reasons: []cuptix.StallSamples{{Index: 1, Samples: 3}}}},
				},
			}
			raw, err := in.Batch.AppendBinary(nil)
			if err != nil {
				t.Fatal(err)
			}
			in.Phase = cuptix.PhaseManifest{Complete: true, FinalDrain: true, PeriodVerified: true, Batches: 1,
				Cleanup: cuptix.CleanupReleased, Coverage: cuptix.CoverageMeasured, TotalSamples: 3, EligibleSamples: 3, Named: 3, RawSHA256: sha256.Sum256(raw)}
			for i := range records {
				records[i].Identity, records[i].Sequence = id, uint64(i+1)
			}
			if test.alter != nil {
				test.alter(&in, records)
			}
			writeJournal := func(records []cudaprof.InjectRecord) {
				t.Helper()
				var journal bytes.Buffer
				for _, rec := range records {
					if err := cudaprof.WriteRecord(&journal, rec, cudaprof.InjectLimits{}); err != nil {
						t.Fatal(err)
					}
				}
				if err := os.WriteFile(filepath.Join(owner, "capture.journal"), journal.Bytes(), 0600); err != nil {
					t.Fatal(err)
				}
			}
			if err := os.Mkdir(filepath.Join(owner, "modules"), 0700); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(owner, "modules", "module.cubin"), cubin, 0600); err != nil {
				t.Fatal(err)
			}
			acquisition := filepath.Join(owner, "acquisition.json")
			if test.publish {
				s.publishOwned = true
				code := serveTPGPUVisPublisherConfig{
					CubinSHA256: m.SHA256, Source: in.Source, PTX: in.PTX, SASS: in.SASS, Period: 15, ReasonIDs: []uint32{1}, Inventory: in.Inventory, Entry: p.Launch.Entry,
				}
				empty := in.Batch
				empty.PCs, empty.TotalSamples, empty.RangeID = nil, 0, 0
				report := cuptix.PhaseReport{
					Info: cuptix.Info{Closed: true, Verified: true, Reads: 2, Inventory: in.Inventory,
						Config: cuptix.PCSamplingConfig{Period: code.Period, ReasonIDs: code.ReasonIDs},
						Effective: []cupti.PCSamplingConfigurationInfo{{AttributeType: cupti.PcSamplingConfigurationAttrTypeSamplingPeriod,
							AttributeData: [3]uint64{uint64(code.Period)}}}},
					Batches: []cuptix.Batch{in.Batch, empty}, TotalSamples: 3, PCRecords: 1, BatchesDrained: 2, FinalDrained: true,
				}
				now := time.Now()
				if err := s.sealReportedPhase(code, cuptix.PhaseRequest{Period: code.Period, MaxBatches: 4}, report, now, now.Add(time.Second)); err != nil {
					t.Fatal(err)
				}
				writeJournal(records[:len(records)-1])
				if e, err := s.observe(t.Context(), read); err != nil || len(e.Launches) != 0 {
					t.Fatalf("preterminal publisher = %+v, %v", e, err)
				}
				if _, err := os.Stat(acquisition); !os.IsNotExist(err) {
					t.Fatalf("publisher exposed an unfinalized acquisition: %v", err)
				}
			} else if err := os.WriteFile(acquisition, tpProfileJSON(t, in), 0600); err != nil {
				t.Fatal(err)
			}
			writeJournal(records)
			e, err := s.observe(t.Context(), read)
			if test.fail {
				if err == nil || len(e.Launches) != 0 {
					t.Fatalf("invalid source = %+v, %v", e, err)
				}
				return
			}
			if err != nil || len(e.Launches) != 1 {
				t.Fatalf("exact observed launch = %+v, %v", e, err)
			}
			if test.publish {
				data, err := os.ReadFile(acquisition)
				if err != nil {
					t.Fatal(err)
				}
				var saved serveTPGPUVisAcquisition
				if err := json.Unmarshal(data, &saved); err != nil || len(saved.Batches) != 2 || saved.ModuleSequence != 2 || saved.Identity != id {
					t.Fatalf("published acquisition: %+v, %v", saved, err)
				}
				if err := writeTPGPUVisAcquisition(owner, saved); err == nil {
					t.Fatal("publisher overwrote an existing acquisition")
				}
			}
			profiles, err := s.profiles(t.Context())
			if err != nil {
				t.Fatal(err)
			}
			got, err := rank.bindProfiles(e.Launches, profiles)
			if err != nil || len(got) != 1 || got[0].CubinSHA256 != m.SHA256 || got[0].StallMap.TotalSamples != 3 {
				t.Fatalf("assembled profile = %+v, %v", got, err)
			}
			ring, err := iket.NewFlightRing(2, ikettrace.FlightConfig{Mode: iket.FlightModeEntryExit})
			if err != nil {
				t.Fatal(err)
			}
			ringData, err := ring.Encode()
			if err != nil {
				t.Fatal(err)
			}
			rank.Read = func(ctx context.Context) (serveTPGPUVisEvidence, error) {
				return s.observe(ctx, func(context.Context) (serveTPGPUVisEvidence, error) {
					return serveTPGPUVisEvidence{
						Rank: rank.Rank, Ordinal: rank.Ordinal, CaptureID: rank.CaptureID, Device: rank.Device,
						Clock: "globaltimer", Ring: ringData,
					}, nil
				})
			}
			rank.ReadProfiles = s.profiles
			h, err := newServeGPUVis("test", rank.snapshot)
			if err != nil {
				t.Fatal(err)
			}
			app := NewTelemetryServer(nil, Config{gpuvisHandler: h})
			t.Cleanup(func() { _ = app.Close() })
			r := httptest.NewRequest("GET", serveGPUVisPath, nil)
			r.Header.Set("Authorization", "Bearer test")
			w := httptest.NewRecorder()
			app.ServeHTTP(w, r)
			if w.Code != 200 {
				t.Fatalf("source route: %d: %s", w.Code, w.Body)
			}
			timeline, err := iket.DecodeGPUVisTimeline(w.Body)
			if err != nil {
				t.Fatal(err)
			}
			for _, e := range timeline.TraceEvents {
				if e.Cat == "profiler,capture_evidence" && e.Ph == "M" && e.Args["cubin_sha256"] == m.SHA256 {
					return
				}
			}
			t.Fatal("source route omitted the verified profile")
		})
	}
}

func tpProfileJSON(t *testing.T, v any) []byte {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	return b
}
