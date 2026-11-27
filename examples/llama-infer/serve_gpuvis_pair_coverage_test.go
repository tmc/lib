//go:build !tpu

package main

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/fabric/ncclx"
	nnserve "github.com/tmc/lib/nvidia/x/nn/serve"
	"github.com/tmc/lib/nvidia/x/obs/iket"
)

func addPairProducerTimeline(t *testing.T, f pairTPGPUVisFixture, capture, device string, transport ncclx.SubmissionTransport) pairTPGPUVisFixture {
	t.Helper()
	rank := serveTPGPUVisRank{CaptureID: capture, Device: device, Ordinal: 4, StartNS: 100, EndNS: 200}
	tl, err := makePairProducerTimeline(t, rank, transport, false, false)
	if err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(f.timeline)
	if err != nil {
		t.Fatal(err)
	}
	var original pairedTPGPUVisTimeline
	if err := json.Unmarshal(raw, &original); err != nil {
		t.Fatal(err)
	}
	for _, e := range original.TraceEvents {
		if e.Name == "kernel_profile" {
			tl.TraceEvents = append(tl.TraceEvents, e)
		}
	}
	data := tpProfileJSON(t, tl)
	replacePairTPGPUVisFile(t, f.timeline, data)
	f.sha256 = fmt.Sprintf("%x", sha256.Sum256(data))
	return f
}

func makePairProducerTimeline(t *testing.T, rank serveTPGPUVisRank, transport ncclx.SubmissionTransport, lostStep, lostHost bool) (pairedTPGPUVisTimeline, error) {
	t.Helper()
	rank.Calibration = iket.ClockCalibration{
		Rank: rank.Rank, HostBaseNs: uint64(rank.StartNS), DeviceBaseNs: 1000, Scale: 1,
	}
	rank.KernelNames = map[uint32]string{serveTPGPUVisStepID: "TP step"}
	r, err := newServeTPGPUVisRecorder(rank, 2)
	if err != nil {
		return pairedTPGPUVisTimeline{}, err
	}
	if lostStep {
		r.record(1001, 1004)
	}
	r.record(1010, 1030)
	rank.Read = r.read
	snapshot, err := rank.snapshot(t.Context())
	if err != nil {
		return pairedTPGPUVisTimeline{}, err
	}
	now := time.Now()
	snapshot.NCCL = &nnserve.GPUVisNCCL{
		CaptureID: rank.CaptureID, Device: rank.Device, DeviceOrdinal: rank.Ordinal,
		HostAnchor: now, TimelineAnchorNs: rank.StartNS, UncertaintyNs: 1,
		Submissions: []ncclx.Submission{{
			Rank: rank.Rank, Device: rank.Ordinal, Start: now.Add(12), End: now.Add(18),
			Transport: transport, Operation: ncclx.AllReduce,
		}},
	}
	if lostHost {
		snapshot.NCCL.Dropped = 1
	}
	tl, err := snapshot.Timeline()
	if err != nil {
		return pairedTPGPUVisTimeline{}, err
	}
	var result pairedTPGPUVisTimeline
	err = json.Unmarshal(tpProfileJSON(t, tl), &result)
	return result, err
}

func TestPairTPGPUVisCoverage(t *testing.T) {
	base := serveTPGPUVisRank{CaptureID: "coverage", Device: "cuda:fixture", Ordinal: 4, StartNS: 100, EndNS: 200}
	find := func(t *testing.T, tl *pairedTPGPUVisTimeline, name string) *pairedTPGPUVisEvent {
		t.Helper()
		for i := range tl.TraceEvents {
			if tl.TraceEvents[i].Name == name && tl.TraceEvents[i].Phase == "X" {
				return &tl.TraceEvents[i]
			}
		}
		t.Fatalf("missing interval %s", name)
		return nil
	}
	setArg := func(t *testing.T, e *pairedTPGPUVisEvent, key string, value any) {
		t.Helper()
		var a map[string]json.RawMessage
		if err := json.Unmarshal(e.Args, &a); err != nil {
			t.Fatal(err)
		}
		a[key] = tpProfileJSON(t, value)
		e.Args = tpProfileJSON(t, a)
	}

	for _, tt := range []struct {
		name string
		edit func(*testing.T, *pairedTPGPUVisTimeline)
		want string
	}{
		{"false NCCL label for peer", func(t *testing.T, tl *pairedTPGPUVisTimeline) {
			setArg(t, find(t, tl, "NCCL submission"), "transport", ncclx.TransportCUDAPeer)
		}, "invalid libNCCL"},
		{"foreign NCCL rank", func(t *testing.T, tl *pairedTPGPUVisTimeline) {
			setArg(t, find(t, tl, "NCCL submission"), "rank", 1)
		}, "invalid libNCCL"},
		{"foreign NCCL ordinal", func(t *testing.T, tl *pairedTPGPUVisTimeline) {
			setArg(t, find(t, tl, "NCCL submission"), "device_ordinal", 7)
		}, "invalid libNCCL"},
		{"NCCL count mismatch", func(t *testing.T, tl *pairedTPGPUVisTimeline) {
			tl.OtherData["nccl_submission_count"] = "2"
		}, "count disagrees"},
		{"foreign clock", func(t *testing.T, tl *pairedTPGPUVisTimeline) {
			find(t, tl, "NCCL submission").StartUS += 1
		}, "invalid libNCCL"},
		{"IKET duration forgery", func(t *testing.T, tl *pairedTPGPUVisTimeline) {
			find(t, tl, "TP step").DurationUS *= 0.5
		}, "invalid IKET"},
		{"overwritten ring slot", func(t *testing.T, tl *pairedTPGPUVisTimeline) {
			setArg(t, find(t, tl, "TP step"), "entry_seq", 0)
		}, "invalid IKET"},
		{"missing TP step", func(t *testing.T, tl *pairedTPGPUVisTimeline) {
			find(t, tl, "TP step").Phase = "i"
		}, "count disagrees"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			tl, err := makePairProducerTimeline(t, base, ncclx.TransportLibNCCL, true, false)
			if err != nil {
				t.Fatal(err)
			}
			tt.edit(t, &tl)
			if _, err := tl.coverage(base); err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("coverage error = %v, want %q", err, tt.want)
			}
		})
	}

	t.Run("legacy peer-labelled NCCL", func(t *testing.T) {
		tl, err := makePairProducerTimeline(t, base, ncclx.TransportLibNCCL, false, false)
		if err != nil {
			t.Fatal(err)
		}
		delete(tl.OtherData, "host_submission_count")
		delete(tl.OtherData, "host_dropped_submission_count")
		tl.OtherData["nccl_dropped_submission_count"] = "0"
		find(t, &tl, "NCCL submission").Args = json.RawMessage(`{"rank":0,"device_ordinal":4,"failed":false,"clock_uncertainty_ns":1}`)
		got, err := tl.coverage(base)
		if err != nil {
			t.Fatal(err)
		}
		if s := got.LibNCCLHostSubmission; s.Status != "missing" || s.Measured != 0 || s.Lost != nil {
			t.Fatalf("legacy labels counted as actual libNCCL: %+v", s)
		}
	})

	t.Run("explicit loss", func(t *testing.T) {
		tl, err := makePairProducerTimeline(t, base, ncclx.TransportLibNCCL, true, true)
		if err != nil {
			t.Fatal(err)
		}
		got, err := tl.coverage(base)
		if err != nil {
			t.Fatal(err)
		}
		for _, s := range []gpuvisIntervalCoverage{got.IKETTPstep, got.LibNCCLHostSubmission} {
			if s.Status != "partial" || s.Measured != 1 || s.Lost == nil || *s.Lost == 0 {
				t.Fatalf("loss counted as complete measurement: %+v", got)
			}
		}
	})

	t.Run("failed submission is missing", func(t *testing.T) {
		tl, err := makePairProducerTimeline(t, base, ncclx.TransportLibNCCL, false, false)
		if err != nil {
			t.Fatal(err)
		}
		setArg(t, find(t, &tl, "NCCL submission"), "failed", true)
		got, err := tl.coverage(base)
		if err != nil {
			t.Fatal(err)
		}
		s := got.LibNCCLHostSubmission
		if s.Status != "missing" || s.Failed != 1 || s.Measured != 0 {
			t.Fatalf("failed submission treated as a measurement: %+v", s)
		}
	})
}
