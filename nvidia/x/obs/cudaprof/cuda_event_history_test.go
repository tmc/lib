package cudaprof

import (
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/host/timing"
	"github.com/tmc/lib/nvidia/x/obs/diag/obsevidence"
)

func TestHistoryTrialCUDAEvent(t *testing.T) {
	q := HistoryTrialQualification{Basis: "event interval", Producer: "test", Locator: "offline", Samples: 1, Loss: &obsevidence.Loss{Total: 1}}
	trial := timing.Receipt{Complete: true}
	if err := trial.RecordTiming(timing.TimingCUDAEvent, 123*time.Nanosecond); err != nil {
		t.Fatal(err)
	}
	r, err := HistoryTrial(historyTrialFixture(t), trial, Correctness{Verdict: Unknown}, q)
	if err != nil {
		t.Fatal(err)
	}
	if len(r.Facts) != 1 || r.Facts[0].Name != string(timing.TimingCUDAEvent) || r.Facts[0].Qualified {
		t.Fatalf("facts = %+v", r.Facts)
	}
	v := r.Facts[0].Value.Record()
	if v.Number == nil || *v.Number != 123 || v.Unit != "ns" {
		t.Fatalf("event value = %+v", v)
	}
	unknown := timing.Receipt{Complete: true, Timings: map[timing.TimingKind]time.Duration{"unknown": time.Nanosecond}}
	if _, err := HistoryTrial(historyTrialFixture(t), unknown, Correctness{Verdict: Unknown}, q); err == nil {
		t.Fatal("unknown timing accepted")
	}
}
