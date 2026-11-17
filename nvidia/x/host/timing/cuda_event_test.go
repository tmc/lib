package timing_test

import (
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/host/timing"
)

func TestCUDAEventTiming(t *testing.T) {
	var r timing.Receipt
	if _, err := r.DurationFor(timing.TimingCUDAEvent); err == nil {
		t.Fatal("missing event accepted")
	}
	if err := r.RecordTiming(timing.TimingCUDAEvent, 0); err != nil {
		t.Fatal(err)
	}
	if d, err := r.DurationFor(timing.TimingCUDAEvent); err != nil || d != 0 || !r.HasTiming(timing.TimingCUDAEvent) {
		t.Fatalf("zero event = %v, %v", d, err)
	}
	for _, kind := range []timing.TimingKind{timing.TimingWallElapsed, timing.TimingSummedKernel, timing.TimingGPUBusy, timing.TimingAPICall} {
		if r.HasTiming(kind) {
			t.Errorf("unexpected %s", kind)
		}
	}
	r.Name = "arm"
	if s := timing.FormatSummary([]timing.Receipt{r}); !strings.Contains(s, "event") {
		t.Fatalf("event summary: %q", s)
	}
}

func ExampleTimingCUDAEvent() {
	var r timing.Receipt
	_ = r.RecordTiming(timing.TimingCUDAEvent, 125*time.Nanosecond)
	d, _ := r.DurationFor(timing.TimingCUDAEvent)
	fmt.Println(d)
	// Output: 125ns
}
