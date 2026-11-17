package main

import (
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	obs_telemetry "github.com/tmc/lib/nvidia/x/obs/telemetry"
	"reflect"
	"testing"
	"time"
)

// countedIKETStepIO replaces device work, not the tracer's sampling or
// telemetry paths. Native reset, synchronization and drain are not run.
type countedIKETStepIO struct {
	resets, syncs, drains int
	step                  int
	traced                []int
	events                []string
}

func (d *countedIKETStepIO) iketBegin() error {
	d.resets++
	d.events = append(d.events, "reset")
	d.syncs++
	d.events = append(d.events, "sync")
	return nil
}
func (d *countedIKETStepIO) iketEnd(_ *ModelConfig, step, _ int) error {
	d.drains++
	d.traced = append(d.traced, step)
	d.events = append(d.events, "drain")
	return nil
}

func TestEgraphIKETTracerEveryFour(t *testing.T) {
	for _, telemetry := range []bool{false, true} {
		t.Run(map[bool]string{false: "trace", true: "telemetry"}[telemetry], func(t *testing.T) {
			sample, err := cudaprof.ParseTraceSample("every:4")
			if err != nil {
				t.Fatal(err)
			}
			clock := obs_telemetry.NewFakeClock(0, 0)
			var tele *gpuTelemetry
			if telemetry {
				tele = &gpuTelemetry{m: obs_telemetry.NewMonitor(fakeGPU{}, obs_telemetry.MonitorConfig{Clock: clock, Period: 20 * time.Millisecond})}
				t.Cleanup(func() {
					if err := tele.close(); err != nil {
						t.Error(err)
					}
				})
			}
			io := new(countedIKETStepIO)
			eg := &egraphDecoder{ik: &egraphIKET{}}
			tr := egraphIKETTracer{eg: eg, cfg: &ModelConfig{}, sample: sample, tele: tele, stepIO: io}
			_, decode := traceSteps(tr, 1, nil, func(_ int, tok int32, _ int) (int32, error) {
				io.events = append(io.events, "decode")
				clock.Advance(10 * time.Millisecond)
				return tok, nil
			})
			var want []string
			for step := range 11 {
				if step%4 == 0 {
					want = append(want, "reset", "sync")
				}
				want = append(want, "decode")
				if step%4 == 0 {
					want = append(want, "drain")
				}
				if _, err := decode(step, 1, step+1); err != nil {
					t.Fatal(err)
				}
			}
			if io.resets != 3 || io.syncs != 3 || io.drains != 3 {
				t.Fatalf("reset/sync/drain = %d/%d/%d, want 3/3/3", io.resets, io.syncs, io.drains)
			}
			if !reflect.DeepEqual(io.traced, []int{0, 4, 8}) || !reflect.DeepEqual(io.events, want) {
				t.Fatalf("traced %v events %v, want [0 4 8] events %v", io.traced, io.events, want)
			}
			if eg.ik.gap.steps != 8 {
				t.Errorf("untraced steps = %d, want 8", eg.ik.gap.steps)
			}
			if tele != nil {
				attrs, ok := tele.window()
				if !ok || attrs["gpu.telemetry.steps"] != 11 {
					t.Errorf("window = %v, %v; want 11 steps", attrs, ok)
				}
			}
		})
	}
}
