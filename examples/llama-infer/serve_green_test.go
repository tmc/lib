//go:build !tpu

package main

import (
	"sync"
	"sync/atomic"
	"testing"

	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/x/cudagreen"
)

func TestServeGreenPlan(t *testing.T) {
	ada := cudagreen.Granularity{Min: 2, Alignment: 2}
	gb10 := cudagreen.Granularity{Min: 8, Alignment: 8, Groups: 4}
	gb10All := cudagreen.Granularity{Min: 8, Alignment: 8, Groups: 6, IgnoreCoscheduling: true}
	hopper := cudagreen.Granularity{Min: 8, Alignment: 8}
	tests := []struct {
		name                 string
		split                servesettings.GreenSplit
		arch                 string
		total                int
		g                    cudagreen.Granularity
		prefill, decode, off int
		bad                  bool
	}{
		{name: "L4 8 SMs", split: servesettings.GreenSplit{SMs: 8}, arch: "sm_89", total: 58, g: ada, prefill: 50, decode: 8},
		{name: "L4 odd count rounds up", split: servesettings.GreenSplit{SMs: 7}, arch: "sm_89", total: 58, g: ada, prefill: 50, decode: 8},
		{name: "L4 25 percent", split: servesettings.GreenSplit{Percent: 25}, arch: "sm_89", total: 58, g: ada, prefill: 42, decode: 16},
		{name: "L4 18 SMs as SGLang", split: servesettings.GreenSplit{SMs: 18}, arch: "sm_89", total: 58, g: ada, prefill: 40, decode: 18},
		{name: "GB10 coscheduled", split: servesettings.GreenSplit{SMs: 8}, arch: "sm_121a", total: 48, g: gb10, prefill: 24, decode: 8, off: 16},
		{name: "GB10 ignoring coscheduling", split: servesettings.GreenSplit{SMs: 8}, arch: "sm_121a", total: 48, g: gb10All, prefill: 40, decode: 8},
		{name: "H100 20 percent", split: servesettings.GreenSplit{Percent: 20}, arch: "sm_90a", total: 132, g: hopper, prefill: 96, decode: 32, off: 4},
		{name: "off", arch: "sm_89", total: 58, g: ada, bad: true},
		{name: "decode takes all", split: servesettings.GreenSplit{SMs: 58}, arch: "sm_89", total: 58, g: ada, bad: true},
		{name: "no granule left for prefill", split: servesettings.GreenSplit{SMs: 30}, arch: "sm_121a", total: 48, g: gb10, bad: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			plan, err := serveGreenPlan(tt.split, tt.arch, tt.total, tt.g)
			if tt.bad {
				if err == nil {
					t.Fatalf("serveGreenPlan = %+v, want error", plan)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			p, d := plan.Partitions[serveGreenPrefill], plan.Partitions[serveGreenDecode]
			if p.Spec.Role != cudagreen.RoleCompute || d.Spec.Role != cudagreen.RoleDecode {
				t.Fatalf("roles %v, %v; want compute, decode", p.Spec.Role, d.Spec.Role)
			}
			if p.SMs != tt.prefill || d.SMs != tt.decode || plan.Unassigned != tt.off {
				t.Errorf("prefill %d, decode %d, unassigned %d SMs; want %d, %d, %d", p.SMs, d.SMs, plan.Unassigned, tt.prefill, tt.decode, tt.off)
			}
			if d.SMs < tt.split.SMs {
				t.Errorf("decode %d SMs below the %d asked for", d.SMs, tt.split.SMs)
			}
			if p.Mask.Overlaps(d.Mask) {
				t.Error("partitions share SMs")
			}
		})
	}
}

// TestServeGreenWorker kicks a worker from many goroutines while work
// arrives and checks that every unit runs, one at a time.
func TestServeGreenWorker(t *testing.T) {
	var (
		mu         sync.Mutex
		queued     int
		ran        int
		active     atomic.Int32
		overlapped atomic.Bool
	)
	w := &serveGreenWorker{
		pending: func() bool {
			mu.Lock()
			defer mu.Unlock()
			return queued > 0
		},
		step: func() {
			if active.Add(1) > 1 {
				overlapped.Store(true)
			}
			mu.Lock()
			queued--
			ran++
			mu.Unlock()
			active.Add(-1)
		},
	}
	const producers, units = 8, 200
	var wg sync.WaitGroup
	for range producers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range units {
				mu.Lock()
				queued++
				mu.Unlock()
				w.kick()
			}
		}()
	}
	wg.Wait()
	w.wait()
	if overlapped.Load() {
		t.Error("two steps ran at once")
	}
	if ran != producers*units || queued != 0 {
		t.Errorf("ran %d units, %d left; want %d, 0", ran, queued, producers*units)
	}
	w.mu.Lock()
	running := w.running
	w.mu.Unlock()
	if running {
		t.Error("worker still marked running with no work")
	}
}
