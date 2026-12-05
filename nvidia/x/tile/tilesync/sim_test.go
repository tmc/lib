package tilesync_test

import (
	"errors"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda/graph"
	"github.com/tmc/lib/nvidia/x/tile/tilesync"
)

func TestSimulateSharedContextStarvation(t *testing.T) {
	// 48 producer CTAs and 48 consumer CTAs on GB10 (48 SMs, 1 CTA/SM).
	// Under shared-context consumer-first scheduling, consumers fill all 48 SM
	// slots and spin non-preemptively while producers remain queued forever.
	m, err := tilesync.NewOneToOne(tilesync.DefaultGB10SMs)
	if err != nil {
		t.Fatal(err)
	}

	res, err := tilesync.Simulate(tilesync.SimConfig{
		Mode:      tilesync.ProgressSharedContext,
		TotalSMs:  tilesync.DefaultGB10SMs,
		Order:     tilesync.ScheduleConsumerFirst,
		SpinLimit: 64,
	}, m)
	if !errors.Is(err, tilesync.ErrSpinExhausted) {
		t.Fatalf("Simulate() err = %v, want ErrSpinExhausted", err)
	}
	if res.ProducersCompleted != 0 {
		t.Fatalf("ProducersCompleted = %d, want 0 (all SMs occupied by spinning consumers)", res.ProducersCompleted)
	}
	if res.ConsumersCompleted != 0 {
		t.Fatalf("ConsumersCompleted = %d, want 0", res.ConsumersCompleted)
	}
	if res.AbortedConsumer < 0 {
		t.Fatalf("AbortedConsumer = %d, want >= 0", res.AbortedConsumer)
	}
	if res.MaxSpinObserved != 64 {
		t.Fatalf("MaxSpinObserved = %d, want 64", res.MaxSpinObserved)
	}
}

func TestSimulateDisjointGreenPartitionsProgress(t *testing.T) {
	plan24x24 := gb10GreenPlan(t, 0.5, 0.5)
	plan32x16 := gb10GreenPlan(t, 2.0/3.0, 1.0/3.0)

	oneToOne48, err := tilesync.NewOneToOne(48)
	if err != nil {
		t.Fatal(err)
	}
	streamK32x2, err := tilesync.NewStreamK(32, 2)
	if err != nil {
		t.Fatal(err)
	}

	tests := []struct {
		name string
		cfg  tilesync.SimConfig
		m    tilesync.TileMap
	}{
		{
			name: "GB10 24+24 green plan with 1:1 48 tiles",
			cfg: tilesync.SimConfig{
				Mode:         tilesync.ProgressDisjointGreenSMs,
				GreenPlan:    &plan24x24,
				ProducerRole: graph.RoleCompute,
				ConsumerRole: graph.RoleDecode,
				Order:        tilesync.ScheduleConsumerFirst,
				SpinLimit:    128,
			},
			m: oneToOne48,
		},
		{
			name: "GB10 32+16 green plan with Stream-K 32x2",
			cfg: tilesync.SimConfig{
				Mode:          tilesync.ProgressDisjointGreenSMs,
				GreenPlan:     &plan32x16,
				ProducerRole:  graph.RoleCompute,
				ConsumerRole:  graph.RoleDecode,
				Order:         tilesync.ScheduleConsumerFirst,
				SpinLimit:     128,
				ProducerTicks: 2,
				ConsumerTicks: 2,
			},
			m: streamK32x2,
		},
		{
			name: "explicit disjoint SM counts 16+32 with Stream-K 32x2",
			cfg: tilesync.SimConfig{
				Mode:        tilesync.ProgressDisjointGreenSMs,
				TotalSMs:    tilesync.DefaultGB10SMs,
				ProducerSMs: 16,
				ConsumerSMs: 32,
				SpinLimit:   128,
			},
			m: streamK32x2,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			wantTargets, err := tc.m.TargetCounts()
			if err != nil {
				t.Fatal(err)
			}
			res, err := tilesync.Simulate(tc.cfg, tc.m)
			if err != nil {
				t.Fatalf("Simulate() unexpected error: %v", err)
			}
			if res.ProducersCompleted != len(tc.m.ProducerWrites) {
				t.Fatalf("ProducersCompleted = %d, want %d", res.ProducersCompleted, len(tc.m.ProducerWrites))
			}
			if res.ConsumersCompleted != len(tc.m.ConsumerReads) {
				t.Fatalf("ConsumersCompleted = %d, want %d", res.ConsumersCompleted, len(tc.m.ConsumerReads))
			}
			if res.AbortedConsumer != -1 {
				t.Fatalf("AbortedConsumer = %d, want -1", res.AbortedConsumer)
			}
			if !slices.Equal(res.TileCounts, wantTargets) {
				t.Fatalf("TileCounts = %v, want %v", res.TileCounts, wantTargets)
			}
		})
	}
}

func TestSimulateCoResidentGridProgress(t *testing.T) {
	// 24 producers + 24 consumers = 48 CTAs fit simultaneously on GB10's 48 SMs,
	// so even consumer-first scheduling makes forward progress.
	m, err := tilesync.NewOneToOne(24)
	if err != nil {
		t.Fatal(err)
	}
	wantTargets, err := m.TargetCounts()
	if err != nil {
		t.Fatal(err)
	}

	res, err := tilesync.Simulate(tilesync.SimConfig{
		Mode:          tilesync.ProgressCoResidentGrid,
		TotalSMs:      tilesync.DefaultGB10SMs,
		Order:         tilesync.ScheduleConsumerFirst,
		SpinLimit:     32,
		ProducerTicks: 3,
		ConsumerTicks: 2,
	}, m)
	if err != nil {
		t.Fatalf("Simulate() unexpected error: %v", err)
	}
	if res.ProducersCompleted != 24 || res.ConsumersCompleted != 24 {
		t.Fatalf("completed (%d, %d), want (24, 24)", res.ProducersCompleted, res.ConsumersCompleted)
	}
	if !slices.Equal(res.TileCounts, wantTargets) {
		t.Fatalf("TileCounts = %v, want %v", res.TileCounts, wantTargets)
	}

	// Oversubscribed co-resident grid is refused.
	tooBig, err := tilesync.NewOneToOne(48)
	if err != nil {
		t.Fatal(err)
	}
	_, err = tilesync.Simulate(tilesync.SimConfig{
		Mode:     tilesync.ProgressCoResidentGrid,
		TotalSMs: tilesync.DefaultGB10SMs,
	}, tooBig)
	if !errors.Is(err, tilesync.ErrAdmissionDenied) {
		t.Fatalf("oversubscribed co-resident Simulate() err = %v, want ErrAdmissionDenied", err)
	}
}

func TestSimulateDeterministic(t *testing.T) {
	m, err := tilesync.NewStreamK(16, 3)
	if err != nil {
		t.Fatal(err)
	}
	cfg := tilesync.SimConfig{
		Mode:          tilesync.ProgressDisjointGreenSMs,
		TotalSMs:      tilesync.DefaultGB10SMs,
		ProducerSMs:   32,
		ConsumerSMs:   16,
		SpinLimit:     256,
		ProducerTicks: 2,
		ConsumerTicks: 3,
	}

	first, err := tilesync.Simulate(cfg, m)
	if err != nil {
		t.Fatalf("first Simulate: %v", err)
	}
	for i := range 5 {
		got, err := tilesync.Simulate(cfg, m)
		if err != nil {
			t.Fatalf("run %d Simulate: %v", i, err)
		}
		if got.Ticks != first.Ticks ||
			got.ProducersCompleted != first.ProducersCompleted ||
			got.ConsumersCompleted != first.ConsumersCompleted ||
			got.TilesSignaled != first.TilesSignaled ||
			got.MaxSpinObserved != first.MaxSpinObserved ||
			!slices.Equal(got.TileCounts, first.TileCounts) {
			t.Fatalf("run %d diverged: got %+v, want %+v", i, got, first)
		}
	}
}
