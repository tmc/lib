package mega

import (
	"strings"
	"testing"
)

func TestWorkStealConfigValidate(t *testing.T) {
	base := WorkStealConfig{
		EntryName:           "cudamega_worksteal_entry",
		TotalSMs:            48,
		TrainSMs:            36,
		ServeSMs:            8,
		SimSMs:              4,
		FrameIntervalNs:     28571429,
		FrameWorkEstimateNs: 2500000,
		GuardMarginNs:       500000,
		ServeSlots:          8,
	}

	tests := []struct {
		name    string
		mutate  func(*WorkStealConfig)
		wantErr bool
	}{
		{
			name:    "valid default",
			mutate:  func(*WorkStealConfig) {},
			wantErr: false,
		},
		{
			name:    "valid zero ServeSlots defaults to ServeSMs",
			mutate:  func(c *WorkStealConfig) { c.ServeSlots = 0 },
			wantErr: false,
		},
		{
			name:    "empty entry name",
			mutate:  func(c *WorkStealConfig) { c.EntryName = "" },
			wantErr: true,
		},
		{
			name:    "invalid entry name starting with digit",
			mutate:  func(c *WorkStealConfig) { c.EntryName = "9bad_entry" },
			wantErr: true,
		},
		{
			name:    "invalid entry name punctuation",
			mutate:  func(c *WorkStealConfig) { c.EntryName = "bad-entry" },
			wantErr: true,
		},
		{
			name:    "non-positive TotalSMs",
			mutate:  func(c *WorkStealConfig) { c.TotalSMs = 0 },
			wantErr: true,
		},
		{
			name:    "non-positive TrainSMs",
			mutate:  func(c *WorkStealConfig) { c.TrainSMs = 0 },
			wantErr: true,
		},
		{
			name:    "non-positive ServeSMs",
			mutate:  func(c *WorkStealConfig) { c.ServeSMs = 0 },
			wantErr: true,
		},
		{
			name:    "non-positive SimSMs",
			mutate:  func(c *WorkStealConfig) { c.SimSMs = 0 },
			wantErr: true,
		},
		{
			name:    "SM sum exceeds TotalSMs",
			mutate:  func(c *WorkStealConfig) { c.TrainSMs = 40 },
			wantErr: true,
		},
		{
			name:    "non-positive FrameIntervalNs",
			mutate:  func(c *WorkStealConfig) { c.FrameIntervalNs = 0 },
			wantErr: true,
		},
		{
			name:    "non-positive FrameWorkEstimateNs",
			mutate:  func(c *WorkStealConfig) { c.FrameWorkEstimateNs = 0 },
			wantErr: true,
		},
		{
			name:    "negative GuardMarginNs",
			mutate:  func(c *WorkStealConfig) { c.GuardMarginNs = -1 },
			wantErr: true,
		},
		{
			name: "FrameWorkEstimateNs plus GuardMarginNs equals FrameIntervalNs",
			mutate: func(c *WorkStealConfig) {
				c.FrameWorkEstimateNs = 28000000
				c.GuardMarginNs = 571429
			},
			wantErr: true,
		},
		{
			name:    "ServeSlots exceeds ServeSMs",
			mutate:  func(c *WorkStealConfig) { c.ServeSlots = 9 },
			wantErr: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			cfg := base
			tc.mutate(&cfg)
			err := cfg.Validate()
			if (err != nil) != tc.wantErr {
				t.Fatalf("Validate() error = %v, wantErr %v", err, tc.wantErr)
			}
		})
	}
}

func TestSimulateWorkSteal(t *testing.T) {
	cfg := WorkStealConfig{
		EntryName:           "cudamega_worksteal_entry",
		TotalSMs:            48,
		TrainSMs:            36,
		ServeSMs:            8,
		SimSMs:              4,
		FrameIntervalNs:     28571429,
		FrameWorkEstimateNs: 2500000,
		GuardMarginNs:       500000,
		ServeSlots:          0, // defaults to 8
	}

	stats, err := SimulateWorkSteal(cfg, 1_000_000_000, 250_000)
	if err != nil {
		t.Fatalf("SimulateWorkSteal: %v", err)
	}
	if stats.TotalIntervals != 35 {
		t.Errorf("TotalIntervals = %d, want 35", stats.TotalIntervals)
	}
	if stats.SimFramesRendered != 35 {
		t.Errorf("SimFramesRendered = %d, want 35", stats.SimFramesRendered)
	}
	if stats.ActiveServeStreams != 8 {
		t.Errorf("ActiveServeStreams = %d, want 8", stats.ActiveServeStreams)
	}
	// Each full 28,571,429 ns interval has 25,571,429 ns steal window -> 102 tiles per Sim SM.
	// Over 35 intervals (34 full + 1 partial of 28,571,414 ns which also fits 102 tiles):
	// 35 * 4 * 102 = 14,280 stolen tiles.
	if stats.StolenTrainTiles != 14280 {
		t.Errorf("StolenTrainTiles = %d, want 14280", stats.StolenTrainTiles)
	}
	if stats.EffectiveTrainSMs <= float64(cfg.TrainSMs) || stats.EffectiveTrainSMs >= float64(cfg.TrainSMs+cfg.SimSMs) {
		t.Errorf("EffectiveTrainSMs = %f, want strictly between %d and %d",
			stats.EffectiveTrainSMs, cfg.TrainSMs, cfg.TrainSMs+cfg.SimSMs)
	}
}

func TestEmitWorkStealDispatchSource(t *testing.T) {
	cfg := WorkStealConfig{
		EntryName:           "cudamega_worksteal_entry",
		TotalSMs:            48,
		TrainSMs:            36,
		ServeSMs:            8,
		SimSMs:              4,
		FrameIntervalNs:     28571429,
		FrameWorkEstimateNs: 2500000,
		GuardMarginNs:       500000,
		ServeSlots:          8,
	}

	src, err := EmitWorkStealDispatchSource(cfg)
	if err != nil {
		t.Fatalf("EmitWorkStealDispatchSource: %v", err)
	}

	wantSubstrings := []string{
		"cudamega_read_smid_ws()",
		"mov.u32 %0, %%smid;",
		"cudamega_read_globaltimer_ws()",
		"mov.u64 %0, %%globaltimer;",
		"cudamega_serve_slot(uint32_t smid)",
		"if (smid < 36u || smid >= 44u)",
		"cudamega_sim_can_steal_tile(uint64_t now_ns, uint64_t next_frame_tick_ns, const unsigned int* yield)",
		"return cudamega_yield_running(cudamega_load_acquire_yield(yield)) && (now_ns + 3000000ULL) < next_frame_tick_ns;",
		"cudamega_claim_work_tile(int* work_queue_ctr)",
		"atomicAdd(work_queue_ctr, 1)",
	}
	for _, want := range wantSubstrings {
		if !strings.Contains(src, want) {
			t.Errorf("emitted source missing %q\nsource:\n%s", want, src)
		}
	}
}

func TestWorkStealSMIDGlobalTimerEscaped(t *testing.T) {
	src, err := EmitWorkStealDispatchSource(WorkStealConfig{
		EntryName:           "cudamega_worksteal_entry",
		TotalSMs:            48,
		TrainSMs:            36,
		ServeSMs:            8,
		SimSMs:              4,
		FrameIntervalNs:     28571429,
		FrameWorkEstimateNs: 2500000,
		GuardMarginNs:       500000,
		ServeSlots:          8,
	})
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"%%smid", "%%globaltimer"} {
		if !strings.Contains(src, want) {
			t.Errorf("source missing %q", want)
		}
	}
	for _, bad := range []string{", %smid", ", %globaltimer"} {
		if strings.Contains(src, bad) {
			t.Errorf("source contains unescaped %q", bad)
		}
	}
}
