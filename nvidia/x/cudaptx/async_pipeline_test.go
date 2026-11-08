package cudaptx

import (
	"math"
	"strings"
	"testing"
)

func TestAsyncPipelineConfigValidate(t *testing.T) {
	tests := []struct {
		name      string
		cfg       AsyncPipelineConfig
		wantBytes int
		wantErr   bool
	}{
		{
			name: "Valid3StageBlackwell8Warps",
			cfg: AsyncPipelineConfig{
				TotalWarps:    8,
				ProducerWarps: 2,
				ConsumerWarps: 6,
				Stages:        3,
				TileBytes:     4096,
				TargetArch:    "sm_121a",
			},
			wantBytes: 12288,
			wantErr:   false,
		},
		{
			name: "Valid2StageHopper",
			cfg: AsyncPipelineConfig{
				TotalWarps:    8,
				ProducerWarps: 1,
				ConsumerWarps: 7,
				Stages:        2,
				TileBytes:     1024,
				TargetArch:    "sm_90a",
			},
			wantBytes: 2048,
			wantErr:   false,
		},
		{
			name: "Valid4StageAmpere",
			cfg: AsyncPipelineConfig{
				TotalWarps:    4,
				ProducerWarps: 1,
				ConsumerWarps: 3,
				Stages:        4,
				TileBytes:     2048,
				TargetArch:    "sm_80",
			},
			wantBytes: 8192,
			wantErr:   false,
		},
		{
			name: "TooFewTotalWarps",
			cfg: AsyncPipelineConfig{
				TotalWarps:    1,
				ProducerWarps: 1,
				ConsumerWarps: 0,
				Stages:        2,
				TileBytes:     256,
				TargetArch:    "sm_90a",
			},
			wantErr: true,
		},
		{
			name: "ZeroProducerWarps",
			cfg: AsyncPipelineConfig{
				TotalWarps:    8,
				ProducerWarps: 0,
				ConsumerWarps: 8,
				Stages:        3,
				TileBytes:     4096,
				TargetArch:    "sm_121a",
			},
			wantErr: true,
		},
		{
			name: "ProducerWarpsEqualTotalWarps",
			cfg: AsyncPipelineConfig{
				TotalWarps:    8,
				ProducerWarps: 8,
				ConsumerWarps: 0,
				Stages:        3,
				TileBytes:     4096,
				TargetArch:    "sm_121a",
			},
			wantErr: true,
		},
		{
			name: "MismatchedConsumerWarps",
			cfg: AsyncPipelineConfig{
				TotalWarps:    8,
				ProducerWarps: 2,
				ConsumerWarps: 5,
				Stages:        3,
				TileBytes:     4096,
				TargetArch:    "sm_121a",
			},
			wantErr: true,
		},
		{
			name: "StagesTooLow",
			cfg: AsyncPipelineConfig{
				TotalWarps:    8,
				ProducerWarps: 2,
				ConsumerWarps: 6,
				Stages:        1,
				TileBytes:     4096,
				TargetArch:    "sm_121a",
			},
			wantErr: true,
		},
		{
			name: "StagesTooHigh",
			cfg: AsyncPipelineConfig{
				TotalWarps:    8,
				ProducerWarps: 2,
				ConsumerWarps: 6,
				Stages:        9,
				TileBytes:     4096,
				TargetArch:    "sm_121a",
			},
			wantErr: true,
		},
		{
			name: "NonPositiveTileBytes",
			cfg: AsyncPipelineConfig{
				TotalWarps:    8,
				ProducerWarps: 2,
				ConsumerWarps: 6,
				Stages:        3,
				TileBytes:     0,
				TargetArch:    "sm_121a",
			},
			wantErr: true,
		},
		{
			name: "UnalignedTileBytes",
			cfg: AsyncPipelineConfig{
				TotalWarps:    8,
				ProducerWarps: 2,
				ConsumerWarps: 6,
				Stages:        3,
				TileBytes:     4090,
				TargetArch:    "sm_121a",
			},
			wantErr: true,
		},
		{
			name: "EmptyTargetArch",
			cfg: AsyncPipelineConfig{
				TotalWarps:    8,
				ProducerWarps: 2,
				ConsumerWarps: 6,
				Stages:        3,
				TileBytes:     4096,
				TargetArch:    "",
			},
			wantErr: true,
		},
		{
			name: "PreAmpereTargetArch",
			cfg: AsyncPipelineConfig{
				TotalWarps:    8,
				ProducerWarps: 2,
				ConsumerWarps: 6,
				Stages:        3,
				TileBytes:     4096,
				TargetArch:    "sm_75",
			},
			wantErr: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := tc.cfg.Validate()
			if (err != nil) != tc.wantErr {
				t.Fatalf("Validate() error = %v, wantErr %v", err, tc.wantErr)
			}
			plan, planErr := NewAsyncPipelinePlan(tc.cfg)
			if (planErr != nil) != tc.wantErr {
				t.Fatalf("NewAsyncPipelinePlan() error = %v, wantErr %v", planErr, tc.wantErr)
			}
			if tc.wantErr {
				return
			}
			if got := tc.cfg.SharedBufferBytes(); got != tc.wantBytes {
				t.Errorf("SharedBufferBytes() = %d, want %d", got, tc.wantBytes)
			}
			if got := plan.Config(); got != tc.cfg {
				t.Errorf("plan.Config() = %+v, want %+v", got, tc.cfg)
			}
		})
	}
}

func TestAsyncPipelineEstimateOverlap(t *testing.T) {
	plan, err := NewAsyncPipelinePlan(AsyncPipelineConfig{
		TotalWarps:    8,
		ProducerWarps: 2,
		ConsumerWarps: 6,
		Stages:        3,
		TileBytes:     4096,
		TargetArch:    "sm_121a",
	})
	if err != nil {
		t.Fatalf("NewAsyncPipelinePlan: %v", err)
	}

	tests := []struct {
		name       string
		numTiles   int
		loadCycles int64
		mathCycles int64
		wantSerial int64
		wantPipe   int64
		wantHidden float64
		wantSpeed  float64
		wantErr    bool
	}{
		{
			name:       "16TilesComputeBound",
			numTiles:   16,
			loadCycles: 100,
			mathCycles: 120,
			wantSerial: 3520,
			wantPipe:   2020,
			wantHidden: 0.9375,
			wantSpeed:  3520.0 / 2020.0,
		},
		{
			name:       "16TilesBalanced",
			numTiles:   16,
			loadCycles: 100,
			mathCycles: 100,
			wantSerial: 3200,
			wantPipe:   1700,
			wantHidden: 0.9375,
			wantSpeed:  3200.0 / 1700.0,
		},
		{
			name:       "10TilesLoadBound",
			numTiles:   10,
			loadCycles: 120,
			mathCycles: 100,
			wantSerial: 2200,
			wantPipe:   1300,
			wantHidden: 0.75,
			wantSpeed:  2200.0 / 1300.0,
		},
		{
			name:       "SingleTileNoOverlap",
			numTiles:   1,
			loadCycles: 100,
			mathCycles: 150,
			wantSerial: 250,
			wantPipe:   250,
			wantHidden: 0.0,
			wantSpeed:  1.0,
		},
		{
			name:       "ZeroTilesError",
			numTiles:   0,
			loadCycles: 100,
			mathCycles: 100,
			wantErr:    true,
		},
		{
			name:       "NonPositiveLoadCyclesError",
			numTiles:   8,
			loadCycles: 0,
			mathCycles: 100,
			wantErr:    true,
		},
		{
			name:       "NonPositiveMathCyclesError",
			numTiles:   8,
			loadCycles: 100,
			mathCycles: -10,
			wantErr:    true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			rep, err := plan.EstimateOverlap(tc.numTiles, tc.loadCycles, tc.mathCycles)
			if (err != nil) != tc.wantErr {
				t.Fatalf("EstimateOverlap() error = %v, wantErr %v", err, tc.wantErr)
			}
			if tc.wantErr {
				return
			}
			if rep.SerialCycles != tc.wantSerial {
				t.Errorf("SerialCycles = %d, want %d", rep.SerialCycles, tc.wantSerial)
			}
			if rep.PipelinedCycles != tc.wantPipe {
				t.Errorf("PipelinedCycles = %d, want %d", rep.PipelinedCycles, tc.wantPipe)
			}
			if math.Abs(rep.HiddenLoadFraction-tc.wantHidden) > 1e-6 {
				t.Errorf("HiddenLoadFraction = %v, want %v", rep.HiddenLoadFraction, tc.wantHidden)
			}
			if math.Abs(rep.Speedup-tc.wantSpeed) > 1e-6 {
				t.Errorf("Speedup = %v, want %v", rep.Speedup, tc.wantSpeed)
			}
		})
	}
}

func TestAsyncPipelineEmitCUDAAndCountAsyncCopy(t *testing.T) {
	plan, err := NewAsyncPipelinePlan(AsyncPipelineConfig{
		TotalWarps:    8,
		ProducerWarps: 2,
		ConsumerWarps: 6,
		Stages:        3,
		TileBytes:     4096,
		TargetArch:    "sm_121a",
	})
	if err != nil {
		t.Fatalf("NewAsyncPipelinePlan: %v", err)
	}

	if _, err := plan.EmitCUDA(""); err == nil {
		t.Fatalf("EmitCUDA(\"\") succeeded, want error")
	}
	if _, err := plan.EmitCUDA("9bad_ident"); err == nil {
		t.Fatalf("EmitCUDA(\"9bad_ident\") succeeded, want error")
	}

	src, err := plan.EmitCUDA("megakernel_async_stage")
	if err != nil {
		t.Fatalf("EmitCUDA: %v", err)
	}

	wantSnippets := []string{
		"__device__ __forceinline__ void megakernel_async_stage(",
		"const int warp = threadIdx.x >> 5;",
		"cp.async.ca.shared.global [%0], [%1], 16;",
		"cp.async.commit_group;",
		"cp.async.wait_group %0;",
		"constexpr int kStages = 3;",
		"constexpr int kTileBytes = 4096;",
		"constexpr int kSharedBufferBytes = 12288;",
	}
	for _, snip := range wantSnippets {
		if !strings.Contains(src, snip) {
			t.Errorf("EmitCUDA missing snippet %q in:\n%s", snip, src)
		}
	}

	if got := plan.CountAsyncCopyInstructions(src); got < 3 {
		t.Errorf("CountAsyncCopyInstructions(cudaSrc) = %d, want >= 3", got)
	}

	ptxSample := `
.version 8.5
.target sm_121a
.address_size 64

// Commented cp.async.ca.shared.global should not be counted.
/* Block comment cp.async.commit_group; */
.visible .entry async_kernel() {
	cp.async.ca.shared.global [%r1], [%rd1], 16;
	cp.async.cg.shared.global [%r2], [%rd2], 16;
	cp.async.commit_group;
	cp.async.wait_group 1;
	cp.async.wait_all;
	ret;
}
`
	if got := plan.CountAsyncCopyInstructions(ptxSample); got != 5 {
		t.Errorf("CountAsyncCopyInstructions(ptxSample) = %d, want 5", got)
	}
}
