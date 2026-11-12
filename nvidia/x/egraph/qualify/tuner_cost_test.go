package qualify

import (
	"errors"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaroofline"
)

// TestRankVariantsRefusesUnknownDevice checks that RankVariants prices a
// variant only with its own device's ceilings: a config naming no device,
// an arch row with no tensor peak, or a ceiling with no SM count is an
// error, not priced as an H200.
func TestRankVariantsRefusesUnknownDevice(t *testing.T) {
	attn := Variant{
		Name:   "attn",
		Op:     "paged_attention",
		Key:    "paged_attention/Hq=16/Hkv=2/qlen=1/window=0/page=1/q=e4m3/out=bf16/qkfp8/gate=2304:1280:1e-05",
		Launch: Launch{Block: 128, Warps: 4, Stages: 4, SplitKV: 256, KVDepth: 1, Swizzle: true},
	}
	shape := TuningShape{Batch: 1, MaxKeys: 80000}
	tests := []struct {
		name    string
		cfg     CostConfig
		wantErr string
		wantIs  error
	}{
		{name: "no device", cfg: CostConfig{}, wantErr: "names no device"},
		{name: "sm_121 arch row has no tensor peak", cfg: CostConfig{Device: "sm_121"}, wantIs: errNoTensorPeak},
		// sm_90 is the H100s' and the H200's; it has no one ceiling.
		{name: "sm_90 has no ceiling", cfg: CostConfig{Device: "sm_90"}, wantErr: "unknown architecture"},
		{
			name: "ceiling without an SM count",
			cfg: CostConfig{Ceiling: cudaroofline.Ceiling{
				Residency: cudaroofline.DeviceResident, PeakTFLOPS: 10, PeakMemoryGBps: 100,
			}, TensorTFLOPS: 100},
			wantErr: "no SM count",
		},
		{name: "h200", cfg: CostConfig{Device: "NVIDIA H200"}},
		{name: "gb10", cfg: CostConfig{Device: "NVIDIA GB10"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ranked, err := RankVariants([]Variant{attn}, shape, tt.cfg)
			switch {
			case tt.wantIs != nil:
				if !errors.Is(err, tt.wantIs) {
					t.Fatalf("RankVariants = %+v, %v; want %v", ranked, err, tt.wantIs)
				}
			case tt.wantErr != "":
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("RankVariants = %+v, %v; want error containing %q", ranked, err, tt.wantErr)
				}
			default:
				if err != nil {
					t.Fatal(err)
				}
				if len(ranked) != 1 || !(ranked[0].EstimatedNs > 0) || ranked[0].EstimatedNs > 1e9 {
					t.Fatalf("ranked = %+v, want one finite estimate", ranked)
				}
			}
		})
	}
}

// TestRankVariantsUsesDeviceSMs checks that wave quantization uses the
// device's own SM count: GB10's 48, not Hopper's 132.
func TestRankVariantsUsesDeviceSMs(t *testing.T) {
	v := Variant{
		Name:   "attn",
		Op:     "paged_attention",
		Key:    "paged_attention/Hq=16/Hkv=2/qlen=1/window=0/page=1/q=e4m3/out=bf16/qkfp8/gate=2304:1280:1e-05",
		Launch: Launch{Block: 128, Warps: 4, Stages: 4, SplitKV: 256, KVDepth: 1, Swizzle: true},
	}
	for _, tt := range []struct {
		device string
		sms    int
	}{{"NVIDIA H200", 132}, {"NVIDIA GB10", 48}} {
		ranked, err := RankVariants([]Variant{v}, TuningShape{Batch: 1, MaxKeys: 80000}, CostConfig{Device: tt.device})
		if err != nil {
			t.Fatal(err)
		}
		r := ranked[0]
		if slots := float64(tt.sms * r.ResidentCTAsPerSM); r.FractionalWaves != float64(r.NumCTAs)/slots {
			t.Errorf("%s: FractionalWaves = %v, want %d CTAs / (%d SMs * %d)", tt.device, r.FractionalWaves, r.NumCTAs, tt.sms, r.ResidentCTAsPerSM)
		}
	}
}
