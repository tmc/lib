package qualify

import (
	"slices"
	"testing"
)

// TestWaveTailNeedsSMCount checks that the wave-tail cures use the
// observation's SM count and change nothing when it is unknown, rather than
// assuming an H200's 132.
func TestWaveTailNeedsSMCount(t *testing.T) {
	bns := []BottleneckKind{BottleneckWaveTail}
	g := TileGEMMKnobs{Name: "g", LinearEpilogue: true}
	for _, tt := range []struct{ sms, want int }{{0, 0}, {20, 20}} {
		got, _ := RefineTileGEMMKnobs(g, KernelObservation{DeviceSMs: tt.sms}, bns, nil)
		if got.StreamK != tt.want {
			t.Errorf("tile GEMM with %d SMs: StreamK = %d, want %d", tt.sms, got.StreamK, tt.want)
		}
	}

	// 8 KV heads over 4096 keys: chunk 128 gives 256 CTAs, 5.33 waves on 48
	// SMs (a tail); chunk 64 gives 512, 10.67 waves.
	a := PagedAttentionKnobs{Name: "a", Hq: 32, Hkv: 8, Chunk: 256}
	for _, tt := range []struct{ sms, want int }{{0, 256}, {48, 64}} {
		got, _ := RefinePagedAttentionKnobs(a, 1, 4096, KernelObservation{DeviceSMs: tt.sms}, bns, nil)
		if got.Chunk != tt.want {
			t.Errorf("paged attention with %d SMs: Chunk = %d, want %d", tt.sms, got.Chunk, tt.want)
		}
	}
}

// TestSyntheticWaveTailUsesDeviceSMs checks that a hypothesised wave tail is
// built on the device's own SM count, not raised to 132, and that without a
// count there is no wave tail to hypothesise.
func TestSyntheticWaveTailUsesDeviceSMs(t *testing.T) {
	obs := syntheticObservationForBottleneck("k", 48, BottleneckWaveTail)
	if obs.DeviceSMs != 48 || obs.GridBlocks != 57 {
		t.Errorf("48 SMs: DeviceSMs %d, GridBlocks %d; want 48, 57", obs.DeviceSMs, obs.GridBlocks)
	}
	if !slices.Contains(ClassifyBottlenecks(obs), BottleneckWaveTail) {
		t.Errorf("48 SMs: %v lacks a wave tail", ClassifyBottlenecks(obs))
	}
	obs = syntheticObservationForBottleneck("k", 0, BottleneckWaveTail)
	if obs.DeviceSMs != 0 || obs.GridBlocks != 0 {
		t.Errorf("unknown SMs: DeviceSMs %d, GridBlocks %d; want 0, 0", obs.DeviceSMs, obs.GridBlocks)
	}
}

// TestResolveLoopDeviceSMs checks that the SM count comes from the cost
// model's device and is zero, not 132 or 48, for one it does not know.
func TestResolveLoopDeviceSMs(t *testing.T) {
	tests := []struct {
		cfg  PTXASLoopConfig
		want int
	}{
		{PTXASLoopConfig{DeviceSMs: 7, Device: "NVIDIA H200"}, 7},
		{PTXASLoopConfig{Device: "NVIDIA H200"}, 132},
		{PTXASLoopConfig{Device: "NVIDIA GB10"}, 48},
		{PTXASLoopConfig{Device: "NVIDIA B200"}, 0},
		{PTXASLoopConfig{Arch: "sm_107a"}, 0},
		{PTXASLoopConfig{}, 0},
	}
	for _, tt := range tests {
		if got := resolveLoopDeviceSMs(tt.cfg); got != tt.want {
			t.Errorf("resolveLoopDeviceSMs(%+v) = %d, want %d", tt.cfg, got, tt.want)
		}
	}
}
