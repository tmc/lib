//go:build !tpu

package main

import (
	"errors"
	"slices"
	"testing"
)

const mib = 1 << 20

func TestServeStepBytes(t *testing.T) {
	llama1B := ModelConfig{HiddenSize: 2048, IntermediateSize: 8192, NumHiddenLayers: 16, NumAttentionHeads: 32, NumKeyValueHeads: 8, MaxSeqLen: 131072}
	// 256 blocks of 16 positions, 16 layers of 8 key and value heads of 64,
	// two bytes each.
	const pool1B = 256 * 16 * 16 * 2 * 8 * 64 * 2
	tests := []struct {
		name     string
		one, two int64
		want     int64
	}{
		{name: "per layer and fixed", one: 100 * mib, two: 150 * mib, want: 100*mib + 15*50*mib + pool1B},
		{name: "nothing per layer", one: 100 * mib, two: 100 * mib, want: 100*mib + pool1B},
		{name: "noisy second probe", one: 100 * mib, two: 90 * mib, want: 100*mib + pool1B},
		{name: "nothing measured", want: pool1B},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := serveStepBytes(llama1B, tt.one, tt.two); got != tt.want {
				t.Errorf("serveStepBytes(%d, %d) = %d, want %d", tt.one, tt.two, got, tt.want)
			}
		})
	}
}

func TestTPDeviceMemory(t *testing.T) {
	const gib = 1 << 30
	// One GiB replicated on each rank, six GiB split between them.
	w := tpWeightBytes{Replicated: gib, Sharded: 6 * gib}
	tests := []struct {
		name string
		peer *deviceMemory
		want []deviceMemory
	}{
		{
			name: "two devices",
			peer: &deviceMemory{Ordinal: 1, Free: 20 * gib},
			want: []deviceMemory{
				{Ordinal: 0, Free: 12 * gib, Step: 6 * gib, PerSlot: gib / 2},
				{Ordinal: 1, Free: 20 * gib, Step: 6 * gib, PerSlot: gib / 2},
			},
		},
		{
			name: "one device",
			want: []deviceMemory{{Ordinal: 0, Free: 12 * gib, Step: 12 * gib, PerSlot: gib}},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// The engine's device has 5 GiB free beside the unsharded
			// weights, and each rank's step allocates 2 GiB.
			got := tpDeviceMemory(0, 5*gib, tt.peer, 2*gib, w, gib)
			if !slices.Equal(got, tt.want) {
				t.Errorf("tpDeviceMemory =\n%v\nwant\n%v", got, tt.want)
			}
		})
	}
}

func TestCheckedFree(t *testing.T) {
	if got, err := checkedFree(1, 3*mib, nil); err != nil || got != 3*mib {
		t.Errorf("checkedFree(3 MiB, nil) = %d, %v; want %d, nil", got, err, 3*mib)
	}
	failed := errors.New("injected")
	if got, err := checkedFree(1, 0, failed); !errors.Is(err, failed) {
		t.Errorf("checkedFree(0, failed) = %d, %v; want an error", got, err)
	}
}
