package main

import (
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cudakv"
	"github.com/tmc/lib/nvidia/x/cudaroofline"
)

// llama1BModelConfig is Llama-3.2-1B's config.json, as far as the decode
// floor reads it.
func llama1BModelConfig() ModelConfig {
	return ModelConfig{HiddenSize: 2048, IntermediateSize: 8192, NumHiddenLayers: 16, NumAttentionHeads: 32, NumKeyValueHeads: 8, VocabSize: 128256, TieWordEmbeddings: true}
}

func TestDecodeStepBytes(t *testing.T) {
	// Per layer: q,k,v,o 2048x(2048+512+512+2048) and gate, up, down
	// 3x2048x8192 = 60817408 elements, plus two 2048-element bf16 norms.
	tests := []struct {
		name string
		w    decodeWork
		want uint64
	}{
		// 16x(60817408x2+8192) + 128256x2048x2 + 4096 weights, one
		// 4096-byte embedding row, 16x2x512x2x301 KV bytes.
		{"bf16 1 row ctx 300", decodeWork{Rows: 1, Context: 300, WeightBytes: 2, HeadBytes: 2, KV: cudakv.BF16}, 2481496064},
		{"bf16 4 rows ctx 300", decodeWork{Rows: 4, Context: 300, WeightBytes: 2, HeadBytes: 2, KV: cudakv.BF16}, 2511097856},
		{"fp8 1 row ctx 0", decodeWork{Rows: 1, Context: 0, WeightBytes: 1, HeadBytes: 1, KV: cudakv.BF16}, 1235918848},
		{"fp8 kv 1 row ctx 300", decodeWork{Rows: 1, Context: 300, WeightBytes: 2, HeadBytes: 2, KV: cudakv.FP8E4M3}, 2481496064 - 9863168/2},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := decodeStepBytes(llama1BModelConfig(), tt.w)
			if err != nil {
				t.Fatal(err)
			}
			if got != tt.want {
				t.Errorf("decodeStepBytes = %d, want %d (off by %d)", got, tt.want, int64(got)-int64(tt.want))
			}
		})
	}
}

func TestDecodeStepBytesInvalid(t *testing.T) {
	ok := decodeWork{Rows: 1, WeightBytes: 2, HeadBytes: 2, KV: cudakv.BF16}
	for _, w := range []decodeWork{
		{WeightBytes: 2, HeadBytes: 2, KV: cudakv.BF16},
		{Rows: 1, Context: -1, WeightBytes: 2, HeadBytes: 2, KV: cudakv.BF16},
		{Rows: 1, HeadBytes: 2, KV: cudakv.BF16},
		{Rows: 1, WeightBytes: 2, HeadBytes: 2},
	} {
		if _, err := decodeStepBytes(llama1BModelConfig(), w); err == nil {
			t.Errorf("decodeStepBytes(%+v) succeeded", w)
		}
	}
	if _, err := decodeStepBytes(ModelConfig{}, ok); err == nil {
		t.Error("decodeStepBytes on an empty config succeeded")
	}
}

// testHostModel returns a GB10 device-resident model whose memory ceiling
// is a host record of gbps.
func testHostModel(t *testing.T, gbps float64) *cudaroofline.Model {
	t.Helper()
	r := cudaroofline.BandwidthRecord{
		Version: cudaroofline.BandwidthRecordVersion, Host: "h", Device: "NVIDIA GB10", Architecture: "sm_121",
		Residency: cudaroofline.DeviceResident, Driver: 13000, Commit: "c", Date: time.Unix(1, 0), Method: "m",
		TotalSMs: 48, BufferBytes: 1 << 30, GBps: gbps,
		Sweep: []cudaroofline.BandwidthPoint{{SMs: 48, BytesInFlightPerSM: 1, Runs: 1, MinGBps: gbps, MedianGBps: gbps, MaxGBps: gbps}},
	}
	m, err := cudaroofline.NewHostModel("h", "NVIDIA GB10", "sm_121", cudaroofline.DeviceResident, []cudaroofline.BandwidthRecord{r})
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func TestDecodeFloorArithmetic(t *testing.T) {
	m := testHostModel(t, 200)
	f, err := newDecodeFloor(m, 2_000_000, 30_000)
	if err != nil {
		t.Fatal(err)
	}
	// 2e6 bytes at 200 GB/s (200 bytes/ns) is 10000 ns.
	if f.MemoryNs != 10_000 || f.SerialNs() != 40_000 || f.OverlappedNs() != 30_000 {
		t.Fatalf("floor %+v: serial %v overlapped %v, want memory 10000, serial 40000, overlapped 30000", f, f.SerialNs(), f.OverlappedNs())
	}
	if got := f.Report(80_000); !strings.Contains(got, "2.00x serial floor") || !strings.Contains(got, "12.5% of measured bandwidth") {
		t.Errorf("Report(80000) = %q", got)
	}
	if _, err := newDecodeFloor(m, 1, -1); err == nil {
		t.Error("negative launch and sync time accepted")
	}
}

// TestDecodeFloorRefusesNominal checks that a floor is never taken against
// a table ceiling: one measured on another unit, or a datasheet figure.
func TestDecodeFloorRefusesNominal(t *testing.T) {
	m, err := cudaroofline.NewHostModel("h", "NVIDIA GB10", "sm_121", cudaroofline.DeviceResident, nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := newDecodeFloor(m, 1, 0); err == nil {
		t.Fatalf("floor taken against a %s ceiling of %v GB/s", m.Ceiling.MemoryBasis(), m.Ceiling.PeakMemoryGBps)
	}
}
