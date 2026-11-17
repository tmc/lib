// SPDX-License-Identifier: Apache-2.0

package quant

import (
	"encoding/binary"
	"testing"

	"github.com/tmc/lib/nvidia/x/nn/ref"
)

func TestNormQuantReference(t *testing.T) {
	in := make([]float32, 32)
	for i := range in {
		in[i] = float32(i)
	}
	got, e := RMSNormQ8_1(in, nil, 1, 32, 1e-5, false)
	if e != nil || len(got) != 1 {
		t.Fatalf("quant=%v err=%v", got, e)
	}
}
func TestWeightedNormSemantics(t *testing.T) {
	_, e := RMSNormQ8_1(make([]float32, 32), make([]float32, 31), 1, 32, 1e-5, true)
	if e == nil {
		t.Fatal("accepted short weight")
	}
}
func TestQuantRoundingAndSaturation(t *testing.T) {
	in := make([]float32, 32)
	in[0] = 100
	got, e := RMSNormQ8_1(in, nil, 1, 32, 0, false)
	if e != nil || got[0].Quants[0] != 127 {
		t.Fatalf("quant=%v err=%v", got, e)
	}
}

func TestDequantizeQ4_0(t *testing.T) {
	data := make([]byte, 18)
	binary.LittleEndian.PutUint16(data[0:2], 0x3C00) // 1.0
	data[2] = 0x98                                   // low: 8 -> 0, high: 9 -> 1

	out, err := DequantizeQ4_0(data, 32)
	if err != nil {
		t.Fatalf("DequantizeQ4_0 failed: %v", err)
	}

	if out[0] != 0.0 {
		t.Errorf("out[0] = %f, want 0.0", out[0])
	}
	if out[16] != 1.0 {
		t.Errorf("out[16] = %f, want 1.0", out[16])
	}
}

func TestDequantizeQ8_0(t *testing.T) {
	data := make([]byte, 34)
	binary.LittleEndian.PutUint16(data[0:2], 0x3C00) // 1.0
	data[2] = 42                                     // int8(42)

	out, err := DequantizeQ8_0(data, 32)
	if err != nil {
		t.Fatalf("DequantizeQ8_0 failed: %v", err)
	}

	if out[0] != 42.0 {
		t.Errorf("out[0] = %f, want 42.0", out[0])
	}
}

func TestRMSNormQ8_1MatchesSharedRefOracle(t *testing.T) {
	in := make([]float32, 64)
	w := make([]float32, 32)
	for i := range in {
		in[i] = float32((i%13)-6) * 0.375
	}
	for i := range w {
		w[i] = 0.5 + float32(i%7)*0.25
	}
	got, err := RMSNormQ8_1(in, w, 2, 32, 1e-5, true)
	if err != nil {
		t.Fatalf("RMSNormQ8_1: %v", err)
	}
	want, err := ref.RMSNormQ8_1ScaledSum(in, w, 2, 32, 1e-5, true)
	if err != nil {
		t.Fatalf("ref.RMSNormQ8_1ScaledSum: %v", err)
	}
	if len(got) != len(want) {
		t.Fatalf("len(got)=%d, want %d", len(got), len(want))
	}
	for i := range got {
		if got[i].D != want[i].D || got[i].S != want[i].S || got[i].Quants != want[i].Quants {
			t.Fatalf("block %d mismatch: got %+v, want %+v", i, got[i], want[i])
		}
	}
}
