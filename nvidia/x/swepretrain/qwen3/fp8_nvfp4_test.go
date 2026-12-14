package qwen3

import (
	"math"
	"testing"
)

func TestParseLinearPrecision(t *testing.T) {
	tests := []struct {
		in      string
		want    LinearPrecision
		wantErr bool
	}{
		{"", PrecisionBF16, false},
		{"bf16", PrecisionBF16, false},
		{"fp8", PrecisionFP8, false},
		{"mxfp8", PrecisionMXFP8, false},
		{"nvfp4", PrecisionNVFP4, false},
		{"fp16", "", true},
		{"int4", "", true},
	}
	for _, tc := range tests {
		got, err := ParseLinearPrecision(tc.in)
		if (err != nil) != tc.wantErr {
			t.Errorf("ParseLinearPrecision(%q) err=%v, wantErr=%v", tc.in, err, tc.wantErr)
			continue
		}
		if got != tc.want {
			t.Errorf("ParseLinearPrecision(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}

func TestBlockScaleLayoutBijection(t *testing.T) {
	cases := []struct {
		rows   int
		sfCols int
	}{
		{128, 16},
		{256, 32},
		{512, 16},
		{2048, 32},
	}
	for _, tc := range cases {
		total := BlockScaleBytes(tc.rows, tc.sfCols)
		seen := make([]bool, total)
		for r := 0; r < tc.rows; r++ {
			for c := 0; c < tc.sfCols; c++ {
				off := BlockScaleOffset(r, c, tc.sfCols)
				if off < 0 || off >= total {
					t.Fatalf("rows=%d sfCols=%d (%d,%d) -> off=%d out of [0,%d)", tc.rows, tc.sfCols, r, c, off, total)
				}
				if seen[off] {
					t.Fatalf("rows=%d sfCols=%d duplicate offset %d at (%d,%d)", tc.rows, tc.sfCols, off, r, c)
				}
				seen[off] = true
			}
		}
		// Exact coverage when rows%128==0 and sfCols%4==0.
		if tc.rows%128 == 0 && tc.sfCols%4 == 0 {
			for i, ok := range seen {
				if !ok {
					t.Fatalf("rows=%d sfCols=%d uncovered byte offset %d", tc.rows, tc.sfCols, i)
				}
			}
		}
	}
}

func TestEncodeUE8M0(t *testing.T) {
	tests := []struct {
		in   float32
		want uint8
	}{
		{0.0, 127},
		{-1.0, 127},
		{1.0, 127},
		{2.0, 128},
		{1.5, 128}, // ceil power-of-2 >= 1.5 is 2.0 (exp 128)
		{0.5, 126},
		{0.75, 127}, // ceil power-of-2 >= 0.75 is 1.0 (exp 127)
		{float32(math.Ldexp(1.0, 10)), 137},
	}
	for _, tc := range tests {
		got := EncodeUE8M0(tc.in)
		if got != tc.want {
			t.Errorf("EncodeUE8M0(%g) = %d, want %d", tc.in, got, tc.want)
		}
	}
}
