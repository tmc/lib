package errbound

import (
	"crypto/sha256"
	"encoding/hex"
	"math"
	"testing"
)

func TestDigest(t *testing.T) {
	tests := []struct {
		name string
		vs   [][]float64
		want []byte // the bytes digested
	}{
		{"empty", nil, nil},
		{"one", [][]float64{{1}}, []byte{0, 0, 0, 0, 0, 0, 0xf0, 0x3f}},
		{"two outputs", [][]float64{{1}, {-2}}, []byte{0, 0, 0, 0, 0, 0, 0xf0, 0x3f, 0, 0, 0, 0, 0, 0, 0, 0xc0}},
		{"inf", [][]float64{{math.Inf(1)}}, []byte{0, 0, 0, 0, 0, 0, 0xf0, 0x7f}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			sum := sha256.Sum256(tt.want)
			if got, want := digest(tt.vs), "sha256:"+hex.EncodeToString(sum[:]); got != want {
				t.Errorf("digest = %s, want %s", got, want)
			}
		})
	}
	// Splitting the same values across outputs digests the same bytes.
	if digest([][]float64{{1, 2}}) != digest([][]float64{{1}, {2}}) {
		t.Error("digest depends on output boundaries")
	}
}
