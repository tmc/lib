package cudakv

import (
	"errors"
	"math"
	"testing"
)

func TestClearVerified(t *testing.T) {
	negZero := math.Float32frombits(1 << 31)
	errIO := errors.New("injected")
	for _, tt := range []struct {
		name    string
		device  []float32
		write   int // elements the write stores; -1 fails
		read    int // elements the read fills; -1 fails
		wantErr bool
	}{
		{"cleared", []float32{1, negZero, 3}, 3, 3, false},
		{"partial write", []float32{1, negZero, 3}, 2, 3, true},
		{"negative zero kept", []float32{0, negZero, 0}, 0, 3, true},
		{"partial read", []float32{1, 2, 3}, 3, 2, true},
		{"write fails", []float32{0, 0, 0}, -1, 3, true},
		{"read fails", []float32{1, 2, 3}, 3, -1, true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			write := func(src []float32) error {
				if tt.write < 0 {
					return errIO
				}
				copy(tt.device[:tt.write], src)
				return nil
			}
			read := func(dst []float32) error {
				if tt.read < 0 {
					return errIO
				}
				copy(dst[:tt.read], tt.device)
				return nil
			}
			err := clearVerified(len(tt.device), write, read)
			if (err != nil) != tt.wantErr {
				t.Fatalf("clearVerified = %v, want error %v", err, tt.wantErr)
			}
		})
	}
}

func TestClearBuffersRejectsIncompleteCache(t *testing.T) {
	for _, c := range []*Cache{
		nil,
		{},
		{closed: true, numLayers: 1, layers: make([]LayerCache, 1)},
		{numLayers: 2, layers: make([]LayerCache, 1)},
		{numLayers: 1, numKVHeads: 1, headDim: 1, maxSeqLen: 1, layers: make([]LayerCache, 1)},
	} {
		if err := c.ClearBuffers(); err == nil {
			t.Errorf("ClearBuffers(%+v) succeeded on an incomplete cache", c)
		}
	}
}
