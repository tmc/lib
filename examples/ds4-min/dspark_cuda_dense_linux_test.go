//go:build linux

package main

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
)

func TestDSparkHeadQ81Policy(t *testing.T) {
	for _, tc := range []struct {
		val  string
		want bool
	}{
		{"", false},
		{"0", false},
		{"1", true},
		{"true", false},
	} {
		t.Run("val="+tc.val, func(t *testing.T) {
			t.Setenv("DS4_EXPERIMENT_DSPARK_HEAD_Q81", tc.val)
			if got := dsparkHeadQ81Enabled(); got != tc.want {
				t.Fatalf("dsparkHeadQ81Enabled() = %v, want %v", got, tc.want)
			}
		})
	}
}

func TestDSparkDenseQ81Policy(t *testing.T) {
	for _, tc := range []struct {
		val       string
		wantFull  bool
		wantRange bool
	}{
		{"", false, false},
		{"0", false, false},
		{"1", true, true},
		{"all", true, true},
		{"full", true, false},
		{"range", false, true},
		{"bogus", false, false},
	} {
		t.Run("val="+tc.val, func(t *testing.T) {
			t.Setenv("DS4_EXPERIMENT_DSPARK_DENSE_Q81", tc.val)
			if got := dsparkDenseQ81Enabled(false); got != tc.wantFull {
				t.Fatalf("dsparkDenseQ81Enabled(false) = %v, want %v", got, tc.wantFull)
			}
			if got := dsparkDenseQ81Enabled(true); got != tc.wantRange {
				t.Fatalf("dsparkDenseQ81Enabled(true) = %v, want %v", got, tc.wantRange)
			}
		})
	}
}

func TestDSparkHeadQ81Guards(t *testing.T) {
	r := &cudaRuntime{cudaFoundation: &cudaFoundation{}}
	validWeight := cudaModelTensor{name: "output.weight", typeID: 8, dimensions: []uint64{uint64(Flash.Embed), uint64(Flash.Vocab)}, device: driver.DevicePtr(0x1000)}
	if err := encodeDSparkHeadQ81(nil, validWeight, cuda.Slice[float32]{}, cuda.Slice[float32]{}); err == nil || !strings.Contains(err.Error(), "missing runtime") {
		t.Fatalf("nil runtime err = %v, want missing runtime", err)
	}
	badType := validWeight
	badType.typeID = 1
	if err := encodeDSparkHeadQ81(r, badType, cuda.Slice[float32]{}, cuda.Slice[float32]{}); err == nil || !strings.Contains(err.Error(), "invalid weight or hidden shape") {
		t.Fatalf("bad type err = %v, want invalid weight or hidden shape", err)
	}
	if err := encodeDSparkHeadQ81(r, validWeight, cuda.Slice[float32]{}, cuda.Slice[float32]{}); err == nil || !strings.Contains(err.Error(), "invalid weight or hidden shape") {
		t.Fatalf("empty hidden err = %v, want invalid weight or hidden shape", err)
	}
}

func TestDSparkDenseQ81Guards(t *testing.T) {
	r := &cudaRuntime{cudaFoundation: &cudaFoundation{}}
	validTensor := cudaModelTensor{name: "mtp.0.attn_kv.weight", typeID: 8, dimensions: []uint64{4096, 512}, device: driver.DevicePtr(0x2000)}
	if err := encodeDSparkDenseQ81(nil, validTensor, cuda.Slice[float32]{}, cuda.Slice[float32]{}); err == nil || !strings.Contains(err.Error(), "missing runtime") {
		t.Fatalf("nil runtime err = %v, want missing runtime", err)
	}
	badType := validTensor
	badType.typeID = 0
	if err := encodeDSparkDenseQ81(r, badType, cuda.Slice[float32]{}, cuda.Slice[float32]{}); err == nil || !strings.Contains(err.Error(), "invalid Q8_0 tensor") {
		t.Fatalf("bad type err = %v, want invalid Q8_0 tensor", err)
	}
	zeroPtr := validTensor
	zeroPtr.device = 0
	if err := encodeDSparkDenseQ81(r, zeroPtr, cuda.Slice[float32]{}, cuda.Slice[float32]{}); err == nil || !strings.Contains(err.Error(), "invalid Q8_0 tensor") {
		t.Fatalf("zero ptr err = %v, want invalid Q8_0 tensor", err)
	}
	if err := encodeDSparkDenseQ81(r, validTensor, cuda.Slice[float32]{}, cuda.Slice[float32]{}); err == nil || !strings.Contains(err.Error(), "invalid shape") {
		t.Fatalf("empty input err = %v, want invalid shape", err)
	}
}
