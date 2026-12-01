package telemetry

import (
	"testing"

	"github.com/tmc/lib/nvidia/nvml"
)

type throttleMock struct {
	modern, legacy int
	err            error
}

func (d *throttleMock) CurrentClocksEventReasons() (uint64, error) {
	d.modern++
	return 1, d.err
}

func (d *throttleMock) CurrentClocksThrottleReasons(mask *uint64) error {
	d.legacy++
	*mask = 1 << 8
	return nil
}

func TestThrottle(t *testing.T) {
	for _, tc := range []struct {
		name           string
		err            error
		mask           uint64
		modern, legacy int
	}{
		{"modern", nil, 1, 2, 0},
		{"legacy", nvml.ErrNotSupported, 1 << 8, 1, 2},
		{"transient", nvml.ErrUnknown, 1, 2, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d := &throttleMock{err: tc.err}
			poll := throttleQuery(d)
			for range 2 {
				mask, err := poll()
				if mask != tc.mask {
					t.Fatalf("mask = %#x, want %#x", mask, tc.mask)
				}
				if tc.legacy == 0 && err != tc.err {
					t.Fatalf("error = %v, want %v", err, tc.err)
				}
			}
			if d.modern != tc.modern || d.legacy != tc.legacy {
				t.Fatalf("calls: %d modern, %d legacy", d.modern, d.legacy)
			}
		})
	}
	for bit := range throttleReasonNames {
		mask := uint64(1)<<bit | uint64(1)<<63
		rs := throttleReadings(nil, mask, nil)
		if rs[0].IntValue != mask {
			t.Fatalf("raw mask = %#x, want %#x", rs[0].IntValue, mask)
		}
		for i, r := range rs[1:] {
			if r.Name != "throttle_"+throttleReasonNames[i] || r.IntValue != (mask>>i)&1 || !r.IsInt {
				t.Fatalf("bit %d: bad reading %+v", bit, r)
			}
		}
	}
}
