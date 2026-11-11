package cuda

import (
	"errors"
	"slices"
	"testing"
)

func TestOpenDevicesClosesOnError(t *testing.T) {
	errOpen := errors.New("open failed")
	errClose := errors.New("close failed")
	tests := []struct {
		name       string
		n          int
		failAt     int // -1: no failure
		closeErr   error
		wantClosed []int
		wantErrs   []error
	}{
		{name: "all open", n: 3, failAt: -1},
		{name: "first fails", n: 3, failAt: 0, wantErrs: []error{errOpen}},
		{name: "third fails", n: 3, failAt: 2, wantClosed: []int{0, 1}, wantErrs: []error{errOpen}},
		{name: "close fails too", n: 2, failAt: 1, closeErr: errClose, wantClosed: []int{0}, wantErrs: []error{errOpen, errClose}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var closed []int
			open := func(i int) (*Device, error) {
				if i == tt.failAt {
					return nil, errOpen
				}
				return &Device{ordinal: i}, nil
			}
			closeDev := func(d *Device) error {
				closed = append(closed, d.ordinal)
				return tt.closeErr
			}
			devs, err := openDevices(tt.n, open, closeDev)
			if tt.failAt < 0 {
				if err != nil || len(devs) != tt.n {
					t.Fatalf("openDevices = %d devices, %v; want %d, nil", len(devs), err, tt.n)
				}
				if len(closed) != 0 {
					t.Fatalf("closed %v on success", closed)
				}
				return
			}
			if devs != nil {
				t.Errorf("devs = %v, want nil", devs)
			}
			for _, want := range tt.wantErrs {
				if !errors.Is(err, want) {
					t.Errorf("err = %v, want it to wrap %v", err, want)
				}
			}
			if !slices.Equal(closed, tt.wantClosed) {
				t.Errorf("closed = %v, want %v", closed, tt.wantClosed)
			}
		})
	}
}
