package limiter

import (
	"errors"
	"testing"
)

func TestUnattributed(t *testing.T) {
	tests := []struct {
		name                string
		samples, attributed uint64
		want                bool
	}{
		{"no samples", 0, 0, false},
		{"all attributed", 2000, 2000, false},
		{"some attributed", 2000, 1, false},
		{"more attributed than counted", 2000, 2040, false},
		{"none attributed", 2000, 0, true},
		{"one sample, not attributed", 1, 0, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := unattributed("k", tt.samples, tt.attributed)
			if got := errors.Is(err, ErrUnattributed); got != tt.want {
				t.Errorf("unattributed(k, %d, %d) = %v, want ErrUnattributed %v", tt.samples, tt.attributed, err, tt.want)
			}
			if err != nil && !tt.want {
				t.Errorf("unattributed(k, %d, %d) = %v, want nil", tt.samples, tt.attributed, err)
			}
		})
	}
}

func TestPeriod(t *testing.T) {
	tests := []struct {
		name string
		set  uint32
		ns   float64
		sms  int
		want uint32
	}{
		{"355 us on 48 SMs", 0, 355e3, 48, 14},
		{"142 us on 48 SMs", 0, 142e3, 48, 13},
		{"3.5 us on 48 SMs", 0, 3.5e3, 48, 8},
		{"no SM count", 0, 355e3, 0, 9},
		{"shorter than the shortest period", 0, 1, 1, 5},
		{"longer than the longest period", 0, 60e9, 48, 20},
		{"set", 12, 355e3, 48, 12},
		{"set outside the chosen range", 3, 355e3, 48, 3},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := (Options{Period: tt.set}).period(tt.ns, tt.sms); got != tt.want {
				t.Errorf("Options{Period: %d}.period(%g, %d) = %d, want %d", tt.set, tt.ns, tt.sms, got, tt.want)
			}
		})
	}
}

func TestKernels(t *testing.T) {
	tests := []struct {
		name string
		ins  []*Input
		want string
	}{
		{"one", []*Input{{Kernel: "a"}}, "a"},
		{"two", []*Input{{Kernel: "a"}, {Kernel: "b"}}, "a, b"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := kernels(tt.ins); got != tt.want {
				t.Errorf("kernels = %q, want %q", got, tt.want)
			}
		})
	}
}

func TestCollectAllRejects(t *testing.T) {
	tests := []struct {
		name string
		ks   []Kernel
		want string
	}{
		{"no kernels", nil, "collect: no kernels"},
		{"nil Run", []Kernel{{Name: "k"}}, "collect: kernel 0: nil Run"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := CollectAll(nil, tt.ks, Options{})
			if err == nil || err.Error() != tt.want {
				t.Errorf("CollectAll error = %v, want %s", err, tt.want)
			}
		})
	}
}
