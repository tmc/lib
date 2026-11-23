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
