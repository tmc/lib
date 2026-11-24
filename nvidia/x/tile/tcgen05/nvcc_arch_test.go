package tcgen05

import (
	"slices"
	"testing"
)

func TestNVCCArchFlags(t *testing.T) {
	tests := []struct {
		arch string
		want []string
	}{
		{"sm_103a", []string{"-gencode", "arch=compute_103a,code=sm_103a"}},
		{"sm_100a", []string{"-gencode", "arch=compute_100a,code=sm_100a"}},
		{"sm_107a", []string{"-gencode", "arch=compute_107a,code=sm_107a"}},
		{"sm_103", []string{"-arch=sm_103"}},
		{"sm_80", []string{"-arch=sm_80"}},
	}
	for _, tt := range tests {
		if got := nvccArchFlags(tt.arch); !slices.Equal(got, tt.want) {
			t.Errorf("nvccArchFlags(%q) = %q, want %q", tt.arch, got, tt.want)
		}
	}
}
