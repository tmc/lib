package ptx

import "testing"

func TestIsInstructionQualifier(t *testing.T) {
	tests := []struct {
		mnemonic, qualifier string
		want                bool
	}{
		{"ld", ".global", true},
		{"ld", "global", true},
		{"LD", ".v4", true},
		{"tcgen05", ".scale_vec::4X", true},
		{"tcgen05", ".scale_vec::4x", false},
		{"ld", ".shared::cta", true},
		{"ld", ".glob", false},
		{"ld", "", false},
		{"add", ".f32", true},
		{"add", ".f33", false},
		{"setp", "lt", true},
		{"nosuch", ".u32", false},
	}
	for _, tt := range tests {
		if got := IsInstructionQualifier(tt.mnemonic, tt.qualifier); got != tt.want {
			t.Errorf("IsInstructionQualifier(%q, %q) = %v, want %v", tt.mnemonic, tt.qualifier, got, tt.want)
		}
	}
}
