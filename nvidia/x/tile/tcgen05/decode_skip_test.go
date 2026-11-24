package tcgen05

import (
	"strings"
	"testing"
)

func TestDecodeTUSkipReason(t *testing.T) {
	tests := []struct {
		name          string
		arch, devArch string
		targets       []string
		skip          bool
	}{
		{"rubin-only unit on sm_103a", "sm_103a", "sm_103a", []string{"sm_107a"}, true},
		{"rubin-only unit on sm_100a", "sm_100a", "sm_100a", []string{"sm_107a"}, true},
		{"rubin-only unit, sm_107a arm", "sm_107a", "sm_103a", []string{"sm_107a"}, false},
		{"rubin-only unit on sm_107a device", "sm_107a", "sm_107a", []string{"sm_107a"}, false},
		{"shared unit on sm_103a", "sm_103a", "sm_103a", []string{"sm_100a", "sm_107a"}, false},
		{"no targets", "sm_103a", "sm_103a", nil, false},
	}
	for _, tt := range tests {
		got := decodeTUSkipReason(tt.arch, tt.devArch, tt.targets)
		if (got != "") != tt.skip {
			t.Errorf("%s: reason %q, want skip=%v", tt.name, got, tt.skip)
		}
		if tt.skip && !strings.Contains(got, "sm_107a") {
			t.Errorf("%s: reason %q does not name sm_107a", tt.name, got)
		}
	}
}
