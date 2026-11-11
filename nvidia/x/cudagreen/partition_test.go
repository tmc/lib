package cudagreen

import (
	"errors"
	"slices"
	"testing"
)

func TestCheckSMSpread(t *testing.T) {
	for _, tt := range []struct {
		name    string
		smids   []uint32
		limit   int
		wantSMs []uint32
		escaped bool
		err     bool
	}{
		{"within", []uint32{3, 1, 3, 2, 1}, 4, []uint32{1, 2, 3}, false, false},
		{"exactly", []uint32{0, 1, 2, 3, 0, 1, 2, 3}, 4, []uint32{0, 1, 2, 3}, false, false},
		{"one over", []uint32{0, 1, 2, 3, 4}, 4, []uint32{0, 1, 2, 3, 4}, true, false},
		// The paper's case: a 32-SM context whose graph node ran on all 188.
		{"graph node on all SMs", seq(188 * 4), 32, nil, true, false},
		{"empty", nil, 8, nil, false, true},
		{"zero limit", []uint32{0}, 0, nil, false, true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			s, err := CheckSMSpread(tt.smids, tt.limit)
			switch {
			case tt.err:
				if err == nil || errors.Is(err, ErrPartitionEscaped) {
					t.Fatalf("CheckSMSpread = %v, want a setup error", err)
				}
				return
			case tt.escaped:
				if !errors.Is(err, ErrPartitionEscaped) {
					t.Fatalf("CheckSMSpread = %v, want ErrPartitionEscaped", err)
				}
			case err != nil:
				t.Fatalf("CheckSMSpread: %v", err)
			}
			if s.Blocks != len(tt.smids) || s.Limit != tt.limit {
				t.Errorf("spread = %+v, want %d blocks, limit %d", s, len(tt.smids), tt.limit)
			}
			if tt.wantSMs != nil && !slices.Equal(s.SMs, tt.wantSMs) {
				t.Errorf("SMs = %v, want %v", s.SMs, tt.wantSMs)
			}
		})
	}
}

// seq returns n block SM ids spread round-robin over n/4 SMs.
func seq(n int) []uint32 {
	s := make([]uint32, n)
	for i := range s {
		s[i] = uint32(i % (n / 4))
	}
	return s
}
