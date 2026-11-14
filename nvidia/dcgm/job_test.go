package dcgm

import (
	"strings"
	"testing"
)

func TestNewJobID(t *testing.T) {
	tests := []struct {
		name    string
		in      string
		wantErr bool
	}{
		{"empty", "", false},
		{"short", "train-42", false},
		{"longest", strings.Repeat("j", 63), false},
		{"too long", strings.Repeat("j", 64), true},
		{"nul", "a\x00b", true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			id, err := NewJobID(tt.in)
			if tt.wantErr {
				if err == nil {
					t.Fatalf("NewJobID(%q) = %q, want error", tt.in, id)
				}
				return
			}
			if err != nil {
				t.Fatalf("NewJobID(%q): %v", tt.in, err)
			}
			if got := id.String(); got != tt.in {
				t.Errorf("NewJobID(%q).String() = %q", tt.in, got)
			}
			// The library reads a NUL-terminated string, so the byte after
			// the name must be zero.
			if id[len(tt.in)] != 0 {
				t.Errorf("NewJobID(%q) is not NUL-terminated", tt.in)
			}
		})
	}
}

func TestJobIDStringFull(t *testing.T) {
	var id JobID
	for i := range id {
		id[i] = 'x'
	}
	if got := id.String(); got != strings.Repeat("x", len(id)) {
		t.Errorf("String of an unterminated JobID = %q", got)
	}
}
