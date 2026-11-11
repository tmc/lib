package gpucampaign

import "testing"

func TestDiagnosticBufferTruncation(t *testing.T) {
	tests := []struct {
		name      string
		max       int
		writes    []string
		want      string
		truncated bool
	}{
		{"empty", 4, nil, "", false},
		{"below", 4, []string{"abc"}, "abc", false},
		{"exact", 4, []string{"ab", "cd", ""}, "abcd", false},
		{"overflow one write", 4, []string{"abcde"}, "abcd", true},
		{"overflow later write", 4, []string{"abcd", "e", ""}, "abcd", true},
		{"zero bound empty", 0, []string{""}, "", false},
		{"zero bound nonempty", 0, []string{"a"}, "", true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			b := &boundedBuffer{max: tt.max}
			for _, s := range tt.writes {
				n, err := b.Write([]byte(s))
				if n != len(s) || err != nil {
					t.Fatalf("Write = %d, %v; want %d, nil", n, err, len(s))
				}
			}
			got, truncated := b.snapshot()
			if string(got) != tt.want || truncated != tt.truncated {
				t.Errorf("snapshot = %q, %v; want %q, %v", got, truncated, tt.want, tt.truncated)
			}
		})
	}
}
