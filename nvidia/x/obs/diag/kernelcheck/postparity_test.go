package kernelcheck

import "testing"

func TestPostParityLaunches(t *testing.T) {
	tests := []struct {
		rounds, want int
	}{
		{10, 4},
		{40, 5},
		{200, 25},
		{1000, 125},
	}
	for _, tt := range tests {
		at, err := postParityLaunches(tt.rounds)
		if err != nil {
			t.Fatal(err)
		}
		if len(at) != tt.rounds {
			t.Errorf("postParityLaunches(%d) has %d entries, want %d", tt.rounds, len(at), tt.rounds)
		}
		n := 0
		for _, c := range at {
			if c {
				n++
			}
		}
		if n != tt.want {
			t.Errorf("postParityLaunches(%d) checks %d launches, want %d", tt.rounds, n, tt.want)
		}
	}
}
