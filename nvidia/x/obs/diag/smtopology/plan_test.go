package smtopology

import (
	"slices"
	"testing"
)

func TestRows(t *testing.T) {
	got, err := Rows(4, []int{2, 0})
	if err != nil {
		t.Fatal(err)
	}
	want := []Pair{{2, 2}, {2, 0}, {2, 1}, {2, 3}, {0, 0}, {0, 1}, {0, 2}, {0, 3}}
	if !slices.Equal(got, want) {
		t.Errorf("Rows(4, [2 0]) = %v, want %v", got, want)
	}
	if _, err := Rows(4, []int{4}); err == nil {
		t.Error("Rows accepted victim 4 of 4 SMs")
	}
}

func TestNextVictims(t *testing.T) {
	tests := []struct {
		name    string
		sms     int
		covered []int
		n       int
		want    []int
	}{
		{"spread", 48, nil, 8, []int{0, 6, 12, 18, 24, 30, 36, 42}},
		{"fewer open than asked", 6, []int{0, 1, 2, 4}, 8, []int{3, 5}},
		{"skips covered", 8, []int{0, 1, 4, 5}, 2, []int{2, 6}},
		{"all covered", 4, []int{3, 2, 1, 0}, 2, nil},
	}
	for _, tt := range tests {
		if got := NextVictims(tt.sms, tt.covered, tt.n); !slices.Equal(got, tt.want) {
			t.Errorf("%s: NextVictims(%d, %v, %d) = %v, want %v", tt.name, tt.sms, tt.covered, tt.n, got, tt.want)
		}
	}
}

// TestRoundsEnd checks that rows end after at most one victim per SM
// when nothing is coupled, and after one round when everything is.
func TestRoundsEnd(t *testing.T) {
	const sms = 48
	var covered []int
	victims := 0
	for range sms {
		v := NextVictims(sms, covered, 8)
		if len(v) == 0 {
			break
		}
		victims += len(v)
		covered = append(covered, v...)
	}
	if victims != sms || len(NextVictims(sms, covered, 8)) != 0 {
		t.Errorf("with nothing coupled the rows took %d victims, want %d", victims, sms)
	}
	all := make([]int, sms)
	for i := range all {
		all[i] = i
	}
	if v := NextVictims(sms, all, 8); len(v) != 0 {
		t.Errorf("with every SM in a set NextVictims = %v", v)
	}
}

func TestConfirm(t *testing.T) {
	const sms = 12
	sets := [][]int{{0, 1, 2}, {4, 5}}
	done := []Pair{{0, 1}, {0, 7}}
	got := Confirm(sms, sets, done, 100, 10, 1)
	if !slices.Equal(got, Confirm(sms, sets, done, 100, 10, 1)) {
		t.Error("Confirm is not a function of its seed")
	}
	seen := make(map[Pair]bool)
	within, across := 0, 0
	set := func(sm int) int {
		for k, s := range sets {
			if slices.Contains(s, sm) {
				return k + 1
			}
		}
		return 0
	}
	for _, p := range got {
		if seen[p] || slices.Contains(done, p) || p.Control() {
			t.Errorf("Confirm listed %v twice, or a pair already done, or a control", p)
		}
		seen[p] = true
		if a := set(p.Victim); a != 0 && a == set(p.Interferer) {
			within++
		} else {
			across++
		}
	}
	// Every ordered pair inside the sets but the one done: 6 + 2 - 1.
	if within != 7 || across != 10 {
		t.Errorf("Confirm listed %d pairs within sets and %d across, want 7 and 10", within, across)
	}
	// With room for few, each member is still a victim and an interferer.
	got = Confirm(sms, [][]int{{0, 1, 2, 3, 4, 5}}, nil, 6, 0, 2)
	var victims, interferers []int
	for _, p := range got {
		victims, interferers = append(victims, p.Victim), append(interferers, p.Interferer)
	}
	slices.Sort(victims)
	slices.Sort(interferers)
	if want := []int{0, 1, 2, 3, 4, 5}; !slices.Equal(victims, want) || !slices.Equal(interferers, want) {
		t.Errorf("a ring of 6 has victims %v and interferers %v", victims, interferers)
	}
	if got := Confirm(sms, nil, nil, 100, 5, 1); len(got) != 5 {
		t.Errorf("with no sets Confirm listed %d pairs, want the 5 across", len(got))
	}
}

func TestLaunches(t *testing.T) {
	planned, bound := Launches(100, 10)
	if planned != 10*(2+300) || bound != 10*(2+900) {
		t.Errorf("Launches(100, 10) = %d, %d", planned, bound)
	}
}
