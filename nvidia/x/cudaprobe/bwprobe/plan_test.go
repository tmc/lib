package bwprobe

import (
	"slices"
	"testing"
)

func TestGridSMs(t *testing.T) {
	tests := []struct {
		sms, granule int
		want         []int
	}{
		{48, 8, []int{1, 2, 4, 8, 16, 24, 32, 40, 48}},
		{12, 4, []int{1, 2, 4, 8, 12}},
		{10, 4, []int{1, 2, 4, 8, 10}},
		{2, 2, []int{1, 2}},
	}
	for _, tt := range tests {
		if got := GridSMs(tt.sms, tt.granule); !slices.Equal(got, tt.want) {
			t.Errorf("GridSMs(%d, %d) = %v, want %v", tt.sms, tt.granule, got, tt.want)
		}
	}
}

func TestPlan(t *testing.T) {
	arms, err := Plan(48, 8, 6)
	if err != nil {
		t.Fatal(err)
	}
	count := make(map[string]int)
	names := make(map[string]bool)
	for _, a := range arms {
		count[a.Kind]++
		if names[a.Name] {
			t.Errorf("arm %s twice", a.Name)
		}
		names[a.Name] = true
		if a.Kind == KindPair {
			p, q := a.Parts[0], a.Parts[1]
			if p.Groups+q.Groups != 6 || p.SMs != 8*p.Groups || q.Work != WorkDRAM || p.Restrict != ByGreen || q.Restrict != ByGreen {
				t.Errorf("pair %s: %+v", a.Name, a.Parts)
			}
			// Every side of a pair has an alone arm to be compared with.
			for _, s := range a.Parts {
				if !names[AloneName(s)] {
					t.Errorf("pair %s: no alone arm %s before it", a.Name, AloneName(s))
				}
			}
		}
	}
	// 9 grid, 6 green DRAM, 5 L2, 5 FMA alone; one A/A; 3 times 5
	// pairs; 11 ways to divide 6 groups.
	if count[KindAlone] != 25 || count[KindAA] != 1 || count[KindPair] != 15 || count[KindStreams] != 11 {
		t.Errorf("arms by kind %v", count)
	}
	if !names["aa/grid/dram/48"] || !names["alone/grid/dram/48"] {
		t.Error("A/A arm or the arm it repeats is missing")
	}
	for _, bad := range [][3]int{{1, 1, 2}, {48, 8, 1}, {48, 8, 7}, {48, 0, 6}} {
		if _, err := Plan(bad[0], bad[1], bad[2]); err == nil {
			t.Errorf("Plan%v succeeded", bad)
		}
	}
}

func TestSplits(t *testing.T) {
	got := Splits(4)
	want := [][]int{{4}, {2, 2}, {3, 1}, {2, 1, 1}, {1, 1, 1, 1}}
	if !slices.EqualFunc(got, want, slices.Equal) {
		t.Errorf("Splits(4) = %v, want %v", got, want)
	}
	if n := len(Splits(6)); n != 11 {
		t.Errorf("Splits(6) has %d splits, want 11", n)
	}
}

func TestOrder(t *testing.T) {
	arms := []Arm{{Name: "a"}, {Name: "b"}, {Name: "c"}}
	names := func(as []Arm) (s []string) {
		for _, a := range as {
			s = append(s, a.Name)
		}
		return s
	}
	if got := names(Order(arms, 0)); !slices.Equal(got, []string{"a", "b", "c", "c", "b", "a"}) {
		t.Errorf("Order 0 = %v", got)
	}
	if got := names(Order(arms, 1)); !slices.Equal(got, []string{"c", "b", "a", "a", "b", "c"}) {
		t.Errorf("Order 1 = %v", got)
	}
}
