package cudalower

import (
	"reflect"
	"strings"
	"testing"
)

// onePlacement is one device's measurement, used here as an example and
// nowhere else: 48 SMs in four groups of twelve, group (sm>>1)&3, with
// successive blocks filling one group before the next.
func onePlacement() BlockPlacement {
	var p BlockPlacement
	for g := range 4 {
		for i := range 6 {
			p.SMOrder = append(p.SMOrder, 8*i+2*g, 8*i+2*g+1)
		}
	}
	for sm := range 48 {
		p.SMGroup = append(p.SMGroup, (sm>>1)&3)
	}
	return p
}

func TestBlockPlacementGroup(t *testing.T) {
	p := onePlacement()
	if got := p.SMOrder[:16]; !reflect.DeepEqual(got, []int{0, 1, 8, 9, 16, 17, 24, 25, 32, 33, 40, 41, 2, 3, 10, 11}) {
		t.Fatalf("placement order starts %v", got)
	}
	for b, want := range map[int]int{0: 0, 11: 0, 12: 1, 23: 1, 24: 2, 36: 3, 47: 3, 48: 0, 60: 1} {
		if got, err := p.Group(b); err != nil || got != want {
			t.Errorf("block %d lands in group %d, error %v; want %d", b, got, err, want)
		}
	}
	if _, err := p.Group(-1); err == nil {
		t.Error("block -1 has a group")
	}
}

func TestStageGroups(t *testing.T) {
	stages := func(blocks ...int) Megakernel {
		m := Megakernel{Name: "m"}
		base := 0
		for _, n := range blocks {
			m.Stages = append(m.Stages, MegaStage{BlockBase: base, Blocks: n})
			base += n
		}
		return m
	}
	p := onePlacement()
	tests := []struct {
		name   string
		blocks []int
		want   [][]int
	}{
		{"one group", []int{2, 3}, [][]int{{0, 1}, nil, nil, nil}},
		{"a group each", []int{12, 12, 12, 12}, [][]int{{0}, {1}, {2}, {3}}},
		{"straddling", []int{10, 4, 10}, [][]int{{0, 1}, {1, 2}, nil, nil}},
		{"exact edge", []int{12, 1}, [][]int{{0}, {1}, nil, nil}},
		{"wrapping", []int{40, 10}, [][]int{{0, 1}, {0}, {0}, {0, 1}}},
		{"more blocks than SMs", []int{100, 1}, [][]int{{0, 1}, {0}, {0}, {0}}},
		{"empty stage", []int{12, 0, 1}, [][]int{{0}, {2}, nil, nil}},
	}
	for _, tt := range tests {
		got, err := stages(tt.blocks...).StageGroups(p)
		if err != nil || !reflect.DeepEqual(got, tt.want) {
			t.Errorf("%s: groups %v, error %v; want %v", tt.name, got, err, tt.want)
		}
	}

	// A device where every SM is its own group and blocks land in SM order.
	solo := BlockPlacement{SMOrder: []int{0, 1, 2}, SMGroup: []int{0, 1, 2}}
	if got, err := stages(1, 1, 2).StageGroups(solo); err != nil || !reflect.DeepEqual(got, [][]int{{0, 2}, {1}, {2}}) {
		t.Errorf("solo: groups %v, error %v", got, err)
	}

	m := stages(2, 3)
	for _, tt := range []struct {
		name string
		p    BlockPlacement
		want string
	}{
		{"no record", BlockPlacement{}, "no measured block placement"},
		{"no groups", BlockPlacement{SMOrder: []int{0}}, "no measured block placement"},
		{"no order", BlockPlacement{SMGroup: []int{0}}, "no measured block placement"},
		{"SM out of range", BlockPlacement{SMOrder: []int{0, 2}, SMGroup: []int{0, 0}}, "names SM 2 of 2"},
		{"negative SM", BlockPlacement{SMOrder: []int{-1}, SMGroup: []int{0}}, "names SM -1 of 1"},
		{"negative group", BlockPlacement{SMOrder: []int{0}, SMGroup: []int{-1}}, "puts SM 0 in group -1"},
	} {
		if got, err := m.StageGroups(tt.p); err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%s: groups %v, error %v; want an error containing %q", tt.name, got, err, tt.want)
		}
		if _, err := tt.p.Group(0); err == nil {
			t.Errorf("%s: block 0 has a group", tt.name)
		}
	}
}
