package cudaprof

import (
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"reflect"
	"strings"
	"testing"
)

func TestPlace(t *testing.T) {
	sel := Of("w", LaunchWindow{Start: 100, End: 200}, LaunchWindow{Start: 300, End: 400})
	tests := []struct {
		name       string
		start, end int64
		want       Placement
	}{
		{"inside", 110, 190, Inside},
		{"whole window", 100, 200, Inside},
		{"ends at the end", 150, 200, Inside},
		{"starts at the start", 100, 101, Inside},
		{"one past the end", 150, 201, Straddler},
		{"one before the start", 99, 150, Straddler},
		{"covers the window", 50, 250, Straddler},
		{"before", 10, 99, Outside},
		{"ends at the start", 50, 100, Outside},
		{"starts at the end", 200, 250, Outside},
		{"between", 210, 290, Outside},
		{"second window", 300, 400, Inside},
		{"across both", 150, 350, Straddler},
		{"gap into second", 250, 301, Straddler},
		{"after", 400, 500, Outside},
		{"instant at start", 100, 100, Inside},
		{"instant at end", 200, 200, Inside},
		{"instant at last end", 400, 400, Inside},
		{"instant between", 250, 250, Outside},
	}
	for _, tt := range tests {
		if got := sel.Place(tt.start, tt.end); got != tt.want {
			t.Errorf("%s: Place(%d, %d) = %d, want %d", tt.name, tt.start, tt.end, got, tt.want)
		}
	}
}

func TestSelectionUnion(t *testing.T) {
	// Two threads hold a range of one name at once: the union counts the
	// overlap once, and a record inside the overlap is inside.
	sel := Of("w", LaunchWindow{Start: 100, End: 200}, LaunchWindow{Start: 150, End: 260}, LaunchWindow{Start: 500, End: 510})
	if got := sel.Nanos(); got != 170 {
		t.Errorf("Nanos = %d, want 170", got)
	}
	if lo, hi := sel.Bounds(); lo != 100 || hi != 510 {
		t.Errorf("Bounds = %d, %d, want 100, 510", lo, hi)
	}
	if got := sel.Place(120, 250); got != Inside {
		t.Errorf("record across the two overlapping windows: Place = %d, want Inside", got)
	}
	if got := sel.Clip(0, 1000); got != 170 {
		t.Errorf("Clip(all) = %d, want 170", got)
	}
	if got := sel.Clip(190, 505); got != 75 {
		t.Errorf("Clip(190, 505) = %d, want 75", got)
	}
}

func TestSelectWindow(t *testing.T) {
	nv := FromRanges([]timeline.Range{
		{Name: "decode", Start: 1000, End: 1100},
		{Name: "load", Start: 10, End: 900},
		{Name: "decode", Start: 1200, End: 1300},
		{Name: "empty", Start: 5, End: 5},
		{Name: "odd#name", Start: 2000, End: 2001},
		{Name: "step#1", Start: 3000, End: 3001},
	})
	prof, err := FromPairs([]Pair{{10, 900}, {1000, 1300}}, []string{"load"})
	if err != nil {
		t.Fatal(err)
	}
	set := Merge(nv, prof)
	tests := []struct {
		spec    string
		want    []LaunchWindow
		wantErr string
	}{
		{"decode", []LaunchWindow{{"decode", NVTX, 0, 1000, 1100}, {"decode", NVTX, 1, 1200, 1300}}, ""},
		{"decode#1", []LaunchWindow{{"decode", NVTX, 1, 1200, 1300}}, ""},
		{"nvtx:decode#0", []LaunchWindow{{"decode", NVTX, 0, 1000, 1100}}, ""},
		{"phase1", []LaunchWindow{{"phase1", Profiler, 0, 1000, 1300}}, ""},
		{"profiler:load", []LaunchWindow{{"load", Profiler, 0, 10, 900}}, ""},
		{"odd#name", []LaunchWindow{{"odd#name", NVTX, 0, 2000, 2001}}, ""},
		{"step#1", []LaunchWindow{{"step#1", NVTX, 0, 3000, 3001}}, ""},
		{"step#1#0", []LaunchWindow{{"step#1", NVTX, 0, 3000, 3001}}, ""},
		{"load", nil, "several sources"},
		{"decode#2", nil, "no window matches"},
		{"Decode", nil, "nvtx:decode (2)"},
		{"empty", nil, "no window matches"},
		{"nvtx:", nil, "names no window"},
	}
	for _, tt := range tests {
		sel, err := set.Select(tt.spec)
		if tt.wantErr != "" {
			if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
				t.Errorf("Select(%q) error = %v, want one containing %q", tt.spec, err, tt.wantErr)
			}
			continue
		}
		if err != nil {
			t.Errorf("Select(%q): %v", tt.spec, err)
			continue
		}
		if !reflect.DeepEqual(sel.Windows, tt.want) {
			t.Errorf("Select(%q) = %+v, want %+v", tt.spec, sel.Windows, tt.want)
		}
	}
	names := set.Names()
	want := []Name{
		{"load", NVTX, 1, 890, 10},
		{"load", Profiler, 1, 890, 10},
		{"decode", NVTX, 2, 200, 1000},
		{"phase1", Profiler, 1, 300, 1000},
		{"odd#name", NVTX, 1, 1, 2000},
		{"step#1", NVTX, 1, 1, 3000},
	}
	if !reflect.DeepEqual(names, want) {
		t.Errorf("Names = %+v, want %+v", names, want)
	}
}

func TestFromPairsErrors(t *testing.T) {
	tests := []struct {
		pairs []Pair
		names []string
		want  string
	}{
		{[]Pair{{1, 2}}, []string{"a", "b"}, "2 window names for 1 profiler ranges"},
		{[]Pair{{1, 2}, {3, 4}}, []string{"a", "a"}, "repeats"},
		{[]Pair{{1, 2}}, []string{""}, "empty window name"},
		{[]Pair{{2, 2}}, nil, "not after start"},
	}
	for _, tt := range tests {
		if _, err := FromPairs(tt.pairs, tt.names); err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("FromPairs(%v, %v) error = %v, want one containing %q", tt.pairs, tt.names, err, tt.want)
		}
	}
}

func TestParseWindow(t *testing.T) {
	const text = `
# written by the controller
load 10 900
decode start 1000
warm start 950
warm stop 990
decode stop 1100
decode start 1200
decode stop 1300
`
	got, err := ParseWindow(strings.NewReader(text))
	if err != nil {
		t.Fatal(err)
	}
	want := Set{
		{"load", Supplied, 0, 10, 900},
		{"warm", Supplied, 0, 950, 990},
		{"decode", Supplied, 0, 1000, 1100},
		{"decode", Supplied, 1, 1200, 1300},
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("Parse = %+v, want %+v", got, want)
	}
	for _, tt := range []struct{ text, want string }{
		{"a 1", "line 1: want"},
		{"a x 3", `timestamp "x"`},
		{"a 1 y", `timestamp "y"`},
		{"a 5 5", "not after start"},
		{"a stop 5", "stopped while not open"},
		{"a start 5\na start 6", "started while open"},
		{"a start 5", "never stopped"},
		{"a start 5\na stop 5", "not after start"},
	} {
		if _, err := ParseWindow(strings.NewReader(tt.text)); err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("Parse(%q) error = %v, want one containing %q", tt.text, err, tt.want)
		}
	}
}

func TestActivities(t *testing.T) {
	sel := Of("decode", LaunchWindow{Start: 1000, End: 2000})
	acts := []timeline.Activity{
		{Name: "load", Start: 100, End: 200},
		{Name: "edge", Start: 990, End: 1010},
		{Name: "a", Start: 1000, End: 1500},
		{Name: "b", Start: 1500, End: 2000},
		{Name: "late", Start: 1999, End: 2001},
		{Name: "after", Start: 2000, End: 2100},
	}
	in, straddlers, outside, err := sel.Activities(acts)
	if err != nil {
		t.Fatal(err)
	}
	var names []string
	for _, a := range in {
		names = append(names, a.Name)
	}
	if !reflect.DeepEqual(names, []string{"a", "b"}) || straddlers != 2 || outside != 2 {
		t.Errorf("inside %v, %d straddlers, %d outside; want [a b], 2, 2", names, straddlers, outside)
	}
	if _, _, _, err := sel.Activities([]timeline.Activity{{Start: 5, End: 4}}); err == nil {
		t.Error("inverted record: no error")
	}
	if _, _, _, err := (WindowSelection{}).Activities(acts); err == nil {
		t.Error("empty selection: no error")
	}
}
