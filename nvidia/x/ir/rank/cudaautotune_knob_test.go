package rank

import (
	"errors"
	nvrtc "github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func TestConfigKey(t *testing.T) {
	tests := []struct {
		key     string
		want    Config
		wantErr bool
	}{
		{"", Config{}, false},
		{"a=1", Config{"a": "1"}, false},
		{"a=1,b=x", Config{"a": "1", "b": "x"}, false},
		{"a=", Config{"a": ""}, false},
		{"a", nil, true},
		{"=1", nil, true},
		{"a=1,a=2", nil, true},
		{"a=1=2", nil, true},
	}
	for _, tt := range tests {
		got, err := ParseConfig(tt.key)
		if (err != nil) != tt.wantErr {
			t.Errorf("ParseConfig(%q) error = %v, want error %v", tt.key, err, tt.wantErr)
			continue
		}
		if err != nil {
			continue
		}
		if got.Key() != tt.want.Key() || len(got) != len(tt.want) {
			t.Errorf("ParseConfig(%q) = %v, want %v", tt.key, got, tt.want)
		}
		if got.Key() != tt.key {
			t.Errorf("ParseConfig(%q).Key() = %q", tt.key, got.Key())
		}
	}
	if k := (Config{"z": "1", "a": "2"}).Key(); k != "a=2,z=1" {
		t.Errorf("Key = %q, want sorted", k)
	}
}

func TestSourcesApply(t *testing.T) {
	base := Sources{"k.cu": "#define TILE 4\nx TILE; y TILE;\n"}
	tests := []struct {
		name   string
		edits  []Edit
		want   string
		anchor bool // want ErrAnchor
		err    bool // want another error
	}{
		{"one", []Edit{{File: "k.cu", Old: "#define TILE 4", New: "#define TILE 8"}}, "#define TILE 8\nx TILE; y TILE;\n", false, false},
		{"identity", []Edit{{File: "k.cu", Old: "#define TILE 4", New: "#define TILE 4"}}, base["k.cu"], false, false},
		{"count", []Edit{{File: "k.cu", Old: " TILE;", New: " T;", Count: 2}}, "#define TILE 4\nx T; y T;\n", false, false},
		{"chained", []Edit{{File: "k.cu", Old: "TILE 4", New: "TILE 2"}, {File: "k.cu", Old: "TILE 2", New: "TILE 16"}}, "#define TILE 16\nx TILE; y TILE;\n", false, false},
		{"missing", []Edit{{File: "k.cu", Old: "#define TILE 5", New: "x"}}, "", true, false},
		{"ambiguous", []Edit{{File: "k.cu", Old: " TILE;", New: " T;"}}, "", true, false},
		{"count too high", []Edit{{File: "k.cu", Old: " TILE;", New: " T;", Count: 3}}, "", true, false},
		{"no file", []Edit{{File: "j.cu", Old: "a", New: "b"}}, "", false, true},
		{"empty anchor", []Edit{{File: "k.cu", Old: "", New: "b"}}, "", false, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := base.Apply(tt.edits)
			if tt.anchor || tt.err {
				if err == nil {
					t.Fatalf("Apply = nil error, want error")
				}
				if errors.Is(err, ErrAnchor) != tt.anchor {
					t.Fatalf("Apply error %v, errors.Is(ErrAnchor) = %v, want %v", err, !tt.anchor, tt.anchor)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if got["k.cu"] != tt.want {
				t.Errorf("Apply = %q, want %q", got["k.cu"], tt.want)
			}
		})
	}
	if base["k.cu"] != "#define TILE 4\nx TILE; y TILE;\n" {
		t.Error("Apply modified its receiver")
	}
}

func TestSourcesDigest(t *testing.T) {
	a := Sources{"a": "xy", "b": "z"}
	b := Sources{"b": "z", "a": "xy"}
	c := Sources{"a": "x", "b": "yz"}
	d := Sources{"ax": "y", "b": "z"}
	if a.Digest() != b.Digest() {
		t.Error("digest depends on map order")
	}
	if a.Digest() == c.Digest() || a.Digest() == d.Digest() {
		t.Error("digest does not separate file boundaries")
	}
}

func TestSourcesWriteDir(t *testing.T) {
	dir := t.TempDir()
	if err := (Sources{"k.cu": "a", "inc/h.h": "b"}).WriteDir(dir); err != nil {
		t.Fatal(err)
	}
	got, err := os.ReadFile(filepath.Join(dir, "inc", "h.h"))
	if err != nil || string(got) != "b" {
		t.Fatalf("read back %q, %v", got, err)
	}
	for _, bad := range []string{"../x", "/abs"} {
		if err := (Sources{bad: "a"}).WriteDir(dir); err == nil {
			t.Errorf("WriteDir(%q) = nil, want error", bad)
		}
	}
}

// tileSpace is a two-knob space over tileSource.
func tileSpace() *Space {
	define := func(name string) func(v string) []Edit {
		return func(v string) []Edit {
			return []Edit{{File: "k.cu", Old: "#define " + name + " 4\n", New: "#define " + name + " " + v + "\n"}}
		}
	}
	return &Space{
		Knobs: []*Knob{
			{Name: "tile", Values: []string{"1", "2", "4", "8"}, Edits: define("TILE")},
			{Name: "unroll", Values: []string{"1", "2", "4"}, Edits: define("UNROLL"), Benches: []string{"small"}},
		},
		Couples: [][2]string{{"tile", "unroll"}},
	}
}

const tileSource = ("#define TILE 4\n#define UNROLL 4\n" + nvrtc.KernelAttr + " void k() {}\n")

func TestSpaceVerify(t *testing.T) {
	s := tileSpace()
	if err := s.Verify(Sources{"k.cu": tileSource}); err != nil {
		t.Fatalf("Verify(base) = %v", err)
	}
	// A source edit that moves an anchor must fail Verify.
	stale := Sources{"k.cu": strings.Replace(tileSource, "#define UNROLL 4", "#define UNROLL  4", 1)}
	err := s.Verify(stale)
	if !errors.Is(err, ErrAnchor) {
		t.Fatalf("Verify(stale) = %v, want ErrAnchor", err)
	}
	if !strings.Contains(err.Error(), "unroll=1") {
		t.Errorf("Verify(stale) = %v, want it to name the knob value", err)
	}
	bad := &Space{Knobs: []*Knob{{Name: "a"}, {Name: "a", Values: []string{"1"}, Edits: func(string) []Edit { return nil }}}, Couples: [][2]string{{"a", "b"}}}
	if err := bad.Verify(Sources{}); err == nil {
		t.Error("Verify accepted a knob without values, a repeated name and an unknown couple")
	}
}

func TestSpaceCheck(t *testing.T) {
	s := tileSpace()
	s.Rules = []func(Config) error{func(c Config) error {
		if c["tile"] == "8" && c["unroll"] == "4" {
			return errors.New("tile 8 with unroll 4 exceeds the block")
		}
		return nil
	}}
	tests := []struct {
		key string
		ok  bool
	}{
		{"tile=4,unroll=4", true},
		{"tile=8,unroll=2", true},
		{"tile=8,unroll=4", false}, // rule
		{"tile=3,unroll=4", false}, // undeclared value
		{"tile=4", false},          // unset knob
		{"tile=4,unroll=4,x=1", false},
	}
	for _, tt := range tests {
		c, _ := ParseConfig(tt.key)
		if err := s.Check(c); (err == nil) != tt.ok {
			t.Errorf("Check(%s) = %v, want ok %v", tt.key, err, tt.ok)
		}
	}
}

func TestSpaceNeighbors(t *testing.T) {
	s := tileSpace()
	keys := func(ns []Neighbor) []string {
		var out []string
		for _, n := range ns {
			out = append(out, n.Config.Key())
		}
		return out
	}
	tests := []struct {
		inc  string
		want []string
	}{
		{"tile=4,unroll=2", []string{
			"tile=2,unroll=2", "tile=8,unroll=2", "tile=4,unroll=1", "tile=4,unroll=4",
			"tile=2,unroll=1", "tile=2,unroll=4", "tile=8,unroll=1", "tile=8,unroll=4",
		}},
		{"tile=1,unroll=1", []string{"tile=2,unroll=1", "tile=1,unroll=2", "tile=2,unroll=2"}},
		{"tile=8,unroll=4", []string{"tile=4,unroll=4", "tile=8,unroll=2", "tile=4,unroll=2"}},
	}
	for _, tt := range tests {
		inc, _ := ParseConfig(tt.inc)
		got := keys(s.Neighbors(inc))
		if !slices.Equal(got, tt.want) {
			t.Errorf("Neighbors(%s) =\n%q\nwant\n%q", tt.inc, got, tt.want)
		}
	}
	s.Rules = []func(Config) error{func(c Config) error {
		if c["tile"] == "8" {
			return errors.New("no")
		}
		return nil
	}}
	inc, _ := ParseConfig("tile=4,unroll=2")
	for _, n := range s.Neighbors(inc) {
		if n.Config["tile"] == "8" {
			t.Errorf("Neighbors kept %s, which fails a rule", n.Config.Key())
		}
	}
	ns := s.Neighbors(inc)
	if !slices.Equal(ns[len(ns)-1].Moved, []string{"tile", "unroll"}) {
		t.Errorf("coupled neighbor Moved = %v", ns[len(ns)-1].Moved)
	}
}

func TestSpaceBenches(t *testing.T) {
	s := tileSpace()
	all := []string{"big", "small"}
	tests := []struct {
		moved []string
		want  []string
	}{
		{[]string{"unroll"}, []string{"small"}},
		{[]string{"tile"}, all},
		{[]string{"tile", "unroll"}, all},
	}
	for _, tt := range tests {
		if got := s.benches(tt.moved, all); !slices.Equal(got, tt.want) {
			t.Errorf("benches(%v) = %v, want %v", tt.moved, got, tt.want)
		}
	}
}

// ruledSpace is a 3 by 2 space over tileSource whose rule refuses tile=1.
func ruledSpace() *Space {
	s := tileSpace()
	s.Knobs[0].Values = []string{"1", "2", "4"}
	s.Knobs[1].Values = []string{"2", "4"}
	s.Couples = nil
	s.Rules = []func(Config) error{func(c Config) error {
		if c["tile"] == "1" {
			return errors.New("tile 1 is refused")
		}
		return nil
	}}
	return s
}

func TestSpaceConfigs(t *testing.T) {
	keys := func(cs []Config) []string {
		out := []string{}
		for _, c := range cs {
			out = append(out, c.Key())
		}
		return out
	}
	six := []string{
		"tile=1,unroll=2", "tile=1,unroll=4",
		"tile=2,unroll=2", "tile=2,unroll=4",
		"tile=4,unroll=2", "tile=4,unroll=4",
	}
	unruled := ruledSpace()
	unruled.Rules = nil
	tests := []struct {
		name    string
		space   *Space
		limit   int
		want    []string
		wantErr bool
	}{
		{"product", unruled, 6, six, false},
		{"a rule does not filter", ruledSpace(), 100, six, false},
		{"limit below the product", unruled, 5, nil, true},
		{"limit zero", unruled, 0, nil, true},
		{"no knobs", &Space{}, 1, []string{""}, false},
		{"a knob without values", &Space{Knobs: []*Knob{{Name: "a", Values: []string{"1", "2"}}, {Name: "b"}}}, 10, []string{}, false},
		{"large space", &Space{Knobs: []*Knob{
			{Name: "a", Values: make([]string, 1<<16)}, {Name: "b", Values: make([]string, 1<<16)},
			{Name: "c", Values: make([]string, 1<<16)}, {Name: "d", Values: make([]string, 1<<16)},
		}}, 1 << 20, nil, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := tt.space.Configs(tt.limit)
			if (err != nil) != tt.wantErr {
				t.Fatalf("Configs(%d) error = %v, want error %v", tt.limit, err, tt.wantErr)
			}
			if err == nil && !slices.Equal(keys(got), tt.want) {
				t.Errorf("Configs(%d) =\n%q\nwant\n%q", tt.limit, keys(got), tt.want)
			}
		})
	}

	// The refused configurations are present, and Check rejects exactly
	// those.
	s := ruledSpace()
	cs, err := s.Configs(6)
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range cs {
		if refused := s.Check(c) != nil; refused != (c["tile"] == "1") {
			t.Errorf("Check(%s) refused = %v", c.Key(), refused)
		}
	}
	// The configurations do not share storage.
	cs[0]["tile"] = "x"
	if cs[1]["tile"] != "1" {
		t.Error("Configs returned configurations that alias one another")
	}
}
