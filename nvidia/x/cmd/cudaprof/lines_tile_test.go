package main

import (
	"bytes"
	"strings"
	"testing"

	"github.com/google/pprof/profile"
)

func TestRecordedTileLines(t *testing.T) {
	p := nativeGoProfile()
	s := p.Sample[0]
	s.Location[0].Line[0].Line = 1
	s.Label[tileSourceLabel] = []string{"  %v = load\n"}
	l := &profile.Location{Line: []profile.Line{{Function: &profile.Function{Name: "tile_add.TileIR", Filename: "a.tileir"}, Line: 7}}}
	s.Location = append(s.Location[:1:1], l, s.Location[1])
	var out bytes.Buffer
	if err := printTileLines(&out, p, "tile_add", ""); err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"total=10 unresolved=7", "3\t", `tile="a.tileir":7`, `"  %v = load\n"`} {
		if !strings.Contains(out.String(), want) {
			t.Errorf("missing %s in %s", want, out.String())
		}
	}
	if err := printTileLines(&out, p, "tile", ""); err == nil {
		t.Error("matched kernel prefix")
	}
}
